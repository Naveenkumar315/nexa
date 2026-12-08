import numpy as np
import pytest

from app.assistant.brain import Reply
from app.assistant.responder import NO_BRAIN, Outcome, Responder, Turn
from app.llm.base import LLMError
from app.stt.base import SAMPLE_RATE, Transcript, TranscriptionError
from app.tts.base import Speech, SpeechError

AUDIO = np.zeros(SAMPLE_RATE * 2, dtype=np.int16)  # two seconds

ANSWER = "It is 31°C in Chennai. Take an **umbrella**. Stay dry!"
SENTENCES = ["It is 31 degrees Celsius in Chennai.", "Take an umbrella.", "Stay dry!"]


class FakeTranscriber:
    name = "fake"

    def __init__(self, result):
        self.result = result  # a text, or a TranscriptionError to raise
        self.calls = 0

    def transcribe(self, audio, samplerate=SAMPLE_RATE):
        self.calls += 1
        assert samplerate == SAMPLE_RATE
        if isinstance(self.result, Exception):
            raise self.result
        return Transcript(self.result, "groq", "en", audio.size / samplerate, 0.4)


class FakeBrain:
    def __init__(self, result=ANSWER, tools_used=(), on_reply=None):
        self.result = result  # an answer text, or an LLMError to raise
        self.tools_used = tools_used
        self.on_reply = on_reply
        self.asked: list[str] = []

    def reply(self, text, cancelled=None):
        self.asked.append(text)
        if self.on_reply:
            self.on_reply()
        if isinstance(self.result, Exception):
            raise self.result
        return Reply(self.result, "groq", 1.2, tuple(self.tools_used))


class FakeVoice:
    name = "fake"

    def __init__(self, fail_on=None, on_synthesize=None):
        self.texts: list[str] = []
        self.speeches: list[Speech] = []
        # 1-based call number(s) that raise SpeechError
        self.fail_on = {fail_on} if isinstance(fail_on, int) else set(fail_on or ())
        self.on_synthesize = on_synthesize  # called with the call number

    def synthesize(self, text):
        self.texts.append(text)
        number = len(self.texts)
        if self.on_synthesize:
            self.on_synthesize(number)
        if number in self.fail_on:
            raise SpeechError("voice broke", engine="edge")
        speech = Speech(np.full(240, number / 10, dtype=np.float32), 24_000, "edge", 0.05)
        self.speeches.append(speech)
        return speech


class FakePlayer:
    def __init__(self, works=True):
        self.works = works
        self.played: list[tuple[np.ndarray, int]] = []
        self.stops = 0

    def play(self, audio, samplerate):
        self.played.append((audio, samplerate))
        return self.works

    def stop(self):
        self.stops += 1


class Clock:
    """perf_counter stand-in: each call returns the next tick."""

    def __init__(self, *ticks):
        self.ticks = list(ticks)
        self.calls = 0

    def __call__(self):
        self.calls += 1
        return self.ticks.pop(0) if self.ticks else 99.0


def make(transcript="Hey Jarvis, what's the weather?", *, voice="default", **options):
    out: list[str] = []
    parts = {
        "transcriber": FakeTranscriber(transcript),
        "brain": options.pop("brain", FakeBrain()),
        "voice": FakeVoice() if voice == "default" else voice,
        "player": options.pop("player", FakePlayer()),
    }
    responder = Responder(
        parts["transcriber"],
        parts["brain"],
        parts["voice"],
        parts["player"],
        out=out.append,
        clock=options.pop("clock", Clock(10.0, 12.5)),
        **options,
    )
    return responder, parts, out


def test_answers_and_speaks_each_sentence_in_order():
    responder, parts, out = make(brain=FakeBrain(tools_used=("get_weather",)))
    voice, player = parts["voice"], parts["player"]

    outcome = responder.respond_to_audio(AUDIO, Turn(), "command_001.wav")

    assert outcome is Outcome.ANSWERED
    assert parts["brain"].asked == ["What's the weather?"]  # wake phrase stripped
    assert voice.texts == SENTENCES
    assert len(player.played) == 3
    for (audio, rate), speech in zip(player.played, voice.speeches, strict=True):
        assert audio is speech.audio
        assert rate == 24_000
    assert player.stops == 0
    assert out[0] == '  >>> YOU     "What\'s the weather?"  (groq 0.4s)'
    assert out[1] == f'  <<< JARVIS  "{ANSWER}"  (groq 1.2s, get_weather)'
    assert out[2] == "      (speaking 2.5s after you finished)\n"


def test_jarvis_line_without_tools_has_no_tool_list():
    responder, _, out = make()
    responder.respond_to_text("Hello", Turn())
    assert out[0] == f'  <<< JARVIS  "{ANSWER}"  (groq 1.2s)'


def test_only_the_wake_word_listens_again_without_asking_the_brain():
    responder, parts, out = make("Hey Jarvis.")
    assert responder.respond_to_audio(AUDIO, Turn()) is Outcome.WAKE_ONLY
    assert parts["brain"].asked == []
    assert parts["voice"].texts == []
    assert out == ["  (only the wake word: go ahead, I'm listening)"]


def test_empty_transcript_is_nothing():
    responder, parts, out = make("")
    assert responder.respond_to_audio(AUDIO, Turn()) is Outcome.NOTHING
    assert parts["brain"].asked == []
    assert out == ["  (no words recognised)\n"]


def test_prompt_echo_is_nothing_not_wake_only():
    prompt = "Jarvis, Hodor, Sam, LangGraph, Chennai, Coimbatore."
    responder, parts, _ = make("Hodor, Sam, LangGraph.", stt_prompt=prompt)
    assert responder.respond_to_audio(AUDIO, Turn()) is Outcome.NOTHING
    assert parts["brain"].asked == []


def test_transcription_error_fails_without_asking_the_brain():
    responder, parts, out = make(TranscriptionError("both engines down", engine="groq"))
    assert responder.respond_to_audio(AUDIO, Turn()) is Outcome.FAILED
    assert parts["brain"].asked == []
    assert parts["voice"].texts == []
    assert out == ["  !!! could not transcribe: both engines down\n"]


def test_needs_a_transcriber_for_audio():
    responder = Responder(None, FakeBrain(), FakeVoice(), FakePlayer(), out=lambda _: None)
    with pytest.raises(RuntimeError):
        responder.respond_to_audio(AUDIO, Turn())


def test_llm_error_speaks_an_apology_and_fails():
    brain = FakeBrain(LLMError("groq: down; gemini: down", engine="gemini"))
    responder, parts, out = make(brain=brain)

    assert responder.respond_to_text("Hello", Turn()) is Outcome.FAILED
    assert parts["voice"].texts == [
        "Sorry, I can't reach my brain right now.",
        "Please try again in a moment.",
    ]
    assert " ".join(parts["voice"].texts) == NO_BRAIN
    assert len(parts["player"].played) == 2
    assert out == ["  !!! no answer: groq: down; gemini: down"]


def test_turn_cancelled_before_the_brain_is_asked():
    responder, parts, out = make()
    turn = Turn()
    turn.cancel()
    assert responder.respond_to_text("Hello", turn) is Outcome.CANCELLED
    assert parts["brain"].asked == []
    assert parts["voice"].texts == []
    assert out == []


def test_turn_cancelled_while_the_brain_thinks_is_not_spoken():
    turn = Turn()
    responder, parts, out = make(brain=FakeBrain(on_reply=turn.cancel))
    assert responder.respond_to_text("Hello", turn) is Outcome.CANCELLED
    assert parts["brain"].asked == ["Hello"]
    assert parts["voice"].texts == []
    assert parts["player"].played == []
    assert out == []


def test_interrupt_between_sentences_drops_the_rest():
    turn = Turn()
    holder = {}

    def interrupt_on_second(number):
        if number == 2:
            holder["responder"].interrupt(turn)

    voice = FakeVoice(on_synthesize=interrupt_on_second)
    responder, parts, _ = make(voice=voice)
    holder["responder"] = responder

    outcome = responder.respond_to_text("Weather?", turn)

    assert outcome is Outcome.CANCELLED
    assert turn.cancelled
    assert voice.texts == SENTENCES[:2]  # the third is never synthesized
    assert [audio for audio, _ in parts["player"].played] == [voice.speeches[0].audio]
    assert parts["player"].stops == 1


def test_interrupt_cancels_the_turn_and_stops_the_player():
    responder, parts, _ = make()
    turn = Turn()
    responder.interrupt(turn)
    assert turn.cancelled
    assert parts["player"].stops == 1


def test_muted_voice_answers_without_speaking():
    responder, parts, out = make(voice=None)
    assert responder.respond_to_text("Hello", Turn()) is Outcome.ANSWERED
    assert parts["player"].played == []
    assert out == [f'  <<< JARVIS  "{ANSWER}"  (groq 1.2s)', ""]


def test_speak_without_voice_returns_none():
    responder, _, _ = make(voice=None)
    assert responder.speak("Hello there.", Turn()) is None


def test_one_unspeakable_sentence_is_skipped_and_the_rest_is_spoken():
    voice = FakeVoice(fail_on=2)
    responder, parts, out = make(voice=voice)

    assert responder.respond_to_text("Weather?", Turn()) is Outcome.ANSWERED
    assert voice.texts == SENTENCES  # carried on after the failure
    assert len(parts["player"].played) == 2  # sentences 1 and 3
    assert not any("could not speak" in line for line in out)


def test_two_failures_in_a_row_stop_speaking_but_the_turn_is_answered():
    voice = FakeVoice(fail_on={1, 2})
    responder, parts, out = make(voice=voice)

    assert responder.respond_to_text("Weather?", Turn()) is Outcome.ANSWERED
    assert voice.texts == SENTENCES[:2]  # sentence 3 is never tried
    assert parts["player"].played == []
    assert "  !!! could not speak: voice broke" in out
    assert not any("speaking" in line for line in out)


def test_no_speaker_stops_after_the_first_sentence():
    player = FakePlayer(works=False)
    responder, parts, out = make(player=player)

    assert responder.respond_to_text("Weather?", Turn()) is Outcome.ANSWERED
    assert parts["voice"].texts == SENTENCES[:1]
    assert len(player.played) == 1
    assert "  !!! no speaker available; check OUTPUT_DEVICE_NAME" in out
    assert not any("speaking" in line for line in out)


def test_speak_returns_when_the_first_audio_was_queued():
    responder, parts, _ = make(clock=Clock(3.0, 4.0, 5.0))
    assert responder.speak("One. Two. Three.", Turn()) == 3.0
    assert parts["voice"].texts == ["One.", "Two.", "Three."]


def test_transcripts_log_gets_one_line_per_command(tmp_path):
    log = tmp_path / "logs" / "transcripts.log"

    for text, wav in [
        ("Hey Jarvis, open Chrome.", "command_001.wav"),
        ("Hey Jarvis.", "command_002.wav"),
        ("", "command_003.wav"),
    ]:
        responder, _, _ = make(text, transcripts_log=log)
        responder.respond_to_audio(AUDIO, Turn(), wav)

    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert "command_001.wav" in lines[0] and lines[0].endswith('"Open Chrome."')
    assert "command_002.wav" in lines[1] and lines[1].endswith('"(only the wake word)"')
    assert "command_003.wav" in lines[2] and lines[2].endswith('"(no words recognised)"')
    assert all(" 2.0s " in line and " groq " in line for line in lines)


def test_no_transcripts_log_by_default(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    responder, _, _ = make()
    responder.respond_to_audio(AUDIO, Turn(), "command_001.wav")
    assert list(tmp_path.iterdir()) == []


# --- review regressions ------------------------------------------------------


def test_turn_cancelled_before_it_starts_never_calls_speech_to_text():
    responder, parts, out = make()
    turn = Turn()
    turn.cancel()
    assert responder.respond_to_audio(AUDIO, turn, "command_001.wav") is Outcome.CANCELLED
    assert parts["transcriber"].calls == 0
    assert out == []


def test_turn_cancelled_during_speech_to_text_prints_nothing(tmp_path):
    log = tmp_path / "transcripts.log"
    responder, parts, out = make(transcripts_log=log)
    turn = Turn()
    original = parts["transcriber"].transcribe

    def transcribe_then_interrupt(audio, samplerate=SAMPLE_RATE):
        result = original(audio, samplerate)
        turn.cancel()  # the user said "Hey Jarvis" meanwhile
        return result

    parts["transcriber"].transcribe = transcribe_then_interrupt
    assert responder.respond_to_audio(AUDIO, turn, "command_001.wav") is Outcome.CANCELLED
    assert out == []
    assert parts["brain"].asked == []
    assert not log.exists()


def test_brain_cancelled_mid_reply_is_cancelled():
    from app.assistant.brain import TurnCancelled

    class CancellingBrain(FakeBrain):
        def reply(self, text, cancelled=None):
            raise TurnCancelled

    responder, parts, _out = make(brain=CancellingBrain())
    assert responder.respond_to_text("Weather?", Turn()) is Outcome.CANCELLED
    assert parts["voice"].texts == []


def test_unwritable_transcript_log_still_answers(tmp_path):
    folder = tmp_path / "logs"
    folder.write_text("a file where the folder should be")
    responder, parts, _out = make(transcripts_log=folder / "transcripts.log")
    assert responder.respond_to_audio(AUDIO, Turn(), "command_001.wav") is Outcome.ANSWERED
    assert parts["voice"].texts == SENTENCES


def test_interrupted_mid_answer_prints_nothing_more():
    # Barge-in while sentence 2 is synthesized: the session is already recording
    # the next command, so the old turn must not print over its meter.
    turn = Turn()
    holder = {}

    def interrupt_on_second(number):
        if number == 2:
            holder["responder"].interrupt(turn)

    responder, _, out = make(voice=FakeVoice(on_synthesize=interrupt_on_second))
    holder["responder"] = responder

    assert responder.respond_to_text("Weather?", turn) is Outcome.CANCELLED
    assert not any("speaking" in line for line in out)
    assert out[-1].startswith("  <<< JARVIS")  # nothing after the answer line
