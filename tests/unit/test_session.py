import wave
from concurrent.futures import Future
from dataclasses import replace

import numpy as np
import pytest

from app.assistant.responder import Outcome, Turn
from app.assistant.session import (
    CHIME_RATE,
    SessionConfig,
    State,
    VoiceSession,
)
from app.audio.chime import make_chime
from app.audio.recordings import ClipRecorder

FRAME_SIZE = 1280
# 0.08 s frames. The endpointer then ignores frames 1-4 (0.3 s), gives up on frame 5
# without speech, needs 1 speech frame to start and ends after 2 silent frames.
CONFIG = SessionConfig(
    samplerate=16_000,
    frame_size=FRAME_SIZE,
    end_silence_seconds=0.16,
    command_start_timeout_seconds=0.4,
    follow_up_seconds=0.4,
    min_speech_seconds=0.08,
    pre_roll_seconds=0.16,  # 2 frames
)
COMMAND = [0.0, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0]  # speech on frame 5, ends on frame 7
SILENCE = [0.0] * 5  # NO_SPEECH on frame 5
WAKE = 0.9


class FakeDetector:
    def __init__(self):
        self.scores: list[float] = []
        self.calls = 0
        self.resets = 0

    def score(self, frame):
        self.calls += 1
        return self.scores.pop(0) if self.scores else 0.0

    def reset(self):
        self.resets += 1


class FakeVad:
    def __init__(self):
        self.probabilities: list[float] = []
        self.resets = 0

    def probability(self, frame):
        return self.probabilities.pop(0) if self.probabilities else 0.0

    def reset(self):
        self.resets += 1


class FakeResponder:
    def __init__(self):
        self.calls = []
        self.interrupted: list[Turn] = []

    def respond_to_audio(self, audio, turn, wav_name=""):
        self.calls.append((audio, turn, wav_name))

    def interrupt(self, turn):
        self.interrupted.append(turn)
        turn.cancel()


class FakePlayer:
    def __init__(self):
        self.played = []
        self.stops = 0
        self.busy = False

    def play(self, audio, samplerate):
        self.played.append((audio, samplerate))
        return True

    def stop(self):
        self.stops += 1


class FakeSubmit:
    """Like ThreadPoolExecutor.submit, but nothing runs: the test settles each Future."""

    def __init__(self):
        self.calls = []
        self.futures: list[Future] = []

    def __call__(self, fn, *args):
        future = Future()
        self.calls.append((fn, args))
        self.futures.append(future)
        return future


class Rig:
    def __init__(self, config=CONFIG, recorder=None):
        self.detector = FakeDetector()
        self.vad = FakeVad()
        self.responder = FakeResponder()
        self.player = FakePlayer()
        self.submit = FakeSubmit()
        self.lines: list[str] = []
        self.session = VoiceSession(
            config,
            detector=self.detector,
            vad=self.vad,
            responder=self.responder,
            player=self.player,
            submit=self.submit,
            recorder=recorder,
            out=self.lines.append,
            meter=False,
        )
        self._next = 1

    @property
    def state(self):
        return self.session.state

    @property
    def text(self):
        return "".join(self.lines)

    def feed(self, n=1) -> list[np.ndarray]:
        """Feed n frames, each filled with its own number so audio can be traced."""
        frames = []
        for _ in range(n):
            frame = np.full(FRAME_SIZE, self._next, dtype=np.int16)
            self._next += 1
            self.session.feed(frame)
            frames.append(frame)
        return frames

    def wake(self) -> np.ndarray:
        self.detector.scores.append(WAKE)
        return self.feed()[0]

    def say(self, probabilities=COMMAND) -> list[np.ndarray]:
        self.vad.probabilities.extend(probabilities)
        return self.feed(len(probabilities))

    def command(self) -> Future:
        """Wake word, then a command: leaves the session RESPONDING."""
        self.wake()
        self.say()
        assert self.state is State.RESPONDING
        return self.submit.futures[-1]

    def answer(self, outcome) -> None:
        self.submit.futures[-1].set_result(outcome)
        self.feed()


def read_wav(path):
    with wave.open(str(path), "rb") as wav:
        return wav.getframerate(), np.frombuffer(wav.readframes(wav.getnframes()), np.int16)


# --- WAITING -------------------------------------------------------------


def test_starts_waiting_and_ignores_scores_below_threshold():
    rig = Rig()
    assert rig.state is State.WAITING
    rig.detector.scores.extend([0.1, 0.49])
    rig.feed(3)
    assert rig.state is State.WAITING
    assert rig.session.detections == 0
    assert rig.session.peak == pytest.approx(0.49)
    assert rig.player.played == []
    assert rig.detector.calls == 3


def test_wake_word_plays_chime_saves_detect_clip_and_listens(tmp_path):
    rig = Rig(recorder=ClipRecorder(tmp_path, 16_000))
    before = rig.feed(2)
    assert rig.state is State.WAITING
    rig.detector.scores.append(0.5)  # exactly the threshold counts
    woke = rig.feed()[0]

    assert rig.state is State.LISTENING
    assert rig.session.detections == 1
    assert rig.vad.resets == 1
    assert "DETECTED" in rig.text
    [(chime, rate)] = rig.player.played
    assert rate == CHIME_RATE
    np.testing.assert_array_equal(chime, make_chime(CHIME_RATE))
    # The detect clip is the pre-roll: the last 0.16 s (2 frames) up to the wake word.
    rate, audio = read_wav(tmp_path / "detect_001.wav")
    assert rate == 16_000
    np.testing.assert_array_equal(audio, np.concatenate([before[1], woke]))


def test_detector_is_not_scored_while_listening():
    rig = Rig()
    rig.wake()
    calls = rig.detector.calls
    rig.detector.scores.extend([WAKE] * 3)
    rig.feed(3)
    assert rig.detector.calls == calls
    assert rig.session.detections == 1


# --- LISTENING -------------------------------------------------------------


def test_command_is_submitted_with_its_frames_and_clip_name(tmp_path):
    rig = Rig(recorder=ClipRecorder(tmp_path, 16_000))
    rig.wake()
    resets = rig.detector.resets
    frames = rig.say(COMMAND[:-1])
    assert rig.state is State.LISTENING  # one silent frame is not the end yet
    frames += rig.say([0.0])

    assert rig.state is State.RESPONDING
    assert rig.session.commands == 1
    [(fn, (audio, turn, name))] = rig.submit.calls
    assert fn == rig.responder.respond_to_audio
    np.testing.assert_array_equal(audio, np.concatenate(frames))  # the wake frame excluded
    assert isinstance(turn, Turn) and not turn.cancelled
    assert name == "command_001.wav"
    np.testing.assert_array_equal(read_wav(tmp_path / "command_001.wav")[1], audio)
    assert rig.detector.resets == resets + 1  # fresh state to hear an interruption
    assert "COMMAND" in rig.text and "command_001.wav" in rig.text


def test_without_recorder_command_has_no_file_name():
    rig = Rig()
    rig.command()
    [(_, (_, _, name))] = rig.submit.calls
    assert name == ""


def test_command_longer_than_max_is_cut_off():
    rig = Rig(replace(CONFIG, max_command_seconds=0.8))  # 10 frames
    rig.wake()
    rig.vad.probabilities.extend([0.9] * 20)
    rig.feed(9)
    assert rig.state is State.LISTENING
    rig.feed()
    assert rig.state is State.RESPONDING
    [(_, (audio, _, _))] = rig.submit.calls
    assert audio.size == 10 * FRAME_SIZE
    assert "max_length" in rig.text


def test_no_speech_after_wake_word_goes_back_to_waiting():
    rig = Rig()
    rig.wake()
    resets = rig.detector.resets
    rig.say(SILENCE[:-1])
    assert rig.state is State.LISTENING
    rig.say([0.0])

    assert rig.state is State.WAITING
    assert rig.session.commands == 0
    assert rig.submit.calls == []
    assert rig.detector.resets == resets + 1
    assert "no command heard" in rig.text
    assert "conversation over" not in rig.text


def test_speech_only_during_the_ignored_start_is_no_command():
    rig = Rig()
    rig.wake()
    rig.say([0.9, 0.9, 0.9, 0.9, 0.0])  # the tail of the wake word, then nothing
    assert rig.state is State.WAITING
    assert rig.submit.calls == []


# --- RESPONDING ------------------------------------------------------------


def test_stays_responding_while_turn_runs_or_player_is_busy():
    rig = Rig()
    future = rig.command()
    rig.feed(3)
    assert rig.state is State.RESPONDING

    rig.player.busy = True  # the reply is still being spoken
    future.set_result(Outcome.ANSWERED)
    rig.feed(3)
    assert rig.state is State.RESPONDING

    rig.player.busy = False
    rig.feed()
    assert rig.state is State.LISTENING  # follow-up window
    assert len(rig.player.played) == 2  # wake chime + follow-up chime
    assert "follow-up" in rig.text


def test_silence_in_follow_up_ends_the_conversation():
    rig = Rig()
    rig.command()
    rig.answer(Outcome.ANSWERED)
    assert rig.state is State.LISTENING
    resets = rig.detector.resets

    rig.say(SILENCE)
    assert rig.state is State.WAITING
    assert "conversation over" in rig.text
    assert "no command heard" not in rig.text
    assert rig.detector.resets == resets + 1


def test_follow_up_command_is_a_new_clip_without_detect_file(tmp_path):
    rig = Rig(recorder=ClipRecorder(tmp_path, 16_000))
    rig.command()
    rig.answer(Outcome.ANSWERED)
    frames = rig.say()

    assert rig.state is State.RESPONDING
    assert rig.session.commands == 2
    assert rig.session.detections == 1
    assert len(rig.submit.calls) == 2
    _, (audio, turn, name) = rig.submit.calls[1]
    assert name == "command_002.wav"
    np.testing.assert_array_equal(audio, np.concatenate(frames))
    assert turn is not rig.submit.calls[0][1][1]
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "command_001.wav",
        "command_002.wav",
        "detect_001.wav",
    ]


def test_no_follow_up_window_when_disabled():
    rig = Rig(replace(CONFIG, follow_up_seconds=0))
    rig.command()
    resets = rig.detector.resets
    rig.answer(Outcome.ANSWERED)
    assert rig.state is State.WAITING
    assert len(rig.player.played) == 1  # only the wake chime
    assert rig.detector.resets == resets + 1


def test_wake_word_only_listens_again_without_follow_up():
    rig = Rig()
    rig.command()
    rig.answer(Outcome.WAKE_ONLY)
    assert rig.state is State.LISTENING
    assert len(rig.player.played) == 2
    rig.say(SILENCE)
    assert rig.state is State.WAITING
    assert "no command heard" in rig.text  # a normal command window, not a follow-up
    assert "conversation over" not in rig.text


@pytest.mark.parametrize("outcome", [Outcome.NOTHING, Outcome.FAILED, Outcome.CANCELLED])
def test_turn_without_answer_goes_back_to_waiting(outcome):
    rig = Rig()
    rig.command()
    resets = rig.detector.resets
    rig.answer(outcome)
    assert rig.state is State.WAITING
    assert len(rig.player.played) == 1
    assert rig.detector.resets == resets + 1


def test_crashed_turn_goes_back_to_waiting_and_session_continues():
    rig = Rig()
    future = rig.command()
    future.set_exception(RuntimeError("boom"))
    rig.feed()
    assert rig.state is State.WAITING

    rig.command()  # the session still works
    assert rig.session.commands == 2


# --- barge-in --------------------------------------------------------------


def test_interrupting_a_turn_that_has_not_started_cancels_it():
    rig = Rig()
    pending = rig.command()  # submitted but not running yet
    rig.detector.scores.append(0.5)
    rig.feed()
    assert pending.cancelled()
    assert rig.state is State.LISTENING


def test_wake_word_while_responding_interrupts_the_turn(tmp_path):
    rig = Rig(recorder=ClipRecorder(tmp_path, 16_000))
    old = rig.command()
    old.set_running_or_notify_cancel()  # the turn is already running on its thread
    [(_, (_, old_turn, _))] = rig.submit.calls
    rig.feed(2)
    rig.detector.scores.append(0.5)
    rig.feed()

    assert not old.cancelled()  # a running turn cannot be cancelled, only abandoned
    assert rig.responder.interrupted == [old_turn]
    assert old_turn.cancelled
    assert rig.session.detections == 2
    assert rig.state is State.LISTENING
    assert len(rig.player.played) == 2  # chime again: "go ahead"
    assert "interrupted" in rig.text
    assert (tmp_path / "detect_002.wav").exists()

    # The old turn finishing late is ignored: no follow-up, no state change.
    old.set_result(Outcome.ANSWERED)
    rig.say()
    assert rig.state is State.RESPONDING
    assert len(rig.submit.calls) == 2
    assert rig.submit.calls[1][1][2] == "command_002.wav"
    rig.feed(3)
    assert rig.state is State.RESPONDING  # waits for the new turn, not the old one

    rig.answer(Outcome.NOTHING)
    assert rig.state is State.WAITING


def test_barge_in_disabled_ignores_wake_word_while_responding():
    rig = Rig(replace(CONFIG, barge_in=False))
    rig.command()
    calls = rig.detector.calls
    rig.detector.scores.extend([0.99, 0.99])
    rig.feed(2)

    assert rig.state is State.RESPONDING
    assert rig.detector.calls == calls
    assert rig.responder.interrupted == []
    assert rig.session.detections == 1


def test_low_score_while_responding_does_not_interrupt():
    rig = Rig()
    rig.command()
    rig.detector.scores.extend([0.3, 0.49])
    rig.feed(2)
    assert rig.state is State.RESPONDING
    assert rig.responder.interrupted == []


# --- stop, chime, counters -------------------------------------------------


def test_stop_interrupts_the_current_turn_and_the_player():
    rig = Rig()
    rig.command()
    [(_, (_, turn, _))] = rig.submit.calls
    rig.session.stop()
    assert rig.responder.interrupted == [turn]
    assert turn.cancelled
    assert rig.player.stops == 1

    rig.answer(Outcome.CANCELLED)
    assert rig.state is State.WAITING


def test_stop_without_a_turn_only_stops_the_player():
    rig = Rig()
    rig.session.stop()
    assert rig.responder.interrupted == []
    assert rig.player.stops == 1


def test_no_chime_when_disabled():
    rig = Rig(replace(CONFIG, chime=False))
    rig.command()
    rig.answer(Outcome.ANSWERED)
    assert rig.state is State.LISTENING
    rig.say()
    rig.answer(Outcome.WAKE_ONLY)
    assert rig.state is State.LISTENING
    assert rig.player.played == []


def test_counters_track_detections_and_commands():
    rig = Rig()
    for _ in range(3):
        rig.command()
        rig.answer(Outcome.NOTHING)
    rig.wake()
    rig.say(SILENCE)
    assert rig.session.detections == 4
    assert rig.session.commands == 3
    assert rig.state is State.WAITING


# --- review regressions ------------------------------------------------------


def test_question_said_while_a_repeated_wake_word_was_checked_is_kept():
    # "Hey Jarvis" ... "Hey Jarvis" (recorded as the command) ... then the real
    # question starts while that clip is still being transcribed.
    rig = Rig()
    rig.command()
    question = rig.feed(3)  # heard while RESPONDING: the start of the question
    rig.submit.futures[-1].set_result(Outcome.WAKE_ONLY)
    # The next frame delivers WAKE_ONLY; the 4 frames heard meanwhile are replayed
    # into the new recording (the endpointer ignores its first 0.3 s, 4 frames).
    rig.vad.probabilities.extend([0.0, 0.0, 0.0, 0.0])
    rig.feed()
    assert rig.state is State.LISTENING
    rig.say([0.9, 0.0, 0.0])  # the rest of the question, then silence
    assert rig.state is State.RESPONDING
    audio = rig.submit.calls[-1][1][0]
    first_samples = audio.reshape(-1, FRAME_SIZE)[:, 0]
    assert list(first_samples[:3]) == [f[0] for f in question]


def test_failed_clip_write_does_not_stop_the_conversation(tmp_path, monkeypatch):
    from app.audio import recordings

    def broken(*args, **kwargs):
        raise PermissionError("locked by OneDrive")

    monkeypatch.setattr(recordings, "save_wav", broken)
    rig = Rig(recorder=ClipRecorder(tmp_path, 16_000))
    rig.command()  # wake word and command both "fail" to save
    assert rig.state is State.RESPONDING
    assert rig.submit.calls[-1][1][2] == ""  # no file name, but the turn still runs


def test_slow_wake_only_check_still_leaves_a_full_listening_window():
    # The repeated "Hey Jarvis" took a slow STT call (here 4x the start timeout) to
    # check, with silence meanwhile. Replaying that silence must not use up the
    # start timeout: after the chime the user still gets the whole window.
    rig = Rig()
    rig.command()
    rig.feed(20)
    rig.answer(Outcome.WAKE_ONLY)  # replays 21 silent frames
    assert rig.state is State.LISTENING
    rig.feed(4)  # one frame short of the 0.4 s start timeout
    assert rig.state is State.LISTENING
    assert "no command heard" not in rig.text
    rig.say([0.9, 0.0, 0.0])
    assert rig.state is State.RESPONDING


def test_question_late_in_a_long_wake_only_check_is_kept():
    rig = Rig()
    rig.command()
    busy = rig.feed(20)  # the question starts 1.2 s in, after the timeout's worth
    rig.vad.probabilities.extend([0.0] * 15 + [0.9, 0.0, 0.0])
    rig.answer(Outcome.WAKE_ONLY)
    assert rig.state is State.RESPONDING  # the question was found in the replay
    audio = rig.submit.calls[-1][1][0].reshape(-1, FRAME_SIZE)[:, 0]
    assert list(audio) == [f[0] for f in busy[:18]]
