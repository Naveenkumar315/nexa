"""One turn of conversation: command audio -> text -> answer -> spoken reply.

Runs on a worker thread, so the microphone loop keeps listening (for "Hey Jarvis"
to interrupt) while Jarvis thinks and talks.
"""

import threading
import time
from collections.abc import Callable
from enum import StrEnum
from pathlib import Path

import numpy as np

from app.assistant.brain import Brain, TurnCancelled
from app.audio.player import AudioPlayer
from app.audio.recordings import log_transcript
from app.core.logging import get_logger
from app.llm.base import LLMError
from app.stt.base import SAMPLE_RATE, SpeechToText, TranscriptionError
from app.stt.cleanup import clean_transcript, strip_wake_phrase
from app.tts.base import SpeechError, TextToSpeech
from app.tts.text import speakable, split_sentences

log = get_logger(__name__)

NO_BRAIN = "Sorry, I can't reach my brain right now. Please try again in a moment."
MAX_SPEECH_FAILURES = 2  # sentences in a row before giving up on speaking


class Outcome(StrEnum):
    ANSWERED = "answered"  # Jarvis replied
    WAKE_ONLY = "wake_only"  # the recording held only "Hey Jarvis": listen again
    NOTHING = "nothing"  # no words recognised
    FAILED = "failed"  # speech-to-text or the LLM failed
    CANCELLED = "cancelled"  # interrupted by the wake word


class Turn:
    """One command and its reply. Cancelled when the user interrupts."""

    def __init__(self) -> None:
        self._cancelled = threading.Event()

    @property
    def cancelled(self) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()


class Responder:
    def __init__(
        self,
        transcriber: SpeechToText | None,
        brain: Brain,
        voice: TextToSpeech | None,
        player: AudioPlayer,
        *,
        stt_prompt: str | None = None,
        transcripts_log: Path | None = None,
        out: Callable[[str], None] = print,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.transcriber = transcriber
        self.brain = brain
        self.voice = voice  # None: print replies without speaking them
        self.player = player
        self.stt_prompt = stt_prompt
        self.transcripts_log = transcripts_log
        self._out = out
        self._clock = clock
        # Held while checking a turn is still wanted and queuing its audio, so an
        # interrupted turn can never queue one more sentence after the cut-off.
        self._speaking = threading.Lock()

    def interrupt(self, turn: Turn) -> None:
        """Stop this turn: silence the speaker and drop the rest of the answer."""
        with self._speaking:
            turn.cancel()
            self.player.stop()

    def respond_to_audio(self, audio: np.ndarray, turn: Turn, wav_name: str = "") -> Outcome:
        started = self._clock()
        if self.transcriber is None:
            raise RuntimeError("respond_to_audio needs a transcriber")
        if turn.cancelled:  # interrupted before it started: do not spend an STT call
            return Outcome.CANCELLED
        try:
            transcript = self.transcriber.transcribe(audio, SAMPLE_RATE)
        except TranscriptionError as exc:
            if turn.cancelled:
                return Outcome.CANCELLED
            self._out(f"  !!! could not transcribe: {exc}\n")
            log.error("command.transcription_failed", file=wav_name, error=str(exc))
            return Outcome.FAILED
        if turn.cancelled:  # the user has moved on: say nothing about the old command
            return Outcome.CANCELLED

        text = clean_transcript(transcript.text, self.stt_prompt)
        # Empty after cleanup: either only "Hey Jarvis" was said (listen again), or
        # Whisper echoed its spelling prompt from noise (nothing was said).
        wake_only = not text and bool(transcript.text) and not strip_wake_phrase(transcript.text)
        log.info(
            "command.transcribed",
            text=text,
            raw=transcript.text,
            engine=transcript.engine,
            file=wav_name,
            seconds=round(transcript.elapsed_seconds, 2),
        )
        if text:
            heard = text
        elif wake_only:
            heard = "(only the wake word)"
        else:
            heard = "(no words recognised)"
        self._log_transcript(wav_name, heard, audio.size / SAMPLE_RATE, transcript.engine)

        if wake_only:
            self._out("  (only the wake word: go ahead, I'm listening)")
            return Outcome.WAKE_ONLY
        if not text:
            self._out("  (no words recognised)\n")
            return Outcome.NOTHING

        self._out(
            f'  >>> YOU     "{text}"  ({transcript.engine} {transcript.elapsed_seconds:.1f}s)'
        )
        return self.respond_to_text(text, turn, started=started)

    def respond_to_text(self, text: str, turn: Turn, started: float | None = None) -> Outcome:
        started = self._clock() if started is None else started
        if turn.cancelled:
            return Outcome.CANCELLED
        try:
            reply = self.brain.reply(text, cancelled=lambda: turn.cancelled)
        except TurnCancelled:
            return Outcome.CANCELLED
        except LLMError as exc:
            if turn.cancelled:
                return Outcome.CANCELLED
            log.error("brain.failed", error=str(exc))
            self._out(f"  !!! no answer: {exc}")
            self.speak(NO_BRAIN, turn)
            return Outcome.FAILED
        if turn.cancelled:
            return Outcome.CANCELLED

        tools = f", {'+'.join(reply.tools_used)}" if reply.tools_used else ""
        self._out(f'  <<< JARVIS  "{reply.text}"  ({reply.engine} {reply.llm_seconds:.1f}s{tools})')
        first_audio = self.speak(reply.text, turn)
        if turn.cancelled:
            # Interrupted mid-answer: the session has moved on, so stay quiet.
            return Outcome.CANCELLED
        if first_audio is not None:
            wait = first_audio - started
            self._out(f"      (speaking {wait:.1f}s after you finished)\n")
            log.info(
                "turn.answered",
                llm_seconds=round(reply.llm_seconds, 2),
                first_audio_seconds=round(wait, 2),
                tools=list(reply.tools_used),
            )
        else:
            self._out("")
        return Outcome.ANSWERED

    def speak(self, text: str, turn: Turn) -> float | None:
        """Speak text sentence by sentence: sentence N+1 is synthesized while
        sentence N plays. Returns when the first audio was queued, or None.

        A sentence no voice can say is skipped; two failures in a row mean the
        voices are down, so the rest is left as printed text."""
        if self.voice is None:
            return None
        first_audio = None
        failures = 0
        for sentence in split_sentences(speakable(text)):
            if turn.cancelled:
                break
            try:
                speech = self.voice.synthesize(sentence)
            except SpeechError as exc:
                failures += 1
                log.error("tts.failed", error=str(exc), sentence=sentence)
                if failures >= MAX_SPEECH_FAILURES:
                    self._out(f"  !!! could not speak: {exc}")
                    break
                continue
            failures = 0
            with self._speaking:
                if turn.cancelled:
                    break
                if not self.player.play(speech.audio, speech.samplerate):
                    self._out("  !!! no speaker available; check OUTPUT_DEVICE_NAME")
                    break
            if first_audio is None:
                first_audio = self._clock()
        return first_audio

    def _log_transcript(self, wav_name: str, heard: str, seconds: float, engine: str) -> None:
        if self.transcripts_log is None:
            return
        try:
            log_transcript(self.transcripts_log, wav_name, heard, seconds, engine)
        except OSError as exc:  # a locked or full disk must not cost the answer
            log.warning("transcript_log.failed", error=str(exc))
