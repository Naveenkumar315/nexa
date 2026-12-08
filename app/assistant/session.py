"""The conversation loop as a state machine, fed one microphone frame at a time.

    WAITING ──wake word──► LISTENING ──command ends──► RESPONDING
       ▲                    ▲   │                     │  (worker thread: STT, LLM,
       │                    │   └──nothing said───────┤   TTS; the mic loop keeps
       │                    │                         │   listening meanwhile)
       │                    ├──follow-up window───────┤ answered
       │                    ├──"Hey Jarvis" again─────┤ only the wake word was heard
       │                    └──wake word = interrupt──┤ barge-in while Jarvis talks
       └──────────────────────────────────────────────┘ no words, failure

Kept free of the microphone and threads, so every transition is unit-tested.
"""

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import numpy as np

from app.assistant.responder import Outcome, Responder, Turn
from app.audio.chime import make_chime
from app.audio.endpointer import Endpointer, EndReason
from app.audio.microphone import rms_dbfs
from app.audio.player import AudioPlayer
from app.audio.recordings import ClipRecorder
from app.audio.ring_buffer import RingBuffer
from app.core.config import Settings
from app.core.logging import get_logger

log = get_logger(__name__)

CHIME_RATE = 24_000


class State(StrEnum):
    WAITING = "waiting"  # for the wake word
    LISTENING = "listening"  # recording a command
    RESPONDING = "responding"  # thinking and talking


class WakeWord(Protocol):
    def score(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


class SpeechProbability(Protocol):
    def probability(self, frame: np.ndarray) -> float: ...
    def reset(self) -> None: ...


Submit = Callable[..., Future]  # run fn(*args) somewhere else; see app.core.threads


@dataclass(frozen=True)
class SessionConfig:
    samplerate: int = 16_000
    frame_size: int = 1280
    wake_threshold: float = 0.5
    vad_threshold: float = 0.5
    end_silence_seconds: float = 1.0
    command_start_timeout_seconds: float = 4.0
    max_command_seconds: float = 15.0
    min_speech_seconds: float = 0.25
    pre_roll_seconds: float = 1.0
    follow_up_seconds: float = 5.0
    barge_in: bool = True
    chime: bool = True

    @property
    def frame_seconds(self) -> float:
        return self.frame_size / self.samplerate

    @classmethod
    def from_settings(cls, s: Settings) -> "SessionConfig":
        return cls(
            samplerate=s.sample_rate,
            frame_size=s.frame_size,
            wake_threshold=s.wake_word_threshold,
            vad_threshold=s.vad_threshold,
            end_silence_seconds=s.end_silence_seconds,
            command_start_timeout_seconds=s.command_start_timeout_seconds,
            max_command_seconds=s.max_command_seconds,
            min_speech_seconds=s.min_speech_seconds,
            pre_roll_seconds=s.pre_roll_seconds,
            follow_up_seconds=s.follow_up_seconds,
            barge_in=s.barge_in,
            chime=s.wake_chime,
        )


class VoiceSession:
    def __init__(
        self,
        config: SessionConfig,
        *,
        detector: WakeWord,
        vad: SpeechProbability,
        responder: Responder,
        player: AudioPlayer,
        submit: Submit,
        recorder: ClipRecorder | None = None,
        out: Callable[[str], None] = print,
        meter: bool = True,
    ) -> None:
        self.config = config
        self.detector = detector
        self.vad = vad
        self.responder = responder
        self.player = player
        self.submit = submit
        self.recorder = recorder
        self._out = out
        self._meter = meter
        self._chime = make_chime(CHIME_RATE)
        self._ring = RingBuffer(max(1, int(config.pre_roll_seconds * config.samplerate)))

        self.state = State.WAITING
        self.detections = 0
        self.commands = 0
        self.peak = 0.0

        self._frames: list[np.ndarray] = []
        self._endpointer: Endpointer | None = None
        self._follow_up = False
        self._clip = ""
        self._turn: Turn | None = None
        self._future: Future | None = None
        # What the mic heard while a turn was running: if it turns out the command
        # was only a repeated "Hey Jarvis", the real question may already be in here.
        self._heard_while_busy: deque[np.ndarray] = deque(
            maxlen=max(1, round(config.max_command_seconds / config.frame_seconds))
        )

    def feed(self, frame: np.ndarray) -> None:
        """Process one microphone frame (frame_size int16 samples)."""
        self._ring.write(frame)
        if self.state is State.WAITING:
            self._wait_for_wake_word(frame)
        elif self.state is State.LISTENING:
            self._record(frame)
        else:
            self._respond(frame)

    def stop(self) -> None:
        """Interrupt whatever is being said (Ctrl+C)."""
        if self._turn is not None:
            self.responder.interrupt(self._turn)
        self.player.stop()

    # --- WAITING ---------------------------------------------------------

    def _wait_for_wake_word(self, frame: np.ndarray) -> None:
        score = self.detector.score(frame)
        self.peak = max(self.peak, score)
        if self._meter:
            bars = int(score * 30)
            print(
                f"\r{rms_dbfs(frame):6.1f}dB  {score:5.3f} |{'#' * bars:<30}| "
                f"peak={self.peak:.3f} hits={self.detections}   ",
                end="",
                flush=True,
            )
        if score >= self.config.wake_threshold:
            self._woke(score)

    def _woke(self, score: float) -> None:
        self.detections += 1
        self._clip = ""
        if self.recorder is not None:
            self._clip = self.recorder.new_clip()
            self.recorder.save("detect", self._clip, self._ring.read_last(self._ring.capacity))
        self._out(f"\n  >>> DETECTED  score={score:.3f}  listening...")
        log.info("wakeword.detected", score=round(score, 3), clip=self._clip)
        self._listen(self.config.command_start_timeout_seconds, follow_up=False)

    # --- LISTENING -------------------------------------------------------

    def _listen(self, start_timeout: float, *, follow_up: bool, replaying: int = 0) -> None:
        """Start recording a command. `replaying` frames heard earlier are about to be
        fed in first: they get time of their own, so the user still has the full
        start_timeout from the chime on, however long those frames are."""
        if self.config.chime:
            self.player.play(self._chime, CHIME_RATE)
        c = self.config
        earlier = replaying * c.frame_seconds
        self._endpointer = Endpointer(
            frame_seconds=c.frame_seconds,
            speech_threshold=c.vad_threshold,
            end_silence_seconds=c.end_silence_seconds,
            start_timeout_seconds=start_timeout + earlier,
            max_seconds=c.max_command_seconds + earlier,
            min_speech_seconds=c.min_speech_seconds,
        )
        self._frames = []
        self._follow_up = follow_up
        self.vad.reset()
        self.state = State.LISTENING

    def _record(self, frame: np.ndarray) -> None:
        self._frames.append(frame)
        probability = self.vad.probability(frame)
        reason = self._endpointer.update(probability)
        if self._meter:
            bars = int(probability * 30)
            print(
                f"\r{rms_dbfs(frame):6.1f}dB  REC {len(self._frames) * self.config.frame_seconds:4.1f}s "
                f"speech={probability:4.2f} |{'#' * bars:<30}|   ",
                end="",
                flush=True,
            )
        if reason is None:
            return

        seconds = len(self._frames) * self.config.frame_seconds
        if reason is EndReason.NO_SPEECH:
            if self._follow_up:
                self._out("\n  ... conversation over: say the wake word to talk again\n")
            else:
                self._out("\n  ... no command heard, back to waiting for the wake word\n")
            log.info("command.none", waited=round(seconds, 1), follow_up=self._follow_up)
            self._wait()
            return

        self.commands += 1
        audio = np.concatenate(self._frames)
        self._frames = []
        name = ""
        if self.recorder is not None:
            name = self.recorder.save("command", self._clip or self.recorder.new_clip(), audio)
            self._clip = ""
        self._out(f"\n  <<< COMMAND  {seconds:.1f}s ({reason})  {name}")
        log.info("command.recorded", seconds=round(seconds, 1), reason=str(reason), file=name)

        self._turn = Turn()
        self._future = self.submit(self.responder.respond_to_audio, audio, self._turn, name)
        self.detector.reset()  # fresh wake-word state, to listen for an interruption
        self._heard_while_busy.clear()
        self.state = State.RESPONDING

    # --- RESPONDING ------------------------------------------------------

    def _respond(self, frame: np.ndarray) -> None:
        self._heard_while_busy.append(frame)
        if self.config.barge_in:
            score = self.detector.score(frame)
            if score >= self.config.wake_threshold:
                self._out("\n  (interrupted)")
                log.info("turn.interrupted", score=round(score, 3))
                self.responder.interrupt(self._turn)
                self._future.cancel()  # only stops it if it has not started yet
                self._turn = None
                self._future = None  # left to finish on its own; its result is ignored
                self._woke(score)
                return

        if not self._future.done() or self.player.busy:
            return
        try:
            outcome = self._future.result()
        except Exception:  # a bug in one turn must not end the session
            log.exception("turn.crashed")
            outcome = Outcome.FAILED
        self._future = None
        self._turn = None

        if outcome is Outcome.ANSWERED and self.config.follow_up_seconds > 0:
            self._out(f"  (listening {self.config.follow_up_seconds:.0f}s for a follow-up...)")
            self._listen(self.config.follow_up_seconds, follow_up=True)
        elif outcome is Outcome.WAKE_ONLY:
            heard = list(self._heard_while_busy)
            self._listen(
                self.config.command_start_timeout_seconds, follow_up=False, replaying=len(heard)
            )
            # Catch up on anything said while the repeated wake word was checked.
            for earlier in heard:
                if self.state is not State.LISTENING:
                    break
                self._record(earlier)
        else:
            self._wait()

    def _wait(self) -> None:
        self.detector.reset()
        self.state = State.WAITING
