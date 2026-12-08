"""Chain speech-to-text engines: the first one that succeeds wins."""

import time
from collections.abc import Callable, Sequence

import numpy as np

from app.core.fallback import FallbackChain
from app.stt.base import SAMPLE_RATE, SpeechToText, Transcript, TranscriptionError


class FallbackTranscriber:
    """Tries each engine in order, e.g. Groq first and local Whisper if Groq fails.

    An engine that fails with a cooldown is skipped until the cooldown ends; the
    last engine is never skipped. See app.core.fallback.FallbackChain.
    """

    def __init__(
        self,
        engines: Sequence[SpeechToText],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._chain = FallbackChain(engines, kind="stt", error_type=TranscriptionError, clock=clock)
        self.engines = self._chain.engines
        self.name = self._chain.name

    def transcribe(self, audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> Transcript:
        return self._chain.run(lambda engine: engine.transcribe(audio, samplerate))
