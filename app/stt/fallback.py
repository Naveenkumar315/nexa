"""Chain speech-to-text engines: the first one that succeeds wins."""

import time
from collections.abc import Callable, Sequence

import numpy as np

from app.core.logging import get_logger
from app.stt.base import SAMPLE_RATE, SpeechToText, Transcript, TranscriptionError

log = get_logger(__name__)


class FallbackTranscriber:
    """Tries each engine in order, e.g. Groq first and local Whisper if Groq fails.

    An engine that fails with a cooldown is skipped until the cooldown ends, so an
    outage or a bad API key costs one slow command, not every command. The last
    engine is never skipped: it is the safety net.
    """

    def __init__(
        self,
        engines: Sequence[SpeechToText],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not engines:
            raise ValueError("need at least one speech-to-text engine")
        self.engines = list(engines)
        self.name = "+".join(engine.name for engine in self.engines)
        self._clock = clock
        self._skip_until: dict[str, float] = {}

    def transcribe(self, audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> Transcript:
        errors: list[TranscriptionError] = []
        last = len(self.engines) - 1

        for position, engine in enumerate(self.engines):
            now = self._clock()
            if position < last and self._skip_until.get(engine.name, 0.0) > now:
                log.debug("stt.engine_skipped", engine=engine.name)
                continue
            try:
                transcript = engine.transcribe(audio, samplerate)
            except TranscriptionError as exc:
                errors.append(exc)
                if exc.cooldown_seconds:
                    self._skip_until[engine.name] = now + exc.cooldown_seconds
                log.warning(
                    "stt.engine_failed",
                    engine=engine.name,
                    error=str(exc),
                    skip_seconds=exc.cooldown_seconds,
                )
                continue

            self._skip_until.pop(engine.name, None)
            if errors:
                log.info("stt.fell_back", used=engine.name, failed=[e.engine for e in errors])
            return transcript

        raise TranscriptionError(
            "every speech-to-text engine failed: " + "; ".join(f"{e.engine}: {e}" for e in errors),
            engine=self.name,
        )
