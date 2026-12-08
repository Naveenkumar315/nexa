"""What every text-to-speech engine shares: the result, the interface and the error."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from app.core.service import ServiceError


@dataclass(frozen=True)
class Speech:
    audio: np.ndarray  # mono float32 samples in [-1, 1]
    samplerate: int
    engine: str  # e.g. "edge" or "piper"
    elapsed_seconds: float

    @property
    def seconds(self) -> float:
        return self.audio.size / self.samplerate


class SpeechError(ServiceError):
    """An engine could not synthesize speech, so a fallback engine should take over."""


class TextToSpeech(Protocol):
    name: str

    def synthesize(self, text: str) -> Speech:
        """Turn text into audio. Raises SpeechError on failure."""
        ...
