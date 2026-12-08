"""What every speech-to-text engine shares: the result, the interface and the error."""

import io
import math
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

SAMPLE_RATE = 16_000  # Whisper, local or on Groq, works on 16 kHz mono

# A TranscriptionError cooldown meaning "do not try this engine again this session".
FOREVER = math.inf


@dataclass(frozen=True)
class Transcript:
    text: str
    engine: str  # the engine that produced it, e.g. "groq" or "local"
    language: str | None
    audio_seconds: float
    elapsed_seconds: float


class TranscriptionError(Exception):
    """An engine could not transcribe, so a fallback engine should take over.

    `cooldown_seconds` tells the fallback how long to leave this engine alone:
    None if only this request failed, a number for a rate limit or an outage,
    FOREVER for something that will not fix itself, such as a rejected API key.
    """

    def __init__(self, message: str, *, engine: str, cooldown_seconds: float | None = None) -> None:
        super().__init__(message)
        self.engine = engine
        self.cooldown_seconds = cooldown_seconds


class SpeechToText(Protocol):
    name: str

    def transcribe(self, audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> Transcript:
        """Turn 16 kHz mono int16 audio into text. Raises TranscriptionError on failure."""
        ...


def check_audio(audio: np.ndarray, samplerate: int) -> np.ndarray:
    """Validate the input every engine expects and return it as 1-D int16."""
    if samplerate != SAMPLE_RATE:
        raise ValueError(f"audio is {samplerate} Hz, Whisper needs {SAMPLE_RATE}")
    return np.asarray(audio, dtype=np.int16).reshape(-1)


def to_wav_bytes(audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> bytes:
    """Encode int16 mono samples as an in-memory WAV file, for upload."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(samplerate)
        wav.writeframes(np.asarray(audio, dtype=np.int16).tobytes())
    return buffer.getvalue()


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1:
            raise ValueError(f"{path.name} must be {SAMPLE_RATE} Hz mono")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
