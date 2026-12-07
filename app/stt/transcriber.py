"""Speech-to-text with faster-whisper, running locally on the CPU.

Transcribe saved recordings with: python -m app.stt.transcriber [file.wav ...]
With no files, it transcribes the newest command_NNN.wav.
"""

import sys
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger

log = get_logger(__name__)

SAMPLE_RATE = 16_000  # what Whisper expects


@dataclass(frozen=True)
class Transcript:
    text: str
    language: str
    audio_seconds: float
    elapsed_seconds: float


class Transcriber:
    """Turns 16 kHz int16 audio into text. Loading the model takes a few seconds,
    so create one Transcriber and reuse it."""

    def __init__(
        self,
        model: str = "small",
        models_dir: Path | None = None,
        language: str | None = "en",
        compute_type: str = "int8",
        beam_size: int = 5,
    ) -> None:
        self.language = language or None
        self.beam_size = beam_size
        try:
            # local_files_only: never reach the network at startup. Models are
            # fetched once by scripts/download_models.py.
            self._model = WhisperModel(
                model,
                device="cpu",
                compute_type=compute_type,
                download_root=str(models_dir) if models_dir else None,
                local_files_only=True,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Whisper model '{model}' is not downloaded. Run: python scripts/download_models.py"
            ) from exc
        log.info("stt.loaded", model=model, language=self.language or "auto")

    def transcribe(self, audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> Transcript:
        if samplerate != SAMPLE_RATE:
            raise ValueError(f"audio is {samplerate} Hz, Whisper needs {SAMPLE_RATE}")

        # Pass samples, never a file path: faster-whisper decodes files with PyAV,
        # and PyAV 19 no longer accepts the arguments faster-whisper 1.2.1 sends it.
        samples = np.asarray(audio, dtype=np.float32) / 32768.0

        start = time.perf_counter()
        segments, info = self._model.transcribe(
            samples,
            language=self.language,
            beam_size=self.beam_size,
            vad_filter=True,  # skip silence; stops Whisper inventing words in it
        )
        # `segments` is lazy: the transcription actually runs while we join it.
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return Transcript(
            text=text,
            language=info.language,
            audio_seconds=samples.size / SAMPLE_RATE,
            elapsed_seconds=time.perf_counter() - start,
        )


def from_settings() -> Transcriber:
    s = get_settings()
    return Transcriber(
        model=s.stt_model,
        models_dir=s.models_dir,
        language=s.stt_language,
        compute_type=s.stt_compute_type,
        beam_size=s.stt_beam_size,
    )


def read_wav(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != SAMPLE_RATE or wav.getnchannels() != 1:
            raise ValueError(f"{path.name} must be {SAMPLE_RATE} Hz mono")
        return np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        newest = sorted((settings.data_dir / "recordings").glob("command_*.wav"))[-1:]
        if not newest:
            print("No command_NNN.wav yet. Run: python -m app.audio.listener")
            return
        paths = newest

    transcriber = from_settings()
    for path in paths:
        t = transcriber.transcribe(read_wav(path))
        print(f'{path.name}: "{t.text}"  ({t.audio_seconds:.1f}s audio, {t.elapsed_seconds:.1f}s)')


if __name__ == "__main__":
    main()
