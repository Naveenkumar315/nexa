"""Speech-to-text with faster-whisper, running locally on the CPU.

The offline fallback: slower and less accurate than Groq, but it needs no network.
"""

import time
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

from app.core.logging import get_logger
from app.stt.base import SAMPLE_RATE, Transcript, TranscriptionError, check_audio

log = get_logger(__name__)


class LocalWhisper:
    """Loading the model takes a few seconds, so create one and reuse it."""

    name = "local"

    def __init__(
        self,
        model: str = "small",
        models_dir: Path | None = None,
        language: str | None = "en",
        compute_type: str = "int8",
        beam_size: int = 5,
        prompt: str | None = None,
    ) -> None:
        self.language = language or None
        self.beam_size = beam_size
        self.prompt = prompt or None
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
        if self.language and self.language not in self._model.supported_languages:
            raise ValueError(
                f"STT_LANGUAGE={self.language!r} is not a Whisper language code. "
                "Use one such as en, ta or hi, or leave it empty to auto-detect."
            )
        log.info("stt.local.loaded", model=model, language=self.language or "auto")

    def transcribe(self, audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> Transcript:
        audio = check_audio(audio, samplerate)

        # Pass samples, never a file path: faster-whisper decodes files with PyAV,
        # and PyAV 19 no longer accepts the arguments faster-whisper 1.2.1 sends it.
        samples = audio.astype(np.float32) / 32768.0

        start = time.perf_counter()
        try:
            segments, info = self._model.transcribe(
                samples,
                language=self.language,
                beam_size=self.beam_size,
                vad_filter=True,  # skip silence; stops Whisper inventing words in it
                initial_prompt=self.prompt,  # spellings of names and tech terms
                # Each command is short and independent; conditioning on earlier
                # segments only adds a way for the prompt to leak into the output.
                condition_on_previous_text=False,
            )
            # `segments` is lazy: the transcription actually runs while we join it.
            text = " ".join(seg.text.strip() for seg in segments).strip()
        except Exception as exc:
            raise TranscriptionError(f"local Whisper failed: {exc!r}", engine=self.name) from exc
        return Transcript(
            text=text,
            engine=self.name,
            language=info.language,
            audio_seconds=samples.size / SAMPLE_RATE,
            elapsed_seconds=time.perf_counter() - start,
        )
