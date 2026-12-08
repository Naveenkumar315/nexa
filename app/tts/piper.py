"""Offline text-to-speech with Piper: runs on the CPU, about 0.2 s per sentence.

The fallback when Edge's online voices are unreachable. Download the voice with
`python scripts/download_models.py`.
"""

import time
from pathlib import Path

import numpy as np
from piper_tts import PiperVoice as _PiperModel

from app.core.logging import get_logger
from app.tts.base import Speech, SpeechError

log = get_logger(__name__)

VOICES_REPO = "rhasspy/piper-voices"


def voice_repo_path(voice: str) -> str:
    """Where a voice lives in the piper-voices repo.

    "en_US-lessac-medium" -> "en/en_US/lessac/medium/en_US-lessac-medium.onnx"
    """
    try:
        locale, speaker, quality = voice.split("-")
    except ValueError as exc:
        raise ValueError(f"TTS_PIPER_VOICE {voice!r} should look like en_US-lessac-medium") from exc
    return f"{locale.split('_')[0]}/{locale}/{speaker}/{quality}/{voice}.onnx"


def voice_path(models_dir: Path, voice: str) -> Path:
    return models_dir / "piper" / voice_repo_path(voice)


class PiperVoice:
    name = "piper"

    def __init__(self, voice: str, models_dir: Path) -> None:
        path = voice_path(models_dir, voice)
        if not path.exists() or not path.with_suffix(".onnx.json").exists():
            raise RuntimeError(
                f"Piper voice {voice!r} is not downloaded. Run: python scripts/download_models.py"
            )
        start = time.perf_counter()
        self._model = _PiperModel.load(path)
        self.voice = voice
        self.samplerate = int(self._model.config.sample_rate)
        log.info("tts.piper.loaded", voice=voice, seconds=round(time.perf_counter() - start, 1))

    def synthesize(self, text: str) -> Speech:
        start = time.perf_counter()
        try:
            pieces = [chunk.audio_float_array for chunk in self._model.synthesize(text)]
        except Exception as exc:  # onnxruntime and espeak raise many types
            raise SpeechError(f"Piper failed: {exc!r}", engine=self.name) from exc
        if not pieces:
            raise SpeechError("Piper produced no audio", engine=self.name)
        audio = np.concatenate(pieces).astype(np.float32).reshape(-1)
        return Speech(audio, self.samplerate, self.name, time.perf_counter() - start)
