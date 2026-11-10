import wave
from pathlib import Path

import numpy as np
from openwakeword.model import Model

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger

log = get_logger(__name__)

MODEL_NAME = "hey_jarvis"


class WakeWordDetector:
    """Scores 1280-sample int16 frames for the wake phrase.

    Stateful: the model needs ~1.4s of context, so frames must be
    fed in order. Call reset() between separate recordings.
    """

    def __init__(self, model_name: str = MODEL_NAME, threshold: float = 0.5) -> None:
        self.model_name = model_name
        self.threshold = threshold
        self._model = Model(
            wakeword_models=[model_name],
            inference_framework="onnx",
        )
        log.info("wakeword.loaded", model=model_name, threshold=threshold)

    def score(self, frame: np.ndarray) -> float:
        """Score one frame. Returns 0.0-1.0."""
        prediction = self._model.predict(np.asarray(frame, dtype=np.int16))
        return float(prediction.get(self.model_name, 0.0))

    def reset(self) -> None:
        self._model.reset()


def read_wav(path: Path, expected_rate: int) -> np.ndarray:
    with wave.open(str(path), "rb") as wav:
        if wav.getframerate() != expected_rate:
            raise ValueError(f"{path} is {wav.getframerate()} Hz, expected {expected_rate}")
        if wav.getnchannels() != 1:
            raise ValueError(f"{path} is not mono")
        raw = wav.readframes(wav.getnframes())
    return np.frombuffer(raw, dtype=np.int16)


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    path = Path("data/recordings/test.wav")
    if not path.exists():
        print(f"No recording at {path}. Run: python -m app.audio.microphone")
        return

    audio = read_wav(path, settings.sample_rate)
    detector = WakeWordDetector(threshold=settings.wake_word_threshold)
    detector.reset()

    frame_size = settings.frame_size
    n_frames = audio.size // frame_size
    peak = 0.0
    hits = 0
    above = False

    print(f"\nScoring {path.name}: {n_frames} frames, "
          f"threshold {settings.wake_word_threshold}\n")

    for i in range(n_frames):
        frame = audio[i * frame_size : (i + 1) * frame_size]
        score = detector.score(frame)
        peak = max(peak, score)

        t = i * frame_size / settings.sample_rate
        bars = int(score * 40)
        flag = "  <-- DETECTED" if score >= settings.wake_word_threshold else ""
        print(f"{t:5.2f}s  {score:5.3f} |{'#' * bars:<40}|{flag}")

        if score >= settings.wake_word_threshold and not above:
            hits += 1
            above = True
        elif score < settings.wake_word_threshold:
            above = False

    print(f"\nPeak score: {peak:.3f}")
    print(f"Detections: {hits}\n")


if __name__ == "__main__":
    main()