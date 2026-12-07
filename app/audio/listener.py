import wave
from pathlib import Path

import numpy as np

from app.audio.devices import resolve_input_device
from app.audio.microphone import Microphone, rms_dbfs
from app.audio.ring_buffer import RingBuffer
from app.audio.wake_word import WakeWordDetector
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger

log = get_logger(__name__)


def save_wav(path: Path, audio: np.ndarray, samplerate: int, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(samplerate)
        wav.writeframes(audio.tobytes())


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    device = resolve_input_device(
        settings.input_device_name,
        settings.input_device_index,
        settings.sample_rate,
        settings.channels,
    )
    label = f"{device.index} ({device.name})" if device else "Windows default"

    capacity = int(settings.ring_buffer_seconds * settings.sample_rate)
    buffer = RingBuffer(capacity)

    detector = WakeWordDetector(threshold=settings.wake_word_threshold)
    detector.reset()

    pre_roll = int(settings.pre_roll_seconds * settings.sample_rate)
    cooldown_frames = int(2.0 * settings.sample_rate / settings.frame_size)
    since_detection = cooldown_frames
    detections = 0
    peak = 0.0

    print(f"\nDevice:    {label}")
    print(f"Threshold: {settings.wake_word_threshold}")
    print(f"Pre-roll:  {settings.pre_roll_seconds}s")
    print("\nListening. Ctrl+C to stop.\n")

    with Microphone(
        device=device.index if device else None,
        samplerate=settings.sample_rate,
        channels=settings.channels,
        frame_size=settings.frame_size,
    ) as mic:
        try:
            for frame in mic.frames(timeout=5.0):
                buffer.write(frame)
                score = detector.score(frame)
                since_detection += 1
                peak = max(peak, score)

                db = rms_dbfs(frame)
                bars = int(score * 30)
                print(
                    f"\r{db:6.1f}dB  {score:5.3f} |{'#' * bars:<30}| "
                    f"peak={peak:.3f} hits={detections}",
                    end="",
                    flush=True,
                )

                if score >= settings.wake_word_threshold and since_detection >= cooldown_frames:
                    detections += 1
                    since_detection = 0

                    captured = buffer.read_last(pre_roll)
                    out = settings.data_dir / "recordings" / f"detect_{detections:03d}.wav"
                    save_wav(out, captured, settings.sample_rate, settings.channels)

                    print(f"\n  >>> DETECTED  score={score:.3f}  saved {out.name}\n")
                    log.info("wakeword.detected", score=round(score, 3), file=out.name)

        except KeyboardInterrupt:
            print("\n")

    print(f"Total detections: {detections}")
    print(f"Session peak:     {peak:.3f}\n")


if __name__ == "__main__":
    main()