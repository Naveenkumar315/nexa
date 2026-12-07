"""Speech detection per frame, using the Silero VAD model bundled with openWakeWord."""

import numpy as np
from openwakeword.vad import VAD

# Silero scores 640-sample (40 ms) chunks; a 1280-sample frame is scored as two.
CHUNK_SAMPLES = 640


class SpeechDetector:
    """Gives the probability that a frame of 16 kHz int16 audio contains speech.

    Stateful: frames must be fed in order. Call reset() before each new recording.
    """

    def __init__(self) -> None:
        self._vad = VAD()

    def probability(self, frame: np.ndarray) -> float:
        """Score one frame. Returns 0.0-1.0. Length must be a multiple of 640 samples."""
        if frame.size % CHUNK_SAMPLES:
            raise ValueError(f"frame of {frame.size} samples is not a multiple of {CHUNK_SAMPLES}")
        return float(self._vad.predict(np.asarray(frame, dtype=np.int16), frame_size=CHUNK_SAMPLES))

    def reset(self) -> None:
        self._vad.reset_states()
