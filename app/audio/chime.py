"""A short rising two-note chime: "I heard the wake word, go ahead."

Without it, people cannot tell whether they were heard and say the wake word again.

Try it: python -m app.audio.chime
"""

import numpy as np
import sounddevice as sd

from app.core.logging import get_logger

log = get_logger(__name__)

NOTES_HZ = (880.0, 1320.0)  # A5 then E6
SECONDS = 0.16  # short, so it is over before the endpointer starts listening
VOLUME = 0.25


def make_chime(samplerate: int) -> np.ndarray:
    """The chime as float32 samples in [-VOLUME, VOLUME], faded in and out."""
    n = int(samplerate * SECONDS)
    freq = np.where(np.arange(n) < n // 2, NOTES_HZ[0], NOTES_HZ[1])
    # Integrate frequency into phase, so the note change does not click.
    tone = np.sin(2 * np.pi * np.cumsum(freq) / samplerate)
    fade = max(1, int(samplerate * 0.01))
    envelope = np.ones(n)
    envelope[:fade] = np.linspace(0.0, 1.0, fade)
    envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    return (VOLUME * tone * envelope).astype(np.float32)


def play_chime() -> None:
    """Start the chime on the default speakers and return at once.

    A missing or busy output device is logged, never raised: the assistant must
    keep listening even if it cannot beep.
    """
    try:
        samplerate = int(sd.query_devices(kind="output")["default_samplerate"])
        sd.play(make_chime(samplerate), samplerate)  # non-blocking
    except (sd.PortAudioError, ValueError) as exc:
        log.warning("chime.failed", error=str(exc))


if __name__ == "__main__":
    play_chime()
    sd.wait()
