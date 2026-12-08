import numpy as np
import sounddevice as sd

from app.audio import chime


def test_chime_is_short_quiet_and_starts_and_ends_silent():
    samples = chime.make_chime(48_000)
    assert samples.dtype == np.float32
    assert samples.size == int(48_000 * chime.SECONDS)
    assert np.abs(samples).max() <= chime.VOLUME + 1e-6
    assert abs(samples[0]) < 0.01
    assert abs(samples[-1]) < 0.01


def test_play_chime_never_raises_when_audio_output_fails(monkeypatch):
    monkeypatch.setattr(chime.sd, "query_devices", lambda kind: {"default_samplerate": 44100.0})

    def broken(*args, **kwargs):
        raise sd.PortAudioError("device unavailable")

    monkeypatch.setattr(chime.sd, "play", broken)
    chime.play_chime()  # logs a warning instead of raising
