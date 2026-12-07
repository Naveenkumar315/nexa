from types import SimpleNamespace

import numpy as np
import pytest

import app.stt.transcriber as stt


class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel; records what it was given."""

    def __init__(self, *args, **kwargs):
        self.init_kwargs = kwargs
        self.calls = []

    def transcribe(self, samples, **kwargs):
        self.calls.append((samples, kwargs))
        segments = (SimpleNamespace(text=t) for t in [" Open file ", "explorer. "])
        return segments, SimpleNamespace(language="en")


@pytest.fixture
def fake(monkeypatch):
    monkeypatch.setattr(stt, "WhisperModel", FakeWhisper)


def test_joins_segments_into_clean_text(fake):
    t = stt.Transcriber().transcribe(np.zeros(16_000, dtype=np.int16))
    assert t.text == "Open file explorer."
    assert t.language == "en"
    assert t.audio_seconds == pytest.approx(1.0)


def test_scales_int16_to_float_and_passes_settings(fake):
    tr = stt.Transcriber(language="ta", beam_size=2)
    tr.transcribe(np.array([16384, -32768], dtype=np.int16))
    samples, kwargs = tr._model.calls[0]
    assert samples.dtype == np.float32
    assert samples.tolist() == [0.5, -1.0]
    assert kwargs["language"] == "ta"
    assert kwargs["beam_size"] == 2
    assert tr._model.init_kwargs["local_files_only"] is True


def test_empty_language_means_auto_detect(fake):
    tr = stt.Transcriber(language="")
    tr.transcribe(np.zeros(1280, dtype=np.int16))
    assert tr._model.calls[0][1]["language"] is None


def test_rejects_wrong_sample_rate(fake):
    with pytest.raises(ValueError):
        stt.Transcriber().transcribe(np.zeros(100, dtype=np.int16), samplerate=44_100)


def test_missing_model_says_how_to_fix(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("not in cache")

    monkeypatch.setattr(stt, "WhisperModel", missing)
    with pytest.raises(RuntimeError, match="download_models.py"):
        stt.Transcriber()
