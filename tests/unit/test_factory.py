import pytest

from app.core.config import Settings
from app.stt import factory
from app.stt.fallback import FallbackTranscriber


class FakeLocal:
    name = "local"

    def __init__(self, **kwargs):
        self.kwargs = kwargs


class FakeGroq:
    name = "groq"

    def __init__(self, api_key, **kwargs):
        self.api_key = api_key
        self.kwargs = kwargs


@pytest.fixture(autouse=True)
def fakes(monkeypatch):
    monkeypatch.setattr(factory, "LocalWhisper", FakeLocal)
    monkeypatch.setattr(factory, "GroqWhisper", FakeGroq)


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_groq_with_local_fallback_by_default():
    stt = factory.build_transcriber(settings(groq_api_key="gsk_x"))
    assert isinstance(stt, FallbackTranscriber)
    assert [e.name for e in stt.engines] == ["groq", "local"]
    assert stt.engines[0].api_key == "gsk_x"


def test_groq_only_when_fallback_disabled():
    stt = factory.build_transcriber(settings(groq_api_key="gsk_x", stt_fallback=False))
    assert stt.name == "groq"


def test_no_key_means_local_only():
    stt = factory.build_transcriber(settings(stt_fallback=False))
    assert stt.name == "local"


def test_local_provider_ignores_key():
    stt = factory.build_transcriber(settings(groq_api_key="gsk_x", stt_provider="local"))
    assert stt.name == "local"


def test_missing_local_model_keeps_groq(monkeypatch):
    def missing(**kwargs):
        raise RuntimeError("not downloaded")

    monkeypatch.setattr(factory, "LocalWhisper", missing)
    stt = factory.build_transcriber(settings(groq_api_key="gsk_x"))
    assert stt.name == "groq"


def test_missing_local_model_with_nothing_else_is_an_error(monkeypatch):
    def missing(**kwargs):
        raise RuntimeError("not downloaded")

    monkeypatch.setattr(factory, "LocalWhisper", missing)
    with pytest.raises(RuntimeError):
        factory.build_transcriber(settings())


def test_settings_reach_the_engines():
    s = settings(
        groq_api_key="gsk_x",
        stt_groq_model="whisper-large-v3-turbo",
        stt_language="en",
        stt_prompt="Arya",
        stt_timeout_seconds=5,
        stt_max_retries=2,
    )
    groq, local = factory.build_transcriber(s).engines
    assert groq.kwargs == {
        "model": "whisper-large-v3-turbo",
        "language": "en",
        "prompt": "Arya",
        "timeout_seconds": 5,
        "max_retries": 2,
    }
    assert local.kwargs["prompt"] == "Arya"
