import pytest

from app.core.config import PROJECT_ROOT, Settings


def make(**overrides) -> Settings:
    # _env_file=None: never read the developer's real .env during tests.
    return Settings(_env_file=None, **overrides)


def test_api_keys_default_to_unset():
    s = make()
    assert s.groq_api_key is None
    assert s.gemini_api_key is None


def test_blank_api_key_counts_as_unset():
    s = make(groq_api_key="   ", gemini_api_key="")
    assert s.groq_api_key is None
    assert s.gemini_api_key is None


def test_api_key_is_hidden_from_repr_and_logs():
    s = make(groq_api_key="gsk_super_secret")
    assert s.groq_api_key.get_secret_value() == "gsk_super_secret"
    assert "gsk_super_secret" not in repr(s)
    assert "gsk_super_secret" not in str(s.model_dump())


def test_api_key_is_trimmed():
    assert make(groq_api_key="  gsk_abc\n").groq_api_key.get_secret_value() == "gsk_abc"


@pytest.mark.parametrize(
    ("value", "expected"),
    [("EN", "en"), (" ta ", "ta"), ("", None), ("auto", None), ("Auto", None)],
)
def test_language_is_normalised(value, expected):
    assert make(stt_language=value).stt_language == expected


def test_blank_prompt_means_none():
    assert make(stt_prompt="  ").stt_prompt is None


@pytest.mark.parametrize("field", ["home_city", "llm_groq_reasoning_effort", "output_device_name"])
def test_blank_optional_text_means_none(field):
    assert getattr(make(**{field: "   "}), field) is None


def test_phase3_defaults():
    s = make()
    assert s.llm_provider == "groq"
    assert s.llm_groq_model == "openai/gpt-oss-120b"
    assert s.tts_provider == "edge"
    assert s.home_city is None
    assert s.follow_up_seconds == 5.0
    assert s.barge_in is True


@pytest.mark.parametrize("rate", ["+0%", "+10%", "-5%", "+100%"])
def test_edge_rate_accepts_signed_percent(rate):
    assert make(tts_edge_rate=rate).tts_edge_rate == rate


@pytest.mark.parametrize("rate", ["10%", "+10", "fast", "+1000%"])
def test_edge_rate_rejects_anything_else(rate):
    with pytest.raises(ValueError):
        make(tts_edge_rate=rate)


def test_env_example_loads():
    # Every variable in .env.example must parse; the keys in it are blank.
    s = Settings(_env_file=PROJECT_ROOT / ".env.example")
    assert s.groq_api_key is None
    assert s.gemini_api_key is None
    assert s.home_city is None
