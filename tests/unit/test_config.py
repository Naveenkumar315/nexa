import pytest

from app.core.config import Settings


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
