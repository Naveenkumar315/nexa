import math

import httpx
import pytest

from app.core.config import Settings
from app.llm import factory
from app.llm.base import ChatResult, LLMError
from app.llm.factory import FallbackChat, build_chat
from app.llm.openai_chat import GEMINI_URL, GROQ_URL, OpenAIChat


def settings(**overrides) -> Settings:
    return Settings(_env_file=None, **overrides)


def names(chat) -> list[str]:
    return [m.name for m in chat.models] if isinstance(chat, FallbackChat) else [chat.name]


# --- build_chat ----------------------------------------------------------------------


def test_groq_first_then_gemini_by_default():
    chat = build_chat(settings(groq_api_key="gsk_x", gemini_api_key="AIza_y"))
    assert isinstance(chat, FallbackChat)
    assert names(chat) == ["groq", "gemini"]
    assert chat.name == "groq+gemini"


def test_gemini_provider_puts_gemini_first():
    chat = build_chat(
        settings(groq_api_key="gsk_x", gemini_api_key="AIza_y", llm_provider="gemini")
    )
    assert names(chat) == ["gemini", "groq"]
    assert chat.name == "gemini+groq"


def test_fallback_disabled_keeps_only_the_provider():
    chat = build_chat(settings(groq_api_key="gsk_x", gemini_api_key="AIza_y", llm_fallback=False))
    assert isinstance(chat, OpenAIChat)
    assert chat.name == "groq"


def test_fallback_disabled_with_gemini_provider():
    chat = build_chat(
        settings(
            groq_api_key="gsk_x",
            gemini_api_key="AIza_y",
            llm_provider="gemini",
            llm_fallback=False,
        )
    )
    assert isinstance(chat, OpenAIChat)
    assert chat.name == "gemini"


def test_missing_groq_key_leaves_gemini_alone():
    chat = build_chat(settings(gemini_api_key="AIza_y"))
    assert isinstance(chat, OpenAIChat)
    assert chat.name == "gemini"


def test_missing_gemini_key_leaves_groq_alone():
    chat = build_chat(settings(groq_api_key="gsk_x", llm_provider="gemini"))
    assert isinstance(chat, OpenAIChat)
    assert chat.name == "groq"


def test_blank_key_counts_as_missing():
    chat = build_chat(settings(groq_api_key="gsk_x", gemini_api_key="   "))
    assert names(chat) == ["groq"]


def test_no_keys_at_all_is_an_error_naming_both_keys():
    with pytest.raises(RuntimeError, match="GROQ_API_KEY or GEMINI_API_KEY"):
        build_chat(settings())


def test_no_key_for_the_only_provider_names_just_that_key():
    with pytest.raises(RuntimeError) as caught:
        build_chat(settings(gemini_api_key="AIza_y", llm_fallback=False))
    assert "GROQ_API_KEY" in str(caught.value)
    assert "GEMINI_API_KEY" not in str(caught.value)


def test_settings_reach_the_groq_model():
    s = settings(
        groq_api_key="gsk_x",
        llm_groq_model="llama-3.3-70b-versatile",
        llm_groq_reasoning_effort="medium",
        llm_temperature=0.1,
        llm_max_tokens=200,
        llm_timeout_seconds=7,
        llm_max_retries=3,
        llm_fallback=False,
    )
    chat = build_chat(s)
    assert isinstance(chat, OpenAIChat)
    assert chat.url == GROQ_URL
    assert chat.model == "llama-3.3-70b-versatile"
    assert chat.reasoning_effort == "medium"
    assert chat.temperature == 0.1
    assert chat.max_tokens == 200
    assert chat._api.timeout_seconds == 7
    assert chat._api.max_retries == 3
    assert chat._api.key_setting == "GROQ_API_KEY"
    assert chat._api.model_setting == "LLM_GROQ_MODEL"


def test_settings_reach_the_gemini_model_with_its_own_reasoning_effort():
    s = settings(
        gemini_api_key="AIza_y",
        llm_provider="gemini",
        llm_gemini_model="gemini-2.5-flash",
        llm_groq_reasoning_effort="high",
        llm_fallback=False,
    )
    chat = build_chat(s)
    assert isinstance(chat, OpenAIChat)
    assert chat.url == GEMINI_URL
    assert chat.model == "gemini-2.5-flash"
    # Gemini has its own effort setting (default low), never Groq's.
    assert chat.reasoning_effort == "low"
    assert chat.thought_signatures is True
    assert chat._api.key_setting == "GEMINI_API_KEY"
    assert chat._api.model_setting == "LLM_GEMINI_MODEL"


def test_groq_reasoning_effort_defaults_to_low_and_blank_turns_it_off():
    assert build_chat(settings(groq_api_key="gsk_x")).reasoning_effort == "low"
    blank = build_chat(settings(groq_api_key="gsk_x", llm_groq_reasoning_effort=" "))
    assert blank.reasoning_effort is None


def test_key_is_sent_as_bearer_token(monkeypatch):
    seen: list[httpx.Request] = []

    def answer(request):
        seen.append(request)
        message = {"role": "assistant", "content": "hi"}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    real_init = OpenAIChat.__init__

    def with_mock_transport(self, **kwargs):
        real_init(self, transport=httpx.MockTransport(answer), **kwargs)

    monkeypatch.setattr(OpenAIChat, "__init__", with_mock_transport)
    chat = build_chat(settings(groq_api_key="gsk_secret", llm_fallback=False))
    assert chat.complete([{"role": "user", "content": "hello"}]).text == "hi"
    assert seen[0].headers["authorization"] == "Bearer gsk_secret"


def test_uses_cached_settings_when_none_given(monkeypatch):
    monkeypatch.setattr(factory, "get_settings", lambda: settings(gemini_api_key="AIza_y"))
    assert build_chat().name == "gemini"


# --- FallbackChat --------------------------------------------------------------------


class FakeModel:
    def __init__(self, name, *outcomes):
        self.name = name
        self.outcomes = list(outcomes)  # a text (success) or a cooldown (failure)
        self.calls: list[tuple] = []

    def complete(self, messages, tools=None):
        self.calls.append((messages, tools))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, str):
            return ChatResult(outcome, self.name, f"{self.name}-model", 0.1)
        raise LLMError(f"{self.name} broke", engine=self.name, cooldown_seconds=outcome)


MESSAGES = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "get_weather"}}]


def test_fallback_chat_uses_first_model_when_it_works():
    groq, gemini = FakeModel("groq", "hello"), FakeModel("gemini")
    chat = FallbackChat([groq, gemini])
    result = chat.complete(MESSAGES, TOOLS)
    assert result.engine == "groq"
    assert groq.calls == [(MESSAGES, TOOLS)]
    assert gemini.calls == []
    assert chat.name == "groq+gemini"
    assert chat.models == [groq, gemini]


def test_fallback_chat_falls_back_to_gemini_on_llm_error():
    groq, gemini = FakeModel("groq", None), FakeModel("gemini", "from gemini")
    result = FallbackChat([groq, gemini]).complete(MESSAGES, TOOLS)
    assert result.text == "from gemini"
    assert result.engine == "gemini"
    assert gemini.calls == [(MESSAGES, TOOLS)]


def test_fallback_chat_skips_groq_for_the_session_after_a_rejected_key():
    groq = FakeModel("groq", math.inf)
    gemini = FakeModel("gemini", "one", "two")
    chat = FallbackChat([groq, gemini])
    chat.complete(MESSAGES)
    chat.complete(MESSAGES)
    assert len(groq.calls) == 1
    assert len(gemini.calls) == 2


def test_fallback_chat_all_failing_raises_llm_error_with_every_reason():
    chat = FallbackChat([FakeModel("groq", None), FakeModel("gemini", None)])
    with pytest.raises(LLMError, match="groq: groq broke; gemini: gemini broke") as caught:
        chat.complete(MESSAGES)
    assert caught.value.engine == "groq+gemini"


def test_fallback_chat_does_not_swallow_other_errors():
    class Broken:
        name = "groq"

        def complete(self, messages, tools=None):
            raise ZeroDivisionError

    gemini = FakeModel("gemini", "unused")
    with pytest.raises(ZeroDivisionError):
        FallbackChat([Broken(), gemini]).complete(MESSAGES)
    assert gemini.calls == []


def test_fallback_chat_needs_a_model():
    with pytest.raises(ValueError):
        FallbackChat([])


def test_real_groq_failure_falls_back_to_real_gemini():
    def groq_down(request):
        return httpx.Response(503, json={"error": {"message": "over capacity"}})

    def gemini_up(request):
        message = {"role": "assistant", "content": "Gemini here."}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    common = {"temperature": 0.4, "max_tokens": 100, "max_retries": 0, "sleep": lambda s: None}
    groq = OpenAIChat(
        name="groq",
        url=GROQ_URL,
        api_key="gsk_x",
        key_setting="GROQ_API_KEY",
        model="g",
        model_setting="LLM_GROQ_MODEL",
        transport=httpx.MockTransport(groq_down),
        **common,
    )
    gemini = OpenAIChat(
        name="gemini",
        url=GEMINI_URL,
        api_key="AIza_y",
        key_setting="GEMINI_API_KEY",
        model="m",
        model_setting="LLM_GEMINI_MODEL",
        transport=httpx.MockTransport(gemini_up),
        **common,
    )
    chat = FallbackChat([groq, gemini])
    result = chat.complete(MESSAGES)
    assert chat.name == "groq+gemini"
    assert result.text == "Gemini here."
    assert result.engine == "gemini"
