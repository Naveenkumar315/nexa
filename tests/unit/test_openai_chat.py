import json
import math

import httpx
import pytest

from app.core.service import RATE_LIMIT_COOLDOWN_SECONDS
from app.llm.base import ChatResult, LLMError, ToolCall
from app.llm.openai_chat import GEMINI_URL, GROQ_URL, OpenAIChat

KEY = "gsk_test_key"
MESSAGES = [
    {"role": "system", "content": "Be brief."},
    {"role": "user", "content": "What is LangGraph?"},
]
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Forecast for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    },
}


class FakeApi:
    """Replays a list of responses (or exceptions) and records each request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    def body(self, index: int = 0) -> dict:
        return json.loads(self.requests[index].content)


def reply(content="LangGraph builds agents.", tool_calls=None, finish_reason="stop"):
    message: dict = {"role": "assistant", "content": content}
    if tool_calls is not None:
        message["tool_calls"] = tool_calls
    return httpx.Response(
        200, json={"choices": [{"index": 0, "message": message, "finish_reason": finish_reason}]}
    )


def failure(status, message="nope", code=None, headers=None):
    error: dict = {"message": message}
    if code is not None:
        error["code"] = code
    return httpx.Response(status, json={"error": error}, headers=headers)


def make(fake: FakeApi, **options) -> tuple[OpenAIChat, list[float]]:
    sleeps: list[float] = []
    defaults = {
        "name": "groq",
        "url": GROQ_URL,
        "api_key": KEY,
        "key_setting": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
        "model_setting": "LLM_GROQ_MODEL",
    }
    defaults.update(options)
    chat = OpenAIChat(transport=httpx.MockTransport(fake), sleep=sleeps.append, **defaults)
    return chat, sleeps


# --- the request ---------------------------------------------------------------------


def test_request_body_and_headers():
    fake = FakeApi(reply())
    chat, _ = make(fake, temperature=0.2, max_tokens=300)
    chat.complete(MESSAGES)

    request = fake.requests[0]
    assert request.method == "POST"
    assert str(request.url) == GROQ_URL
    assert request.headers["authorization"] == f"Bearer {KEY}"
    assert fake.body() == {
        "model": "openai/gpt-oss-120b",
        "messages": MESSAGES,
        "temperature": 0.2,
        "max_tokens": 300,
    }


def test_defaults_for_temperature_and_max_tokens():
    fake = FakeApi(reply())
    chat, _ = make(fake)
    chat.complete(MESSAGES)
    assert fake.body()["temperature"] == 0.4
    assert fake.body()["max_tokens"] == 1024


def test_tools_are_sent_only_when_given():
    fake = FakeApi(reply(), reply(), reply())
    chat, _ = make(fake)
    chat.complete(MESSAGES, tools=[WEATHER_TOOL])
    chat.complete(MESSAGES, tools=[])
    chat.complete(MESSAGES)
    assert fake.body(0)["tools"] == [WEATHER_TOOL]
    assert "tools" not in fake.body(1)
    assert "tools" not in fake.body(2)


def test_reasoning_effort_is_sent_only_when_set():
    fake = FakeApi(reply(), reply(), reply())
    make(fake, reasoning_effort="low")[0].complete(MESSAGES)
    make(fake, reasoning_effort="")[0].complete(MESSAGES)
    make(fake)[0].complete(MESSAGES)
    assert fake.body(0)["reasoning_effort"] == "low"
    assert "reasoning_effort" not in fake.body(1)
    assert "reasoning_effort" not in fake.body(2)


def test_gemini_posts_to_its_own_url_with_its_own_key():
    fake = FakeApi(reply("Hello"))
    chat, _ = make(
        fake,
        name="gemini",
        url=GEMINI_URL,
        api_key="AIza_test",
        key_setting="GEMINI_API_KEY",
        model="gemini-flash-latest",
        model_setting="LLM_GEMINI_MODEL",
    )
    result = chat.complete(MESSAGES)
    assert str(fake.requests[0].url) == GEMINI_URL
    assert fake.requests[0].headers["authorization"] == "Bearer AIza_test"
    assert result.engine == "gemini"
    assert result.model == "gemini-flash-latest"


# --- parsing the reply ---------------------------------------------------------------


def test_plain_text_reply_is_stripped():
    chat, _ = make(FakeApi(reply("  LangGraph builds agents.\n")))
    result = chat.complete(MESSAGES)
    assert result.text == "LangGraph builds agents."
    assert result.engine == "groq"
    assert result.model == "openai/gpt-oss-120b"
    assert result.tool_calls == ()
    assert result.elapsed_seconds >= 0


def test_tool_calls_are_parsed():
    calls = [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Chennai"}'},
        },
        {
            "id": "call_def",
            "type": "function",
            "function": {"name": "open_app", "arguments": '{"app": "explorer"}'},
        },
    ]
    chat, _ = make(FakeApi(reply(None, calls, finish_reason="tool_calls")))
    result = chat.complete(MESSAGES, tools=[WEATHER_TOOL])
    assert result.text == ""
    assert result.tool_calls == (
        ToolCall(id="call_abc", name="get_weather", arguments='{"city": "Chennai"}'),
        ToolCall(id="call_def", name="open_app", arguments='{"app": "explorer"}'),
    )


def test_missing_tool_call_id_and_arguments_get_defaults():
    calls = [
        {"type": "function", "function": {"name": "get_time"}},
        {"id": "", "type": "function", "function": {"name": "get_date", "arguments": ""}},
        {"id": None, "type": "function", "function": {"name": "beep", "arguments": None}},
    ]
    chat, _ = make(FakeApi(reply(None, calls)))
    result = chat.complete(MESSAGES)
    assert result.tool_calls == (
        ToolCall(id="call_0", name="get_time", arguments="{}"),
        ToolCall(id="call_1", name="get_date", arguments="{}"),
        ToolCall(id="call_2", name="beep", arguments="{}"),
    )


def test_text_and_tool_calls_together():
    calls = [{"id": "c1", "function": {"name": "get_weather", "arguments": "{}"}}]
    chat, _ = make(FakeApi(reply("Checking the weather.", calls)))
    result = chat.complete(MESSAGES)
    assert result.text == "Checking the weather."
    assert [c.name for c in result.tool_calls] == ["get_weather"]


def test_as_message_round_trips_the_assistant_turn():
    calls = [
        {
            "id": "call_abc",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Chennai"}'},
        }
    ]
    fake = FakeApi(reply(None, calls), reply("It is 31 degrees in Chennai."))
    chat, _ = make(fake)
    first = chat.complete(MESSAGES, tools=[WEATHER_TOOL])

    assistant = first.as_message()
    assert assistant == {"role": "assistant", "content": None, "tool_calls": calls}

    tool_result = {"role": "tool", "tool_call_id": "call_abc", "content": '{"temp_c": 31}'}
    second = chat.complete([*MESSAGES, assistant, tool_result], tools=[WEATHER_TOOL])
    assert second.text == "It is 31 degrees in Chennai."
    # what went back over the wire is exactly what the model sent, plus the result
    assert fake.body(1)["messages"][-2:] == [assistant, tool_result]


def test_as_message_for_plain_text_has_no_tool_calls():
    result = ChatResult(text="Hi there", engine="groq", model="m", elapsed_seconds=0.1)
    assert result.as_message() == {"role": "assistant", "content": "Hi there"}


def test_empty_reply_is_an_error_naming_the_finish_reason():
    chat, _ = make(FakeApi(reply("   ", finish_reason="length")))
    with pytest.raises(LLMError, match=r"empty reply \(finish_reason=length\)") as caught:
        chat.complete(MESSAGES)
    assert caught.value.engine == "groq"
    assert caught.value.cooldown_seconds is None


def test_null_content_and_empty_tool_calls_is_an_empty_reply():
    chat, _ = make(FakeApi(reply(None, [], finish_reason="content_filter")))
    with pytest.raises(LLMError, match="finish_reason=content_filter"):
        chat.complete(MESSAGES)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>proxy page</html>"),
        httpx.Response(200, json={"choices": []}),
        httpx.Response(200, json={"choices": [{"message": None}]}),
        httpx.Response(200, json={"result": "no choices key"}),
        httpx.Response(200, json={"choices": [{"message": {"tool_calls": [{"id": "x"}]}}]}),
        httpx.Response(200, json=["not", "an", "object"]),
    ],
    ids=["html", "no-choices", "null-message", "missing-choices", "call-no-function", "list"],
)
def test_malformed_reply_is_an_llm_error(response):
    chat, _ = make(FakeApi(response))
    with pytest.raises(LLMError, match="unexpected response") as caught:
        chat.complete(MESSAGES)
    assert caught.value.engine == "groq"


# --- errors and retries --------------------------------------------------------------


def test_groq_tool_use_failed_is_retried_once_then_succeeds():
    fake = FakeApi(
        failure(400, "Failed to call a function", code="tool_use_failed"),
        reply("Sunny in Chennai."),
    )
    chat, sleeps = make(fake, max_retries=0)
    result = chat.complete(MESSAGES, tools=[WEATHER_TOOL])
    assert result.text == "Sunny in Chennai."
    assert len(fake.requests) == 2
    assert fake.body(0) == fake.body(1)  # the same request, sent again
    assert sleeps == []


def test_groq_tool_use_failed_twice_raises():
    fake = FakeApi(
        failure(400, "Failed to call a function", code="tool_use_failed"),
        failure(400, "Failed again", code="tool_use_failed"),
        reply("never reached"),
    )
    chat, _ = make(fake)
    with pytest.raises(LLMError, match="Failed again") as caught:
        chat.complete(MESSAGES, tools=[WEATHER_TOOL])
    assert caught.value.code == "tool_use_failed"
    assert caught.value.cooldown_seconds is None
    assert len(fake.requests) == 2


def test_other_bad_requests_are_not_retried():
    fake = FakeApi(failure(400, "context too long", code="context_length_exceeded"), reply())
    chat, sleeps = make(fake, max_retries=3)
    with pytest.raises(LLMError, match="context too long") as caught:
        chat.complete(MESSAGES)
    assert caught.value.code == "context_length_exceeded"
    assert caught.value.cooldown_seconds is None
    assert len(fake.requests) == 1
    assert sleeps == []


def test_bad_request_without_code_is_not_retried():
    fake = FakeApi(failure(400, "bad"), reply())
    chat, _ = make(fake)
    with pytest.raises(LLMError, match="HTTP 400"):
        chat.complete(MESSAGES)
    assert len(fake.requests) == 1


def test_rejected_gemini_key_names_gemini_setting_and_is_forever():
    fake = FakeApi(failure(401, "API key not valid"))
    chat, sleeps = make(
        fake,
        name="gemini",
        url=GEMINI_URL,
        api_key="AIza_secret",
        key_setting="GEMINI_API_KEY",
        model="gemini-flash-latest",
        model_setting="LLM_GEMINI_MODEL",
    )
    with pytest.raises(LLMError, match="GEMINI_API_KEY") as caught:
        chat.complete(MESSAGES)
    assert caught.value.cooldown_seconds == math.inf
    assert caught.value.engine == "gemini"
    assert "AIza_secret" not in str(caught.value)
    assert len(fake.requests) == 1
    assert sleeps == []


def test_decommissioned_model_is_forever_and_names_the_model_setting():
    fake = FakeApi(
        failure(400, "The model has been decommissioned", code="model_decommissioned"), reply()
    )
    chat, _ = make(fake, model="llama-old")
    with pytest.raises(LLMError, match="LLM_GROQ_MODEL") as caught:
        chat.complete(MESSAGES)
    assert "llama-old" in str(caught.value)
    assert caught.value.cooldown_seconds == math.inf
    assert caught.value.code == "model_decommissioned"
    assert len(fake.requests) == 1


def test_gemini_list_shaped_error_body_is_understood():
    body = [{"error": {"code": 400, "message": "Model not found", "status": "NOT_FOUND"}}]
    fake = FakeApi(httpx.Response(404, json=body))
    chat, _ = make(
        fake,
        name="gemini",
        url=GEMINI_URL,
        api_key="AIza_test",
        key_setting="GEMINI_API_KEY",
        model="gemini-9",
        model_setting="LLM_GEMINI_MODEL",
    )
    with pytest.raises(LLMError, match="Model not found") as caught:
        chat.complete(MESSAGES)
    assert "LLM_GEMINI_MODEL" in str(caught.value)
    assert caught.value.code == "400"
    assert caught.value.cooldown_seconds == math.inf


def test_server_error_is_retried_then_succeeds():
    fake = FakeApi(failure(503, "overloaded"), reply("ok"))
    chat, sleeps = make(fake, max_retries=1)
    assert chat.complete(MESSAGES).text == "ok"
    assert sleeps == [0.5]


def test_infinite_retry_after_is_ignored():
    fake = FakeApi(failure(429, "slow down", headers={"retry-after": "inf"}), reply())
    chat, sleeps = make(fake, max_retries=3, max_wait_seconds=1e9)
    with pytest.raises(LLMError, match="rate limited") as caught:
        chat.complete(MESSAGES)
    assert caught.value.cooldown_seconds == RATE_LIMIT_COOLDOWN_SECONDS
    assert len(fake.requests) == 1
    assert sleeps == []


def test_api_key_never_appears_in_errors():
    fake = FakeApi(failure(400, f"Invalid header: Bearer {KEY}"))
    chat, _ = make(fake)
    with pytest.raises(LLMError) as caught:
        chat.complete(MESSAGES)
    assert KEY not in str(caught.value)
    assert "[GROQ_API_KEY]" in str(caught.value)


def test_api_key_never_appears_in_malformed_reply_errors():
    chat, _ = make(FakeApi(httpx.Response(200, text=f"<html>token {KEY}</html>")))
    with pytest.raises(LLMError) as caught:
        chat.complete(MESSAGES)
    assert KEY not in str(caught.value)


def test_timeout_is_an_llm_error_with_outage_cooldown():
    fake = FakeApi(httpx.ReadTimeout("slow"), reply())
    chat, _ = make(fake, max_retries=2)
    with pytest.raises(LLMError, match="no reply") as caught:
        chat.complete(MESSAGES)
    assert caught.value.cooldown_seconds == 30.0
    assert len(fake.requests) == 1


@pytest.mark.parametrize("key", ["", "gsk_a bc", "gsk_abc\n"])
def test_rejects_empty_or_spaced_key(key):
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        make(FakeApi(), api_key=key)


def test_close_closes_the_http_client():
    fake = FakeApi()
    chat, _ = make(fake)
    chat.close()
    with pytest.raises(RuntimeError):
        chat._api._client.post(GROQ_URL)


# --- Gemini thought signatures and cut-off replies (review regressions) ---------


def gemini(fake, **options):
    return make(
        fake,
        name="gemini",
        url=GEMINI_URL,
        key_setting="GEMINI_API_KEY",
        model="gemini-flash-latest",
        model_setting="LLM_GEMINI_MODEL",
        thought_signatures=True,
        **options,
    )


SIGNED_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "get_weather", "arguments": '{"city": "Chennai"}'},
    "extra_content": {"google": {"thought_signature": "sig-123"}},
}


def test_gemini_thought_signature_is_kept_and_sent_back():
    fake = FakeApi(reply(content=None, tool_calls=[SIGNED_CALL]), reply("31 degrees."))
    chat, _ = gemini(fake)
    first = chat.complete([{"role": "user", "content": "Weather?"}])
    assert first.tool_calls[0].extra_content == {"google": {"thought_signature": "sig-123"}}

    messages = [
        {"role": "user", "content": "Weather?"},
        first.as_message(),
        {"role": "tool", "tool_call_id": "c1", "content": "31"},
    ]
    chat.complete(messages)
    sent = fake.body(1)["messages"][1]["tool_calls"][0]
    assert sent["extra_content"]["google"]["thought_signature"] == "sig-123"


def test_gemini_gets_the_skip_signature_for_another_engines_tool_call():
    unsigned = {k: v for k, v in SIGNED_CALL.items() if k != "extra_content"}
    fake = FakeApi(reply("31 degrees."))
    chat, _ = gemini(fake)
    chat.complete([{"role": "assistant", "content": None, "tool_calls": [unsigned]}])
    sent = fake.body()["messages"][0]["tool_calls"][0]
    assert (
        sent["extra_content"]["google"]["thought_signature"] == "skip_thought_signature_validator"
    )


def test_groq_never_receives_gemini_only_fields():
    fake = FakeApi(reply("31 degrees."))
    chat, _ = make(fake)
    message = {"role": "assistant", "content": None, "tool_calls": [SIGNED_CALL]}
    chat.complete([message])
    assert "extra_content" not in fake.body()["messages"][0]["tool_calls"][0]
    assert "extra_content" in message["tool_calls"][0]  # the caller's copy is untouched


def test_reply_cut_off_by_max_tokens_keeps_whole_sentences_only():
    fake = FakeApi(reply("It is sunny. Tomorrow it will be twenty", finish_reason="length"))
    chat, _ = make(fake)
    assert chat.complete([{"role": "user", "content": "Weather?"}]).text == "It is sunny."


@pytest.mark.parametrize(
    ("cut", "kept"),
    [
        ("It is sunny. The high is 31.5 degrees and the low is", "It is sunny."),
        ("It is sunny. The high is 31.", "It is sunny."),  # maybe "31.5" cut short
        ("Ask Dr. Rao about it. He said the plan costs Rs. 500 and", "Ask Dr. Rao about it."),
        ("See example.com for more. It opens at 9 a.m. and", "See example.com for more."),
        ('He said "go now." Then he', 'He said "go now."'),
        ("Really? Yes! And then", "Really? Yes!"),
        ("No sentence end at all", "No sentence end at all"),
        ("Version 3.5 is out", "Version 3.5 is out"),
    ],
)
def test_cut_off_reply_is_trimmed_at_a_real_sentence_end(cut, kept):
    from app.core.text import last_whole_sentences

    assert last_whole_sentences(cut) == kept
