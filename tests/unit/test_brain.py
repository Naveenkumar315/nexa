import copy
from datetime import datetime

import pytest

from app.assistant.brain import FALLBACK_ANSWER, Brain
from app.llm.base import ChatResult, LLMError, ToolCall
from app.tools.base import Tool, ToolBox

NOW = datetime(2026, 12, 8, 15, 30)  # a Tuesday


class FakeChat:
    """Replays ChatResults (or raises LLMErrors) and records every call."""

    name = "fake"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls: list[tuple[list[dict], list[dict] | None]] = []

    def complete(self, messages, tools=None):
        # Deep copy: the brain keeps appending to the same list between rounds.
        self.calls.append((copy.deepcopy(messages), copy.deepcopy(tools)))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def answer(text, engine="groq", seconds=0.5):
    return ChatResult(text, engine, "llama", seconds)


def wants_tool(*calls, engine="groq", seconds=0.25):
    return ChatResult("", engine, "llama", seconds, tuple(ToolCall(*call) for call in calls))


def weather_tool(log=None):
    def get_weather(city: str) -> str:
        if log is not None:
            log.append(city)
        return f"Sunny and 31 degrees in {city}."

    return Tool(
        name="get_weather",
        description="Weather for a city.",
        parameters={"type": "object", "properties": {"city": {"type": "string"}}},
        run=get_weather,
    )


def make(chat, *, tools=None, clock=None, **options):
    return Brain(chat, tools, clock=clock or Clock(), now=lambda: NOW, **options)


def roles(messages):
    return [m["role"] for m in messages]


def test_plain_answer():
    chat = FakeChat(answer("Hello there.", engine="gemini", seconds=0.7))
    reply = make(chat).reply("Hi")

    assert reply.text == "Hello there."
    assert reply.engine == "gemini"
    assert reply.llm_seconds == pytest.approx(0.7)
    assert reply.tools_used == ()
    messages, tools = chat.calls[0]
    assert roles(messages) == ["system", "user"]
    assert messages[1] == {"role": "user", "content": "Hi"}
    assert tools is None  # no tools registered: none offered


def test_system_prompt_has_date_time_and_no_home_city_by_default():
    chat = FakeChat(answer("ok"))
    make(chat).reply("Hi")
    system = chat.calls[0][0][0]["content"]
    assert "Tuesday 08 December 2026, 03:30 PM" in system
    assert "lives in" not in system


def test_system_prompt_mentions_home_city_when_set():
    chat = FakeChat(answer("ok"))
    make(chat, home_city="Chennai").reply("Hi")
    assert "The user lives in Chennai." in chat.calls[0][0][0]["content"]


def test_system_prompt_uses_the_time_of_each_turn():
    chat = FakeChat(answer("one"), answer("two"))
    times = iter([datetime(2026, 1, 1, 9, 0), datetime(2026, 1, 1, 9, 5)])
    brain = Brain(chat, clock=Clock(), now=lambda: next(times))
    brain.reply("a")
    brain.reply("b")
    assert "09:00 AM" in chat.calls[0][0][0]["content"]
    assert "09:05 AM" in chat.calls[1][0][0]["content"]


def test_tool_round_trip():
    cities: list[str] = []
    chat = FakeChat(
        wants_tool(("call_1", "get_weather", '{"city": "Chennai"}'), seconds=0.25),
        answer("It is sunny in Chennai.", seconds=0.5),
    )
    brain = make(chat, tools=ToolBox([weather_tool(cities)]))

    reply = brain.reply("What's the weather in Chennai?")

    assert cities == ["Chennai"]
    assert reply.text == "It is sunny in Chennai."
    assert reply.tools_used == ("get_weather",)
    assert reply.llm_seconds == pytest.approx(0.75)
    assert len(chat.calls) == 2

    first, tools = chat.calls[0]
    assert roles(first) == ["system", "user"]
    assert [t["function"]["name"] for t in tools] == ["get_weather"]

    second, tools_again = chat.calls[1]
    assert roles(second) == ["system", "user", "assistant", "tool"]
    assert tools_again == tools
    assert second[2]["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "Chennai"}'},
        }
    ]
    assert second[3] == {
        "role": "tool",
        "tool_call_id": "call_1",
        "content": "Sunny and 31 degrees in Chennai.",
    }


def test_several_tool_calls_in_one_round_each_get_their_result():
    chat = FakeChat(
        wants_tool(
            ("a", "get_weather", '{"city": "Chennai"}'),
            ("b", "get_weather", '{"city": "Delhi"}'),
        ),
        answer("Both sunny."),
    )
    reply = make(chat, tools=ToolBox([weather_tool()])).reply("Chennai and Delhi?")

    assert reply.tools_used == ("get_weather", "get_weather")
    second = chat.calls[1][0]
    assert roles(second) == ["system", "user", "assistant", "tool", "tool"]
    assert [(m["tool_call_id"], m["content"]) for m in second[3:]] == [
        ("a", "Sunny and 31 degrees in Chennai."),
        ("b", "Sunny and 31 degrees in Delhi."),
    ]


def test_unknown_tool_error_is_sent_back_to_the_model():
    chat = FakeChat(wants_tool(("x", "open_app", "{}")), answer("I can't do that yet."))
    reply = make(chat, tools=ToolBox([weather_tool()])).reply("Open Chrome")
    tool_message = chat.calls[1][0][-1]
    assert tool_message["tool_call_id"] == "x"
    assert tool_message["content"].startswith("Error:")
    assert reply.text == "I can't do that yet."


def test_history_keeps_user_and_assistant_only():
    chat = FakeChat(
        wants_tool(("call_1", "get_weather", '{"city": "Chennai"}')),
        answer("Sunny."),
        answer("You're welcome."),
    )
    brain = make(chat, tools=ToolBox([weather_tool()]))
    brain.reply("Weather?")

    assert brain.history == [
        {"role": "user", "content": "Weather?"},
        {"role": "assistant", "content": "Sunny."},
    ]

    brain.reply("Thanks")
    sent = chat.calls[2][0]
    assert roles(sent) == ["system", "user", "assistant", "user"]
    assert [m["content"] for m in sent[1:]] == ["Weather?", "Sunny.", "Thanks"]


def test_history_property_is_a_copy():
    brain = make(FakeChat(answer("ok")))
    brain.reply("Hi")
    brain.history.clear()
    assert len(brain.history) == 2


def test_history_is_trimmed_to_history_turns_exchanges():
    chat = FakeChat(*(answer(f"a{i}") for i in range(4)))
    brain = make(chat, history_turns=2)
    for i in range(4):
        brain.reply(f"q{i}")

    assert [m["content"] for m in brain.history] == ["q2", "a2", "q3", "a3"]
    # The last call carried the two exchanges before it.
    assert [m["content"] for m in chat.calls[3][0][1:]] == ["q1", "a1", "q2", "a2", "q3"]


def test_history_turns_zero_keeps_nothing():
    chat = FakeChat(answer("one"), answer("two"))
    brain = make(chat, history_turns=0)
    brain.reply("first")
    assert brain.history == []
    brain.reply("second")
    assert roles(chat.calls[1][0]) == ["system", "user"]


def test_idle_longer_than_forget_after_clears_history():
    clock = Clock()
    chat = FakeChat(answer("one"), answer("two"), answer("three"))
    brain = make(chat, clock=clock, forget_after_seconds=300)

    brain.reply("first")
    clock.now += 300  # exactly the limit: still remembered
    brain.reply("second")
    assert [m["content"] for m in chat.calls[1][0][1:]] == ["first", "one", "second"]

    clock.now += 300.5  # idle since the second reply: forgotten
    brain.reply("third")
    assert roles(chat.calls[2][0]) == ["system", "user"]
    assert [m["content"] for m in brain.history] == ["third", "three"]


def test_forget_clears_history():
    brain = make(FakeChat(answer("ok")))
    brain.reply("Hi")
    brain.forget()
    assert brain.history == []


def test_llm_error_propagates_and_leaves_history_unchanged():
    chat = FakeChat(answer("one"), LLMError("all down", engine="groq"))
    brain = make(chat)
    brain.reply("first")
    before = brain.history

    with pytest.raises(LLMError, match="all down"):
        brain.reply("second")
    assert brain.history == before


def test_llm_error_after_a_tool_call_leaves_history_unchanged():
    chat = FakeChat(
        wants_tool(("c", "get_weather", '{"city": "Chennai"}')),
        LLMError("timeout", engine="groq"),
    )
    brain = make(chat, tools=ToolBox([weather_tool()]))
    with pytest.raises(LLMError):
        brain.reply("Weather?")
    assert brain.history == []


def test_model_stuck_on_tools_stops_after_max_tool_rounds():
    calls = [wants_tool((f"c{i}", "get_weather", '{"city": "Chennai"}')) for i in range(10)]
    chat = FakeChat(*calls)
    brain = make(chat, tools=ToolBox([weather_tool()]), max_tool_rounds=3)

    reply = brain.reply("Weather?")

    assert len(chat.calls) == 4  # the first ask plus three tool rounds
    assert reply.text == FALLBACK_ANSWER
    assert reply.tools_used == ("get_weather",) * 3
    assert reply.llm_seconds == pytest.approx(4 * 0.25)
    assert brain.history[-1] == {"role": "assistant", "content": FALLBACK_ANSWER}


def test_max_tool_rounds_zero_never_runs_tools():
    cities: list[str] = []
    chat = FakeChat(wants_tool(("c", "get_weather", '{"city": "Chennai"}')))
    reply = make(chat, tools=ToolBox([weather_tool(cities)]), max_tool_rounds=0).reply("Weather?")
    assert cities == []
    assert reply.text == FALLBACK_ANSWER
    assert len(chat.calls) == 1


def test_empty_answer_becomes_fallback():
    brain = make(FakeChat(answer("")))
    reply = brain.reply("Hmm")
    assert reply.text == FALLBACK_ANSWER
    assert brain.history[-1]["content"] == FALLBACK_ANSWER


def test_typographic_characters_become_plain():
    text = "It’s 31 degrees ‑ a “warm” day…"
    brain = make(FakeChat(answer(text)))
    reply = brain.reply("Weather?")
    assert reply.text == 'It\'s 31 degrees - a "warm" day...'
    assert brain.history[-1]["content"] == reply.text


def test_non_breaking_hyphen_becomes_plain_hyphen():
    reply = make(FakeChat(answer("A well‑known fact."))).reply("Tell me")
    assert reply.text == "A well-known fact."


# --- review regressions ------------------------------------------------------


def test_cancelled_between_tool_rounds_stops_and_remembers_nothing():
    from app.assistant.brain import TurnCancelled

    chat = FakeChat(wants_tool(("c1", "get_weather", '{"city": "Chennai"}')), answer("31."))
    brain = make(chat, tools=ToolBox([weather_tool()]))
    with pytest.raises(TurnCancelled):
        brain.reply("Weather?", cancelled=lambda: True)
    assert len(chat.calls) == 1  # the second LLM call was never made
    assert brain.history == []


def test_answer_finished_after_cancel_is_not_remembered():
    from app.assistant.brain import TurnCancelled

    flags = iter([True])
    brain = make(FakeChat(answer("It is sunny.")))
    with pytest.raises(TurnCancelled):
        brain.reply("Weather?", cancelled=lambda: next(flags))
    assert brain.history == []
