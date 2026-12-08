"""Jarvis's brain: keeps the conversation, asks the LLM and runs the tools it calls."""

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime

from app.core.logging import get_logger
from app.core.text import plain_punctuation
from app.llm.base import ChatModel, Message
from app.tools.base import ToolBox

log = get_logger(__name__)

SYSTEM_PROMPT = """\
You are Jarvis, a helpful voice assistant running on the user's Windows laptop.

Your replies are spoken aloud by a text-to-speech voice, so:
- Answer in one to three short sentences, unless the user asks for more detail.
- Use plain sentences only: no markdown, bullet points, tables, emojis, code or URLs.
- Write numbers and units the way they are said, for example "31 degrees".

The user speaks Indian English and you get a speech-to-text transcript, which can
contain recognition mistakes. Read it charitably; if a request is unclear, ask one
short question.

Use the get_weather tool for any question about weather; never guess the weather.
You cannot yet open apps, files or websites, set reminders or timers, search the
web, read the news or send messages. If asked, say in one sentence that you can't
do that yet. Never claim to have done something you did not do.

Current date and time: {now}.{home}"""

FALLBACK_ANSWER = "Sorry, I don't have an answer for that."


class TurnCancelled(Exception):
    """The user interrupted, so this reply is no longer wanted."""


@dataclass(frozen=True)
class Reply:
    text: str
    engine: str  # the LLM engine that wrote the final answer
    llm_seconds: float  # total time spent waiting for the LLM, every round
    tools_used: tuple[str, ...]


class Brain:
    def __init__(
        self,
        chat: ChatModel,
        tools: ToolBox | None = None,
        *,
        home_city: str | None = None,
        history_turns: int = 6,
        forget_after_seconds: float = 300.0,
        max_tool_rounds: int = 3,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.chat = chat
        self.tools = tools or ToolBox()
        self.home_city = home_city
        self.history_turns = history_turns
        self.forget_after_seconds = forget_after_seconds
        self.max_tool_rounds = max_tool_rounds
        self._clock = clock
        self._now = now
        self._history: list[Message] = []  # user and assistant messages only
        self._last_turn = -float("inf")
        # An interrupted turn may still be finishing on its own thread while the
        # next one starts, so history changes are serialised.
        self._lock = threading.Lock()

    @property
    def history(self) -> list[Message]:
        with self._lock:
            return list(self._history)

    def forget(self) -> None:
        with self._lock:
            self._history.clear()

    def reply(self, text: str, cancelled: Callable[[], bool] | None = None) -> Reply:
        """Answer one user message.

        Raises LLMError if no model could answer, or TurnCancelled once `cancelled()`
        is true (checked between LLM calls). Either way the history is unchanged.
        """
        cancelled = cancelled or (lambda: False)
        with self._lock:
            if self._clock() - self._last_turn > self.forget_after_seconds and self._history:
                log.info("brain.forgot", messages=len(self._history), reason="idle")
                self._history.clear()
            past = list(self._history)

        user: Message = {"role": "user", "content": text}
        messages: list[Message] = [self._system(), *past, user]
        specs = self.tools.specs() or None
        tools_used: list[str] = []
        llm_seconds = 0.0

        result = self.chat.complete(messages, specs)
        llm_seconds += result.elapsed_seconds
        rounds = 0
        while result.tool_calls and rounds < self.max_tool_rounds:
            if cancelled():
                raise TurnCancelled
            rounds += 1
            messages.append(result.as_message())
            for call in result.tool_calls:
                output = self.tools.call(call.name, call.arguments)
                tools_used.append(call.name)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
            if cancelled():
                raise TurnCancelled
            result = self.chat.complete(messages, specs)
            llm_seconds += result.elapsed_seconds

        if cancelled():  # never remember an answer the user did not hear
            raise TurnCancelled
        # Still asking for tools after max_tool_rounds: the model is stuck.
        answer = plain_punctuation("" if result.tool_calls else result.text) or FALLBACK_ANSWER
        self._remember(user, {"role": "assistant", "content": answer})
        return Reply(answer, result.engine, llm_seconds, tuple(tools_used))

    def _remember(self, user: Message, assistant: Message) -> None:
        with self._lock:
            self._history += [user, assistant]
            keep = self.history_turns * 2
            self._history = self._history[-keep:] if keep else []
            self._last_turn = self._clock()

    def _system(self) -> Message:
        now = self._now().strftime("%A %d %B %Y, %I:%M %p")
        home = f"\nThe user lives in {self.home_city}." if self.home_city else ""
        return {"role": "system", "content": SYSTEM_PROMPT.format(now=now, home=home)}
