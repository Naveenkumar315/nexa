"""What every chat model shares: the result, the interface and the error.

Messages and tool definitions use the OpenAI chat format, which Groq and Gemini both
accept, so swapping providers never changes the code that builds a conversation.
"""

from dataclasses import dataclass, field
from typing import Any, Protocol

from app.core.service import ServiceError

Message = dict[str, Any]  # {"role": "user", "content": "..."} and friends


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: str  # JSON text, exactly as the model wrote it
    # Provider-specific fields to send back unchanged, e.g. Gemini's
    # {"google": {"thought_signature": ...}}, without which Gemini 3 rejects the
    # follow-up request.
    extra_content: dict[str, Any] | None = None


@dataclass(frozen=True)
class ChatResult:
    text: str
    engine: str  # e.g. "groq" or "gemini"
    model: str
    elapsed_seconds: float
    tool_calls: tuple[ToolCall, ...] = field(default=())

    def as_message(self) -> Message:
        """This reply as an assistant message, to send back with the tool results."""
        message: Message = {"role": "assistant", "content": self.text or None}
        if self.tool_calls:
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.arguments},
                    **({"extra_content": call.extra_content} if call.extra_content else {}),
                }
                for call in self.tool_calls
            ]
        return message


class LLMError(ServiceError):
    """A chat model could not answer, so a fallback model should take over."""


class ChatModel(Protocol):
    name: str

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> ChatResult:
        """Reply to the conversation, possibly by asking for tool calls.

        Raises LLMError on failure.
        """
        ...
