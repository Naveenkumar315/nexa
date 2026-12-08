"""Chat through any OpenAI-compatible API: Groq and Gemini both offer one, free tier.

One class for both providers keeps the request, the tool-call parsing and the error
handling identical, whichever model answers.
"""

import time
from collections.abc import Callable

import httpx

from app.core.logging import get_logger
from app.core.service import ApiClient
from app.core.text import last_whole_sentences
from app.llm.base import ChatResult, LLMError, Message, ToolCall

log = get_logger(__name__)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

# Google's documented placeholder for a tool call that has no thought signature of
# its own, e.g. one Groq made before Gemini took over mid-turn.
SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"


class OpenAIChat:
    def __init__(
        self,
        *,
        name: str,
        url: str,
        api_key: str,
        key_setting: str,
        model: str,
        model_setting: str,
        temperature: float = 0.4,
        max_tokens: int = 1024,
        reasoning_effort: str | None = None,
        thought_signatures: bool = False,
        timeout_seconds: float = 15.0,
        max_retries: int = 1,
        max_wait_seconds: float = 2.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.name = name
        self.url = url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort or None
        # Gemini 3: every tool call sent back must carry a thought signature.
        self.thought_signatures = thought_signatures
        self._api = ApiClient(
            engine=name,
            error_type=LLMError,
            api_key=api_key,
            key_setting=key_setting,
            model=model,
            model_setting=model_setting,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_wait_seconds=max_wait_seconds,
            transport=transport,
            sleep=sleep,
        )

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> ChatResult:
        body: dict = {
            "model": self.model,
            "messages": self._outgoing(messages),
            "temperature": self.temperature,
            # Reasoning models spend part of this on thinking, so keep it roomy;
            # the system prompt is what keeps spoken answers short.
            "max_tokens": self.max_tokens,
        }
        if tools:
            body["tools"] = tools
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort

        start = time.perf_counter()
        try:
            response = self._api.post(self.url, json=body)
        except LLMError as exc:
            # Groq refuses a reply whose tool call came out malformed. The next
            # sample is usually fine, so try once more before falling back.
            if exc.code != "tool_use_failed":
                raise
            log.warning("llm.tool_use_failed", engine=self.name, action="retrying once")
            response = self._api.post(self.url, json=body)
        elapsed = time.perf_counter() - start

        try:
            choice = response.json()["choices"][0]
            message = choice["message"]
            text = (message.get("content") or "").strip()
            calls = tuple(
                ToolCall(
                    id=str(call.get("id") or f"call_{index}"),
                    name=str(call["function"]["name"]),
                    arguments=str(call["function"].get("arguments") or "{}"),
                    extra_content=call.get("extra_content")
                    if isinstance(call.get("extra_content"), dict)
                    else None,
                )
                for index, call in enumerate(message.get("tool_calls") or [])
            )
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
            raise self._api.error(f"unexpected response: {response.text[:200]!r}") from exc

        reason = choice.get("finish_reason")
        if not text and not calls:
            raise self._api.error(f"empty reply (finish_reason={reason})")
        if reason == "length" and text:
            # Cut off by max_tokens: speak whole sentences only, never half of one.
            log.warning("llm.reply_cut_off", engine=self.name, max_tokens=self.max_tokens)
            text = last_whole_sentences(text)

        return ChatResult(
            text=text,
            engine=self.name,
            model=self.model,
            elapsed_seconds=elapsed,
            tool_calls=calls,
        )

    def close(self) -> None:
        self._api.close()

    def _outgoing(self, messages: list[Message]) -> list[Message]:
        """The messages as this provider wants them. Gemini needs a thought signature
        on every tool call sent back; other providers may reject the unknown field."""
        prepared: list[Message] = []
        for message in messages:
            calls = message.get("tool_calls")
            if not calls:
                prepared.append(message)
                continue
            fixed = []
            for call in calls:
                call = dict(call)
                extra = call.pop("extra_content", None) or {}
                if self.thought_signatures:
                    google = dict(extra.get("google") or {})
                    google.setdefault("thought_signature", SKIP_THOUGHT_SIGNATURE)
                    call["extra_content"] = {**extra, "google": google}
                fixed.append(call)
            prepared.append({**message, "tool_calls": fixed})
        return prepared
