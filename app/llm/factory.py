"""Build the chat model (or fallback chain of models) from settings."""

from app.core.config import Settings, get_settings
from app.core.fallback import FallbackChain
from app.core.logging import get_logger
from app.llm.base import ChatModel, ChatResult, LLMError, Message
from app.llm.openai_chat import GEMINI_URL, GROQ_URL, OpenAIChat

log = get_logger(__name__)


class FallbackChat:
    """Asks each model in order, e.g. Groq first and Gemini if Groq fails."""

    def __init__(self, models: list[ChatModel]) -> None:
        self._chain = FallbackChain(models, kind="llm", error_type=LLMError)
        self.models = self._chain.engines
        self.name = self._chain.name

    def complete(self, messages: list[Message], tools: list[dict] | None = None) -> ChatResult:
        return self._chain.run(lambda model: model.complete(messages, tools))


def build_groq_chat(settings: Settings) -> OpenAIChat | None:
    if settings.groq_api_key is None:
        return None
    return OpenAIChat(
        name="groq",
        url=GROQ_URL,
        api_key=settings.groq_api_key.get_secret_value(),
        key_setting="GROQ_API_KEY",
        model=settings.llm_groq_model,
        model_setting="LLM_GROQ_MODEL",
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        reasoning_effort=settings.llm_groq_reasoning_effort,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def build_gemini_chat(settings: Settings) -> OpenAIChat | None:
    if settings.gemini_api_key is None:
        return None
    return OpenAIChat(
        name="gemini",
        url=GEMINI_URL,
        api_key=settings.gemini_api_key.get_secret_value(),
        key_setting="GEMINI_API_KEY",
        model=settings.llm_gemini_model,
        model_setting="LLM_GEMINI_MODEL",
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        # Gemini 3 thinks hard by default, and thinking counts against max_tokens.
        reasoning_effort=settings.llm_gemini_reasoning_effort,
        thought_signatures=True,
        timeout_seconds=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )


def build_chat(settings: Settings | None = None) -> ChatModel:
    """The model LLM_PROVIDER asks for, then the other one if LLM_FALLBACK is on.

    Raises RuntimeError when no API key is set at all.
    """
    s = settings or get_settings()
    builders = {"groq": build_groq_chat, "gemini": build_gemini_chat}
    order = [s.llm_provider] + [p for p in builders if p != s.llm_provider]
    if not s.llm_fallback:
        order = order[:1]

    models: list[ChatModel] = []
    for provider in order:
        model = builders[provider](s)
        if model is None:
            log.info(
                "llm.no_key", provider=provider, hint=f"set {provider.upper()}_API_KEY in .env"
            )
        else:
            models.append(model)

    if not models:
        wanted = " or ".join(f"{p.upper()}_API_KEY" for p in order)
        raise RuntimeError(f"no LLM available: set {wanted} in .env")
    log.info("llm.ready", models=[f"{m.name}:{getattr(m, 'model', '?')}" for m in models])
    return models[0] if len(models) == 1 else FallbackChat(models)
