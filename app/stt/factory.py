"""Build the speech-to-text engine chain from settings."""

from app.core.config import Settings, get_settings
from app.core.logging import get_logger
from app.stt.base import SpeechToText
from app.stt.fallback import FallbackTranscriber
from app.stt.groq_whisper import GroqWhisper
from app.stt.local_whisper import LocalWhisper

log = get_logger(__name__)


def build_groq(settings: Settings, **overrides) -> GroqWhisper | None:
    """Groq Whisper, or None when GROQ_API_KEY is not set."""
    if settings.groq_api_key is None:
        return None
    options = {
        "model": settings.stt_groq_model,
        "language": settings.stt_language,
        "prompt": settings.stt_prompt,
        "timeout_seconds": settings.stt_timeout_seconds,
        "max_retries": settings.stt_max_retries,
        **overrides,
    }
    return GroqWhisper(settings.groq_api_key.get_secret_value(), **options)


def build_local(settings: Settings) -> LocalWhisper:
    """Local faster-whisper. Raises RuntimeError if the model is not downloaded."""
    return LocalWhisper(
        model=settings.stt_model,
        models_dir=settings.models_dir,
        language=settings.stt_language,
        compute_type=settings.stt_compute_type,
        beam_size=settings.stt_beam_size,
        prompt=settings.stt_prompt,
    )


def build_transcriber(settings: Settings | None = None) -> SpeechToText:
    """The engine (or fallback chain of engines) that STT_PROVIDER asks for."""
    s = settings or get_settings()
    engines: list[SpeechToText] = []

    if s.stt_provider == "groq":
        groq = build_groq(s)
        if groq is None:
            log.warning("stt.groq.no_key", hint="set GROQ_API_KEY in .env; using local Whisper")
        else:
            engines.append(groq)

    if s.stt_provider == "local" or s.stt_fallback or not engines:
        try:
            engines.append(build_local(s))
        except RuntimeError as exc:
            if not engines:
                raise
            log.warning("stt.local.unavailable", error=str(exc), effect="no offline fallback")

    log.info("stt.ready", engines=[e.name for e in engines])
    return engines[0] if len(engines) == 1 else FallbackTranscriber(engines)
