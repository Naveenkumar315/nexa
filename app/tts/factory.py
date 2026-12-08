"""Build the text-to-speech engine (or fallback chain of engines) from settings."""

from app.core.config import Settings, get_settings
from app.core.fallback import FallbackChain
from app.core.logging import get_logger
from app.tts.base import Speech, SpeechError, TextToSpeech
from app.tts.edge import EdgeVoice
from app.tts.piper import PiperVoice

log = get_logger(__name__)


class FallbackVoice:
    """Tries each voice in order, e.g. Edge first and Piper if Edge fails."""

    def __init__(self, voices: list[TextToSpeech]) -> None:
        self._chain = FallbackChain(voices, kind="tts", error_type=SpeechError)
        self.voices = self._chain.engines
        self.name = self._chain.name

    def synthesize(self, text: str) -> Speech:
        return self._chain.run(lambda voice: voice.synthesize(text))


def build_edge(settings: Settings) -> EdgeVoice:
    return EdgeVoice(
        settings.tts_edge_voice,
        rate=settings.tts_edge_rate,
        timeout_seconds=settings.tts_timeout_seconds,
    )


def build_piper(settings: Settings) -> PiperVoice:
    """Raises RuntimeError if the voice is not downloaded."""
    return PiperVoice(settings.tts_piper_voice, settings.models_dir)


def build_voice(settings: Settings | None = None) -> TextToSpeech:
    """The voice TTS_PROVIDER asks for, with Piper as the offline fallback."""
    s = settings or get_settings()
    voices: list[TextToSpeech] = []

    if s.tts_provider == "edge":
        voices.append(build_edge(s))

    if s.tts_provider == "piper" or s.tts_fallback:
        try:
            voices.append(build_piper(s))
        except RuntimeError as exc:
            if not voices:
                raise
            log.warning("tts.piper.unavailable", error=str(exc), effect="no offline voice")

    log.info("tts.ready", voices=[v.name for v in voices])
    return voices[0] if len(voices) == 1 else FallbackVoice(voices)
