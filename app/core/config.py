"""Application settings, loaded from environment variables and the .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# app/core/config.py -> parents[0]=core, [1]=app, [2]=repo root.
# Derived from __file__ so it is absolute regardless of the current working directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # App
    app_name: str = "Nexa"
    env: Literal["dev", "test", "prod"] = "dev"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    host: str = "127.0.0.1"
    port: int = 8765

    # Audio (consumed in Phase 2)
    sample_rate: int = 16000
    channels: int = 1
    frame_size: int = 1280
    ring_buffer_seconds: float = 10.0
    wake_word_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    # Matched against device names (case-insensitive substring). Falls back to the
    # Windows default mic when nothing matches, e.g. the headset is unplugged.
    input_device_name: str | None = "Plantronics"
    # Optional hard override. Indexes shift when devices change, so prefer the name.
    input_device_index: int | None = None
    pre_roll_seconds: float = 1.0

    # Recording the command after the wake word
    vad_threshold: float = Field(default=0.5, ge=0.0, le=1.0)
    end_silence_seconds: float = Field(default=1.0, gt=0)
    command_start_timeout_seconds: float = Field(default=4.0, gt=0)
    max_command_seconds: float = Field(default=15.0, gt=0)
    # Speech needed before a recording counts as a command. Filters out knocks
    # and coughs, which Whisper would otherwise "transcribe" as words.
    min_speech_seconds: float = Field(default=0.25, ge=0)

    # Play a short chime when the wake word is heard, so you know to speak.
    wake_chime: bool = True

    # Speech-to-text. "groq" = Whisper large-v3 on Groq, falling back to local
    # faster-whisper if Groq fails; "local" = faster-whisper only (offline).
    stt_provider: Literal["groq", "local"] = "groq"
    stt_fallback: bool = True
    # Language code such as "en"; empty means detect it from each recording.
    stt_language: str | None = "en"
    # Spellings Whisper should prefer: agent names, tech terms, places. Blank = none.
    stt_prompt: str | None = (
        "Jarvis, Arya, Tyrion, Varys, Sam, Bran, Hodor. "
        "LangGraph, FastAPI, React, Node.js, Python, GenAI, LLM, RAG, LinkedIn. "
        "Chennai, Bengaluru, Germany, Netherlands."
    )
    # Groq
    stt_groq_model: str = "whisper-large-v3"
    stt_timeout_seconds: float = Field(default=8.0, gt=0)
    stt_max_retries: int = Field(default=1, ge=0)
    # Local faster-whisper, on the CPU
    stt_model: str = "small"
    stt_compute_type: str = "int8"
    stt_beam_size: int = Field(default=5, ge=1)

    # LLM ("the brain"). Both providers have a free tier; with LLM_FALLBACK the
    # other one answers when the first fails. Groq retires models often: when one
    # goes, set LLM_GROQ_MODEL to its replacement (console.groq.com/docs/deprecations).
    llm_provider: Literal["groq", "gemini"] = "groq"
    llm_fallback: bool = True
    llm_groq_model: str = "openai/gpt-oss-120b"
    # How hard a reasoning model thinks before answering: low, medium or high.
    # Low keeps voice replies fast. Blank for models that do not reason.
    llm_groq_reasoning_effort: str | None = "low"
    llm_gemini_model: str = "gemini-flash-latest"
    llm_gemini_reasoning_effort: str | None = "low"
    llm_temperature: float = Field(default=0.4, ge=0.0, le=2.0)
    llm_max_tokens: int = Field(default=1024, ge=64)
    llm_timeout_seconds: float = Field(default=15.0, gt=0)
    llm_max_retries: int = Field(default=1, ge=0)
    # Conversation memory: the last N exchanges, forgotten after a quiet spell.
    chat_history_turns: int = Field(default=6, ge=0)
    chat_forget_after_minutes: float = Field(default=5.0, gt=0)
    # Used when you ask for the weather without naming a city, e.g. "Chennai".
    home_city: str | None = None

    # Text-to-speech. "edge" = Microsoft Edge online voices (free, no key), with
    # Piper (offline) as the fallback; "piper" = offline only.
    tts_provider: Literal["edge", "piper"] = "edge"
    tts_fallback: bool = True
    # en-IN-NeerjaNeural (female) or en-IN-PrabhatNeural (male) for Indian English.
    tts_edge_voice: str = "en-IN-NeerjaNeural"
    # Speaking speed relative to normal, e.g. "+10%" or "-5%".
    tts_edge_rate: str = Field(default="+0%", pattern=r"^[+-]\d{1,3}%$")
    tts_timeout_seconds: float = Field(default=8.0, gt=0)
    # Offline voice, downloaded by scripts/download_models.py.
    tts_piper_voice: str = "en_US-lessac-medium"
    # Part of the speaker/headset name. Empty = the Windows default output.
    output_device_name: str | None = None

    # Conversation loop
    # After Jarvis answers, keep listening this long for a follow-up without the
    # wake word (0 = always say the wake word).
    follow_up_seconds: float = Field(default=5.0, ge=0)
    # Saying the wake word while Jarvis is talking stops it and listens again.
    barge_in: bool = True

    # API keys. Only ever set in .env, never in code. SecretStr keeps them out of
    # logs and reprs; read one with .get_secret_value() at the point of use.
    groq_api_key: SecretStr | None = None
    gemini_api_key: SecretStr | None = None

    # Paths
    allowed_file_roots: list[Path] = Field(default_factory=list)
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    logs_dir: Path = PROJECT_ROOT / "logs"
    models_dir: Path = PROJECT_ROOT / "data" / "models"

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, v: object) -> object:
        return v.upper() if isinstance(v, str) else v

    @field_validator(
        "stt_prompt",
        "home_city",
        "llm_groq_reasoning_effort",
        "llm_gemini_reasoning_effort",
        "output_device_name",
        mode="before",
    )
    @classmethod
    def _blank_is_none(cls, v: object) -> object:
        return None if isinstance(v, str) and not v.strip() else v

    @field_validator("stt_language", mode="before")
    @classmethod
    def _language_code(cls, v: object) -> object:
        # "EN" -> "en"; blank or "auto" -> None, meaning detect it per recording.
        if isinstance(v, str):
            v = v.strip().lower()
            return None if v in ("", "auto") else v
        return v

    @field_validator("groq_api_key", "gemini_api_key", mode="before")
    @classmethod
    def _blank_key_is_unset(cls, v: object) -> object:
        # `GROQ_API_KEY=` in .env means "not configured", not an empty key. Stray
        # spaces around a pasted key would make an invalid HTTP header.
        if isinstance(v, str):
            v = v.strip()
            return v or None
        return v

    @field_validator("project_root", "data_dir", "logs_dir", "models_dir")
    @classmethod
    def _absolute_path(cls, v: Path) -> Path:
        return v if v.is_absolute() else (PROJECT_ROOT / v).resolve()

    @field_validator("allowed_file_roots")
    @classmethod
    def _absolute_paths(cls, v: list[Path]) -> list[Path]:
        return [p if p.is_absolute() else (PROJECT_ROOT / p).resolve() for p in v]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    settings.logs_dir.mkdir(parents=True, exist_ok=True)
    return settings
