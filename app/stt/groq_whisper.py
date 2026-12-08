"""Speech-to-text with Whisper large-v3 on Groq's API (free tier).

More accurate than local Whisper on Indian-English speech, and usually faster too,
because Groq runs the large model on its own hardware.

Retries, cooldowns and key scrubbing come from app.core.service.ApiClient; every
failure becomes a TranscriptionError, so the fallback engine always gets its turn.
"""

import time
from collections.abc import Callable

import httpx
import numpy as np

from app.core.service import ApiClient
from app.stt.base import SAMPLE_RATE, Transcript, TranscriptionError, check_audio, to_wav_bytes

API_URL = "https://api.groq.com/openai/v1/audio/transcriptions"


class GroqWhisper:
    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str = "whisper-large-v3",
        language: str | None = "en",
        prompt: str | None = None,
        timeout_seconds: float = 8.0,
        max_retries: int = 1,
        max_wait_seconds: float = 2.0,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.language = language or None
        self.prompt = prompt or None
        self._api = ApiClient(
            engine=self.name,
            error_type=TranscriptionError,
            api_key=api_key,
            key_setting="GROQ_API_KEY",
            model=model,
            model_setting="STT_GROQ_MODEL",
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            max_wait_seconds=max_wait_seconds,
            transport=transport,
            sleep=sleep,
        )

    def transcribe(self, audio: np.ndarray, samplerate: int = SAMPLE_RATE) -> Transcript:
        audio = check_audio(audio, samplerate)
        files = {"file": ("command.wav", to_wav_bytes(audio), "audio/wav")}
        data = {"model": self.model, "response_format": "json", "temperature": "0"}
        if self.language:
            data["language"] = self.language
        if self.prompt:
            data["prompt"] = self.prompt

        start = time.perf_counter()
        response = self._api.post(API_URL, files=files, data=data)
        try:
            text = str(response.json()["text"]).strip()
        except (ValueError, KeyError, TypeError) as exc:
            raise self._api.error(f"unexpected response: {response.text[:200]!r}") from exc

        return Transcript(
            text=text,
            engine=self.name,
            language=self.language,
            audio_seconds=audio.size / SAMPLE_RATE,
            elapsed_seconds=time.perf_counter() - start,
        )

    def close(self) -> None:
        self._api.close()
