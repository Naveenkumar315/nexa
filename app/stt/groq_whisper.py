"""Speech-to-text with Whisper large-v3 on Groq's API (free tier).

More accurate than local Whisper on Indian-English speech, and usually faster too,
because Groq runs the large model on its own hardware.

Retry policy, tuned for a voice assistant where every second is a second of silence:
- server errors (5xx) and dropped connections: retry quickly, `max_retries` times
- rate limit (429): retry only if Groq's Retry-After is no longer than `max_wait_seconds`
- timeout or an unreadable reply: no retry; falling back now beats waiting again
- rejected key (401/403) or unknown model (404): give up for the whole session

Every failure becomes a TranscriptionError, so the fallback engine always gets its
turn, and the API key is scrubbed from every error message.
"""

import ssl
import time
from collections.abc import Callable

import httpx
import numpy as np
import truststore

from app.core.logging import get_logger
from app.stt.base import (
    FOREVER,
    SAMPLE_RATE,
    Transcript,
    TranscriptionError,
    check_audio,
    to_wav_bytes,
)

log = get_logger(__name__)

API_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
OUTAGE_COOLDOWN_SECONDS = 30.0  # skip Groq this long after a timeout or outage
RATE_LIMIT_COOLDOWN_SECONDS = 60.0  # ...or after a rate limit with no Retry-After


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
        if not api_key or any(c.isspace() or not c.isprintable() for c in api_key):
            raise ValueError("GROQ_API_KEY is empty or contains spaces; check .env")
        self._api_key = api_key
        self.model = model
        self.language = language or None
        self.prompt = prompt or None
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.max_wait_seconds = max_wait_seconds
        self._sleep = sleep
        self._client = httpx.Client(
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(timeout_seconds, connect=min(3.0, timeout_seconds)),
            # Trust the Windows certificate store, so HTTPS works behind corporate
            # TLS inspection (same reason scripts/download_models.py uses truststore).
            verify=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT),
            transport=transport,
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
        response = self._post(files, data)
        try:
            text = str(response.json()["text"]).strip()
        except (ValueError, KeyError, TypeError) as exc:
            raise self._error(f"unexpected response: {response.text[:200]!r}") from exc

        return Transcript(
            text=text,
            engine=self.name,
            language=self.language,
            audio_seconds=audio.size / SAMPLE_RATE,
            elapsed_seconds=time.perf_counter() - start,
        )

    def close(self) -> None:
        self._client.close()

    def _post(self, files: dict, data: dict) -> httpx.Response:
        attempt = 0
        while True:
            wait: float | None
            try:
                response = self._client.post(API_URL, files=files, data=data)
            except httpx.TimeoutException as exc:
                raise self._error(
                    f"no reply within {self.timeout_seconds}s", OUTAGE_COOLDOWN_SECONDS
                ) from exc
            except httpx.LocalProtocolError as exc:
                # The request itself is malformed (e.g. a bad header): no retry helps.
                # Its message can quote the Authorization header, so do not echo it.
                raise self._error(
                    "could not build the request; check GROQ_API_KEY", FOREVER
                ) from exc
            except httpx.TransportError as exc:
                error = self._error(f"network error: {exc}", OUTAGE_COOLDOWN_SECONDS)
                wait = 0.5 * 2**attempt
            except httpx.HTTPError as exc:
                # Any other httpx failure, e.g. a body that does not decode, as a
                # TLS-inspecting proxy can produce.
                raise self._error(f"unreadable reply: {exc}", OUTAGE_COOLDOWN_SECONDS) from exc
            else:
                if response.is_success:
                    return response
                error, wait = self._classify(response, attempt)

            if wait is None or attempt >= self.max_retries or wait > self.max_wait_seconds:
                raise error
            attempt += 1
            log.warning("stt.groq.retry", attempt=attempt, wait=round(wait, 2), reason=str(error))
            self._sleep(wait)

    def _classify(
        self, response: httpx.Response, attempt: int
    ) -> tuple[TranscriptionError, float | None]:
        """The error for a failed response, and how long to wait before retrying it
        (None: do not retry)."""
        status = response.status_code
        detail = _error_message(response)

        if status in (401, 403):
            return self._error(
                f"Groq rejected the API key (HTTP {status}). Check GROQ_API_KEY in .env", FOREVER
            ), None
        if status == 404:
            return self._error(
                f"model '{self.model}' not found (HTTP 404): {detail}. Check STT_GROQ_MODEL",
                FOREVER,
            ), None
        if status == 429:
            retry_after = _retry_after_seconds(response)
            return self._error(
                f"rate limited (HTTP 429): {detail}",
                retry_after if retry_after is not None else RATE_LIMIT_COOLDOWN_SECONDS,
            ), retry_after
        if status >= 500:
            return self._error(
                f"Groq server error (HTTP {status}): {detail}", OUTAGE_COOLDOWN_SECONDS
            ), 0.5 * 2**attempt
        # Other 4xx, e.g. 400 for audio it cannot read: this request only.
        return self._error(f"request refused (HTTP {status}): {detail}"), None

    def _error(self, message: str, cooldown: float | None = None) -> TranscriptionError:
        safe = message.replace(self._api_key, "[GROQ_API_KEY]")
        return TranscriptionError(safe, engine=self.name, cooldown_seconds=cooldown)


def _error_message(response: httpx.Response) -> str:
    try:
        return str(response.json()["error"]["message"])
    except (ValueError, KeyError, TypeError):
        return response.text[:200] or response.reason_phrase


def _retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after", "").strip().removesuffix("s")
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 else None
