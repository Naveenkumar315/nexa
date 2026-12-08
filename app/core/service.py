"""What every cloud engine shares: its error type and a careful HTTPS client.

Speech-to-text, the LLM and text-to-speech all call free-tier APIs that can be slow,
rate-limited or down. Each failure becomes a ServiceError carrying a cooldown, so a
fallback chain (app.core.fallback) knows how long to leave that engine alone.

Retry policy, tuned for a voice assistant where every second is a second of silence:
- server errors (5xx) and dropped connections: retry quickly, `max_retries` times
- rate limit (429): retry only if the Retry-After is no longer than `max_wait_seconds`
- timeout or an unreadable reply: no retry; falling back now beats waiting again
- rejected key (401/403), unknown or retired model: give up for the whole session
"""

import math
import ssl
import time
from collections.abc import Callable

import httpx
import truststore

from app.core.logging import get_logger

log = get_logger(__name__)

# A cooldown meaning "do not try this engine again this session".
FOREVER = math.inf

OUTAGE_COOLDOWN_SECONDS = 30.0  # skip an engine this long after a timeout or outage
RATE_LIMIT_COOLDOWN_SECONDS = 60.0  # ...or after a rate limit with no Retry-After

# Error codes in a 4xx body that mean the configured model will never work.
_DEAD_MODEL_CODES = ("model_not_found", "model_decommissioned")


class ServiceError(Exception):
    """An engine failed, so a fallback engine should take over.

    `cooldown_seconds` tells the fallback how long to leave this engine alone:
    None if only this request failed, a number for a rate limit or an outage,
    FOREVER for something that will not fix itself, such as a rejected API key.
    `code` is the API's machine-readable error code, when it sent one.
    """

    def __init__(
        self,
        message: str,
        *,
        engine: str,
        cooldown_seconds: float | None = None,
        code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.engine = engine
        self.cooldown_seconds = cooldown_seconds
        self.code = code


def check_api_key(key: str, setting: str) -> str:
    """Refuse a key that would make an invalid HTTP header (and leak into errors)."""
    if not key or any(c.isspace() or not c.isprintable() for c in key):
        raise ValueError(f"{setting} is empty or contains spaces; check .env")
    return key


class ApiClient:
    """An HTTPS client for one JSON API, with the retry policy above.

    Every failure is raised as `error_type` (a ServiceError subclass), and the API
    key is scrubbed from every error message.
    """

    def __init__(
        self,
        *,
        engine: str,
        error_type: type[ServiceError],
        api_key: str,
        key_setting: str,
        model: str,
        model_setting: str,
        timeout_seconds: float,
        max_retries: int,
        max_wait_seconds: float,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.engine = engine
        self.error_type = error_type
        self._api_key = check_api_key(api_key, key_setting)
        self.key_setting = key_setting
        self.model = model
        self.model_setting = model_setting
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

    def post(self, url: str, **kwargs) -> httpx.Response:
        """POST with retries. Returns a 2xx response or raises `error_type`."""
        attempt = 0
        while True:
            wait: float | None
            try:
                response = self._client.post(url, **kwargs)
            except httpx.TimeoutException as exc:
                raise self.error(
                    f"no reply within {self.timeout_seconds}s", OUTAGE_COOLDOWN_SECONDS
                ) from exc
            except httpx.LocalProtocolError as exc:
                # The request itself is malformed (e.g. a bad header): no retry helps.
                # Its message can quote the Authorization header, so do not echo it.
                raise self.error(
                    f"could not build the request; check {self.key_setting}", FOREVER
                ) from exc
            except httpx.TransportError as exc:
                error = self.error(f"network error: {exc}", OUTAGE_COOLDOWN_SECONDS)
                wait = 0.5 * 2**attempt
            except httpx.HTTPError as exc:
                # Any other httpx failure, e.g. a body that does not decode, as a
                # TLS-inspecting proxy can produce.
                raise self.error(f"unreadable reply: {exc}", OUTAGE_COOLDOWN_SECONDS) from exc
            else:
                if response.is_success:
                    return response
                error, wait = self._classify(response, attempt)

            if wait is None or attempt >= self.max_retries or wait > self.max_wait_seconds:
                raise error
            attempt += 1
            log.warning(
                "api.retry",
                engine=self.engine,
                attempt=attempt,
                wait=round(wait, 2),
                reason=str(error),
            )
            self._sleep(wait)

    def error(
        self, message: str, cooldown: float | None = None, code: str | None = None
    ) -> ServiceError:
        """An `error_type` for this engine, with the API key scrubbed out."""
        safe = message.replace(self._api_key, f"[{self.key_setting}]")
        return self.error_type(safe, engine=self.engine, cooldown_seconds=cooldown, code=code)

    def close(self) -> None:
        self._client.close()

    def _classify(
        self, response: httpx.Response, attempt: int
    ) -> tuple[ServiceError, float | None]:
        """The error for a failed response, and how long to wait before retrying it
        (None: do not retry)."""
        status = response.status_code
        detail, code = error_details(response)

        if status in (401, 403):
            return self.error(
                f"{self.engine} rejected the API key (HTTP {status}). "
                f"Check {self.key_setting} in .env",
                FOREVER,
                code,
            ), None
        if status == 404 or code in _DEAD_MODEL_CODES:
            return self.error(
                f"model '{self.model}' not available (HTTP {status}): {detail}. "
                f"Check {self.model_setting}",
                FOREVER,
                code,
            ), None
        if status == 429:
            retry_after = retry_after_seconds(response)
            return self.error(
                f"rate limited (HTTP 429): {detail}",
                retry_after if retry_after is not None else RATE_LIMIT_COOLDOWN_SECONDS,
                code,
            ), retry_after
        if status >= 500:
            return self.error(
                f"{self.engine} server error (HTTP {status}): {detail}",
                OUTAGE_COOLDOWN_SECONDS,
                code,
            ), 0.5 * 2**attempt
        # Other 4xx, e.g. 400 for input it cannot handle: this request only.
        return self.error(f"request refused (HTTP {status}): {detail}", None, code), None


def error_details(response: httpx.Response) -> tuple[str, str | None]:
    """The human message and the machine code from an error body.

    Handles the OpenAI-style {"error": {...}} and Gemini's [{"error": {...}}].
    """
    try:
        body = response.json()
        if isinstance(body, list):
            body = body[0]
        error = body["error"]
        code = error.get("code")
        return str(error["message"]), str(code) if code is not None else None
    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
        return response.text[:200] or response.reason_phrase, None


def retry_after_seconds(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after", "").strip().removesuffix("s")
    try:
        seconds = float(value)
    except ValueError:
        return None
    return seconds if seconds >= 0 and math.isfinite(seconds) else None
