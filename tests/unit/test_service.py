import math

import httpx
import pytest

from app.core.service import (
    FOREVER,
    OUTAGE_COOLDOWN_SECONDS,
    RATE_LIMIT_COOLDOWN_SECONDS,
    ApiClient,
    ServiceError,
    check_api_key,
    error_details,
    retry_after_seconds,
)

URL = "https://api.example.test/v1/thing"
KEY = "sk_test_key"


class FakeError(ServiceError):
    pass


class FakeApi:
    """Replays a list of responses (or exceptions) and records each request."""

    def __init__(self, *replies):
        self.replies = list(replies)
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def ok():
    return httpx.Response(200, json={"ok": True})


def failure(status, message="nope", code=None, headers=None):
    error: dict = {"message": message}
    if code is not None:
        error["code"] = code
    return httpx.Response(status, json={"error": error}, headers=headers)


def make(fake: FakeApi, **options) -> tuple[ApiClient, list[float]]:
    sleeps: list[float] = []
    defaults = {
        "engine": "groq",
        "error_type": FakeError,
        "api_key": KEY,
        "key_setting": "GROQ_API_KEY",
        "model": "some-model",
        "model_setting": "LLM_GROQ_MODEL",
        "timeout_seconds": 5.0,
        "max_retries": 1,
        "max_wait_seconds": 2.0,
    }
    defaults.update(options)
    client = ApiClient(transport=httpx.MockTransport(fake), sleep=sleeps.append, **defaults)
    return client, sleeps


def response(status=400, **kwargs) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", URL), **kwargs)


# --- ServiceError and check_api_key --------------------------------------------------


def test_service_error_carries_engine_cooldown_and_code():
    error = ServiceError("broke", engine="groq", cooldown_seconds=30.0, code="x")
    assert str(error) == "broke"
    assert (error.engine, error.cooldown_seconds, error.code) == ("groq", 30.0, "x")
    plain = ServiceError("broke", engine="groq")
    assert plain.cooldown_seconds is None
    assert plain.code is None


def test_check_api_key_accepts_a_clean_key():
    assert check_api_key("gsk_abc123", "GROQ_API_KEY") == "gsk_abc123"


@pytest.mark.parametrize("key", ["", " gsk", "gsk abc", "gsk\t", "gsk\n", "gsk\x00x"])
def test_check_api_key_rejects_empty_spaced_or_unprintable(key):
    with pytest.raises(ValueError, match="GEMINI_API_KEY") as caught:
        check_api_key(key, "GEMINI_API_KEY")
    if key.strip():
        assert key not in str(caught.value)


# --- error_details -------------------------------------------------------------------


def test_error_details_openai_style():
    body = {"error": {"message": "Bad thing", "code": "tool_use_failed", "type": "x"}}
    assert error_details(response(json=body)) == ("Bad thing", "tool_use_failed")


def test_error_details_gemini_list_style():
    body = [{"error": {"code": 429, "message": "Quota exceeded", "status": "EXHAUSTED"}}]
    assert error_details(response(429, json=body)) == ("Quota exceeded", "429")


def test_error_details_without_code():
    assert error_details(response(json={"error": {"message": "nope"}})) == ("nope", None)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"text": "upstream connect error"},
        {"json": {"detail": "no error key"}},
        {"json": []},
        {"json": {"error": "just a string"}},
        {"json": {"error": {"code": "x"}}},
    ],
    ids=["text", "no-error-key", "empty-list", "string-error", "no-message"],
)
def test_error_details_falls_back_to_raw_text(kwargs):
    r = response(502, **kwargs)
    assert error_details(r) == (r.text[:200], None)


def test_error_details_truncates_long_text():
    message, code = error_details(response(text="x" * 1000))
    assert message == "x" * 200
    assert code is None


def test_error_details_empty_body_uses_reason_phrase():
    assert error_details(response(503)) == ("Service Unavailable", None)


# --- retry_after_seconds -------------------------------------------------------------


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("5", 5.0),
        ("0", 0.0),
        ("1.5", 1.5),
        (" 7 ", 7.0),
        ("3s", 3.0),
        ("inf", None),
        ("Infinity", None),
        ("nan", None),
        ("-1", None),
        ("Wed, 21 Oct 2026 07:28:00 GMT", None),
        ("", None),
    ],
)
def test_retry_after_seconds(header, expected):
    assert retry_after_seconds(response(429, headers={"retry-after": header})) == expected


def test_retry_after_missing_is_none():
    assert retry_after_seconds(response(429)) is None


# --- ApiClient.post ------------------------------------------------------------------


def test_success_returns_the_response_and_sends_bearer_key():
    fake = FakeApi(ok())
    client, sleeps = make(fake)
    r = client.post(URL, json={"a": 1})
    assert r.json() == {"ok": True}
    assert fake.requests[0].headers["authorization"] == f"Bearer {KEY}"
    assert fake.requests[0].content == b'{"a":1}'
    assert sleeps == []


@pytest.mark.parametrize("status", [401, 403])
def test_rejected_key_is_forever_and_names_the_setting(status):
    fake = FakeApi(failure(status), ok())
    client, sleeps = make(fake, max_retries=3)
    with pytest.raises(FakeError, match=f"HTTP {status}.*GROQ_API_KEY") as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds == FOREVER
    assert caught.value.engine == "groq"
    assert len(fake.requests) == 1
    assert sleeps == []


@pytest.mark.parametrize(
    ("status", "code"),
    [(404, None), (400, "model_not_found"), (400, "model_decommissioned")],
)
def test_dead_model_is_forever_and_names_model_and_setting(status, code):
    fake = FakeApi(failure(status, "gone", code=code), ok())
    client, _ = make(fake, max_retries=3)
    with pytest.raises(FakeError, match="LLM_GROQ_MODEL") as caught:
        client.post(URL)
    assert "'some-model'" in str(caught.value)
    assert caught.value.cooldown_seconds == math.inf
    assert caught.value.code == code
    assert len(fake.requests) == 1


def test_other_4xx_fails_only_this_request_and_keeps_the_code():
    fake = FakeApi(failure(422, "bad input", code="invalid_value"), ok())
    client, sleeps = make(fake, max_retries=3)
    with pytest.raises(FakeError, match=r"request refused \(HTTP 422\): bad input") as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds is None
    assert caught.value.code == "invalid_value"
    assert len(fake.requests) == 1
    assert sleeps == []


def test_server_errors_back_off_exponentially_up_to_max_retries():
    fake = FakeApi(failure(500), failure(502), failure(503))
    client, sleeps = make(fake, max_retries=2)
    with pytest.raises(FakeError, match="HTTP 503") as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds == OUTAGE_COOLDOWN_SECONDS
    assert len(fake.requests) == 3
    assert sleeps == [0.5, 1.0]


def test_server_error_backoff_longer_than_max_wait_is_not_taken():
    fake = FakeApi(failure(500), failure(500), ok())
    client, sleeps = make(fake, max_retries=5, max_wait_seconds=0.6)
    with pytest.raises(FakeError):
        client.post(URL)
    assert sleeps == [0.5]  # the next wait (1.0s) is longer than 0.6s
    assert len(fake.requests) == 2


def test_zero_retries_means_one_attempt():
    fake = FakeApi(failure(500), ok())
    client, sleeps = make(fake, max_retries=0)
    with pytest.raises(FakeError):
        client.post(URL)
    assert len(fake.requests) == 1
    assert sleeps == []


def test_short_rate_limit_is_waited_out():
    fake = FakeApi(failure(429, headers={"retry-after": "1.5"}), ok())
    client, sleeps = make(fake, max_wait_seconds=2.0)
    assert client.post(URL).status_code == 200
    assert sleeps == [1.5]


def test_long_rate_limit_cools_down_that_long_without_waiting():
    fake = FakeApi(failure(429, "slow down", headers={"retry-after": "45"}))
    client, sleeps = make(fake)
    with pytest.raises(FakeError, match="rate limited") as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds == 45.0
    assert sleeps == []


@pytest.mark.parametrize("header", [None, "inf", "nan", "soon"])
def test_rate_limit_without_usable_retry_after_uses_default_cooldown(header):
    headers = {"retry-after": header} if header else None
    fake = FakeApi(failure(429, headers=headers), ok())
    client, sleeps = make(fake, max_retries=3, max_wait_seconds=1e9)
    with pytest.raises(FakeError) as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds == RATE_LIMIT_COOLDOWN_SECONDS
    assert len(fake.requests) == 1
    assert sleeps == []


def test_timeout_is_not_retried():
    fake = FakeApi(httpx.ConnectTimeout("slow"), ok())
    client, sleeps = make(fake, max_retries=3)
    with pytest.raises(FakeError, match=r"no reply within 5.0s") as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds == OUTAGE_COOLDOWN_SECONDS
    assert len(fake.requests) == 1
    assert sleeps == []


def test_connection_error_is_retried_then_succeeds():
    fake = FakeApi(httpx.ConnectError("dns failed"), ok())
    client, sleeps = make(fake)
    assert client.post(URL).status_code == 200
    assert sleeps == [0.5]


def test_connection_error_gives_up_after_retries():
    fake = FakeApi(httpx.ConnectError("dns failed"), httpx.ReadError("reset"))
    client, _ = make(fake, max_retries=1)
    with pytest.raises(FakeError, match="network error: reset") as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds == OUTAGE_COOLDOWN_SECONDS


def test_malformed_request_is_forever_and_hides_the_key():
    fake = FakeApi(httpx.LocalProtocolError(f"Illegal header value b'Bearer {KEY}'"))
    client, _ = make(fake)
    with pytest.raises(FakeError, match="GROQ_API_KEY") as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds == FOREVER
    assert KEY not in str(caught.value)


def test_undecodable_reply_is_an_outage_without_retry():
    bad = httpx.Response(
        200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"not gzip")
    )
    fake = FakeApi(bad, ok())
    client, sleeps = make(fake, max_retries=2)
    with pytest.raises(FakeError, match="unreadable reply") as caught:
        client.post(URL)
    assert caught.value.cooldown_seconds == OUTAGE_COOLDOWN_SECONDS
    assert sleeps == []


def test_key_is_scrubbed_from_error_bodies_and_exceptions():
    fake = FakeApi(
        failure(400, f"you sent {KEY}"),
        httpx.ConnectError(f"proxy refused Bearer {KEY}"),
    )
    client, _ = make(fake, max_retries=0)
    with pytest.raises(FakeError) as first:
        client.post(URL)
    with pytest.raises(FakeError) as second:
        client.post(URL)
    for caught in (first, second):
        assert KEY not in str(caught.value)
        assert "[GROQ_API_KEY]" in str(caught.value)


def test_error_builds_the_configured_type():
    client, _ = make(FakeApi(), engine="gemini", key_setting="GEMINI_API_KEY")
    error = client.error(f"saw {KEY}", 12.0, "c")
    assert type(error) is FakeError
    assert str(error) == "saw [GEMINI_API_KEY]"
    assert (error.engine, error.cooldown_seconds, error.code) == ("gemini", 12.0, "c")


def test_constructor_rejects_a_bad_key():
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        make(FakeApi(), api_key="gsk with space")


def test_close_closes_the_client():
    client, _ = make(FakeApi(ok()))
    client.close()
    with pytest.raises(RuntimeError):
        client.post(URL)
