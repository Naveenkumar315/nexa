import io
import math
import wave

import httpx
import numpy as np
import pytest

from app.core.service import RATE_LIMIT_COOLDOWN_SECONDS
from app.stt.base import TranscriptionError
from app.stt.groq_whisper import API_URL, GroqWhisper

AUDIO = np.zeros(16_000, dtype=np.int16)  # one second


class FakeGroq:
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


def ok(text="Open Chrome."):
    return httpx.Response(200, json={"text": text})


def failure(status, message="nope", headers=None):
    return httpx.Response(status, json={"error": {"message": message}}, headers=headers)


def make(fake: FakeGroq, **options) -> tuple[GroqWhisper, list[float]]:
    sleeps: list[float] = []
    engine = GroqWhisper(
        "gsk_test_key",
        transport=httpx.MockTransport(fake),
        sleep=sleeps.append,
        **options,
    )
    return engine, sleeps


def form_fields(request: httpx.Request) -> dict[str, str]:
    body = request.read().decode("latin-1")
    fields = {}
    for part in body.split("--" + request.headers["content-type"].split("boundary=")[1]):
        if 'name="' in part and "filename=" not in part:
            name = part.split('name="')[1].split('"')[0]
            fields[name] = part.split("\r\n\r\n", 1)[1].rstrip("\r\n")
    return fields


def test_sends_wav_with_model_language_and_prompt():
    fake = FakeGroq(ok())
    engine, _ = make(fake, prompt="Arya, Tyrion", language="en")
    t = engine.transcribe(AUDIO)

    assert t.text == "Open Chrome."
    assert t.engine == "groq"
    assert t.audio_seconds == pytest.approx(1.0)
    request = fake.requests[0]
    assert str(request.url) == API_URL
    assert request.headers["authorization"] == "Bearer gsk_test_key"
    fields = form_fields(request)
    assert fields["model"] == "whisper-large-v3"
    assert fields["language"] == "en"
    assert fields["prompt"] == "Arya, Tyrion"
    assert fields["temperature"] == "0"
    assert b'filename="command.wav"' in request.content
    # the upload is a real 16 kHz mono WAV
    wav_bytes = request.content.split(b"\r\n\r\n", 1)[1]
    with wave.open(io.BytesIO(wav_bytes[wav_bytes.index(b"RIFF") :])) as wav:
        assert wav.getframerate() == 16_000
        assert wav.getnchannels() == 1


def test_blank_language_and_prompt_are_left_out():
    fake = FakeGroq(ok())
    engine, _ = make(fake, prompt="", language="")
    engine.transcribe(AUDIO)
    fields = form_fields(fake.requests[0])
    assert "language" not in fields
    assert "prompt" not in fields


def test_bad_key_disables_engine_for_the_session_without_retrying():
    fake = FakeGroq(failure(401, "Invalid API Key"))
    engine, sleeps = make(fake)
    with pytest.raises(TranscriptionError, match="GROQ_API_KEY") as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds == math.inf
    assert caught.value.engine == "groq"
    assert "gsk_test_key" not in str(caught.value)
    assert len(fake.requests) == 1
    assert sleeps == []


def test_unknown_model_disables_engine():
    engine, _ = make(FakeGroq(failure(404, "model does not exist")))
    with pytest.raises(TranscriptionError, match="STT_GROQ_MODEL") as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds == math.inf


def test_server_error_is_retried_then_succeeds():
    fake = FakeGroq(failure(503), ok("Set a timer"))
    engine, sleeps = make(fake, max_retries=1)
    assert engine.transcribe(AUDIO).text == "Set a timer"
    assert len(fake.requests) == 2
    assert sleeps == [0.5]


def test_server_error_gives_up_after_max_retries():
    fake = FakeGroq(failure(500), failure(502))
    engine, _ = make(fake, max_retries=1)
    with pytest.raises(TranscriptionError, match="HTTP 502") as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds == 30.0
    assert len(fake.requests) == 2


def test_short_rate_limit_wait_is_retried():
    fake = FakeGroq(failure(429, headers={"retry-after": "1"}), ok())
    engine, sleeps = make(fake, max_wait_seconds=2.0)
    assert engine.transcribe(AUDIO).text == "Open Chrome."
    assert sleeps == [1.0]


def test_long_rate_limit_falls_back_at_once_and_cools_down_that_long():
    fake = FakeGroq(failure(429, headers={"retry-after": "45"}))
    engine, sleeps = make(fake, max_wait_seconds=2.0)
    with pytest.raises(TranscriptionError, match="rate limited") as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds == 45.0
    assert sleeps == []


def test_rate_limit_without_retry_after_is_not_retried_and_uses_default_cooldown():
    fake = FakeGroq(failure(429), ok())
    engine, sleeps = make(fake, max_retries=1)
    with pytest.raises(TranscriptionError) as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds == RATE_LIMIT_COOLDOWN_SECONDS
    assert len(fake.requests) == 1
    assert sleeps == []


def test_timeout_is_not_retried():
    fake = FakeGroq(httpx.ReadTimeout("slow"), ok())
    engine, sleeps = make(fake, max_retries=3)
    with pytest.raises(TranscriptionError, match="no reply") as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds == 30.0
    assert len(fake.requests) == 1
    assert sleeps == []


def test_connection_error_is_retried():
    fake = FakeGroq(httpx.ConnectError("dns failed"), ok())
    engine, sleeps = make(fake, max_retries=1)
    assert engine.transcribe(AUDIO).text == "Open Chrome."
    assert sleeps == [0.5]


def test_bad_request_fails_only_this_request():
    engine, _ = make(FakeGroq(failure(400, "audio too short")))
    with pytest.raises(TranscriptionError, match="audio too short") as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds is None


def test_malformed_reply_is_a_transcription_error():
    engine, _ = make(FakeGroq(httpx.Response(200, text="<html>proxy page</html>")))
    with pytest.raises(TranscriptionError, match="unexpected response"):
        engine.transcribe(AUDIO)


def test_undecodable_reply_is_a_transcription_error():
    # e.g. a proxy sends "Content-Encoding: gzip" with a body that is not gzip
    bad = httpx.Response(
        200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"not gzip")
    )
    fake = FakeGroq(bad, ok())
    engine, sleeps = make(fake, max_retries=2)
    with pytest.raises(TranscriptionError, match="unreadable reply") as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds == 30.0
    assert sleeps == []


def test_malformed_request_is_permanent_and_never_shows_the_key():
    fake = FakeGroq(httpx.LocalProtocolError("Illegal header value b'Bearer gsk_test_key'"))
    engine, _ = make(fake)
    with pytest.raises(TranscriptionError) as caught:
        engine.transcribe(AUDIO)
    assert caught.value.cooldown_seconds == math.inf
    assert "gsk_test_key" not in str(caught.value)


def test_key_is_scrubbed_from_any_error_message():
    fake = FakeGroq(httpx.ConnectError("proxy said: Bearer gsk_test_key refused"))
    engine, _ = make(fake, max_retries=0)
    with pytest.raises(TranscriptionError) as caught:
        engine.transcribe(AUDIO)
    assert "gsk_test_key" not in str(caught.value)
    assert "[GROQ_API_KEY]" in str(caught.value)


@pytest.mark.parametrize("key", ["", "gsk_abc ", "gsk_a bc", "gsk_abc\n"])
def test_rejects_empty_or_spaced_key(key):
    with pytest.raises(ValueError, match="GROQ_API_KEY"):
        GroqWhisper(key)


def test_rejects_wrong_sample_rate():
    engine, _ = make(FakeGroq())
    with pytest.raises(ValueError):
        engine.transcribe(AUDIO, samplerate=44_100)
