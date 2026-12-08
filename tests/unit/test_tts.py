import asyncio
import io

import aiohttp
import av
import edge_tts
import numpy as np
import pytest

from app.core.config import Settings
from app.core.service import OUTAGE_COOLDOWN_SECONDS
from app.tts import edge, factory
from app.tts.base import Speech, SpeechError
from app.tts.edge import EdgeVoice, decode_mp3
from app.tts.factory import FallbackVoice, build_voice
from app.tts.piper import PiperVoice, voice_path, voice_repo_path

VOICE = "en-IN-NeerjaNeural"


# --- Speech ------------------------------------------------------------------


def test_speech_seconds_is_samples_over_rate():
    speech = Speech(np.zeros(24_000, dtype=np.float32), 24_000, "edge", 0.1)
    assert speech.seconds == pytest.approx(1.0)
    speech = Speech(np.zeros(11_025, dtype=np.float32), 22_050, "piper", 0.1)
    assert speech.seconds == pytest.approx(0.5)


# --- EdgeVoice ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("voice", "rate"),
    [("bogus", "+0%"), ("", "+0%"), (VOICE, "fast"), (VOICE, "+10"), (VOICE, "10%")],
)
def test_edge_rejects_malformed_voice_or_rate_at_construction(voice, rate):
    with pytest.raises(ValueError, match="TTS_EDGE_VOICE or TTS_EDGE_RATE"):
        EdgeVoice(voice, rate=rate)


def test_edge_accepts_valid_voice_and_rate():
    voice = EdgeVoice(VOICE, rate="-10%", timeout_seconds=3.0)
    assert voice.name == "edge"
    assert (voice.voice, voice.rate, voice.timeout_seconds) == (VOICE, "-10%", 3.0)


def fake_fetch(monkeypatch, outcome):
    """Replace the network call. `outcome` is bytes to return, an exception to
    raise, or a coroutine function to await. Records each text requested."""
    texts: list[str] = []

    async def _fetch(self, text):
        texts.append(text)
        if isinstance(outcome, BaseException):
            raise outcome
        if callable(outcome):
            return await outcome()
        return outcome

    monkeypatch.setattr(EdgeVoice, "_fetch", _fetch)
    return texts


def test_edge_success_decodes_the_fetched_audio(monkeypatch):
    texts = fake_fetch(monkeypatch, b"mp3-bytes")
    decoded: list[bytes] = []

    def fake_decode(data):
        decoded.append(data)
        return np.full(480, 0.25, dtype=np.float32), 24_000

    monkeypatch.setattr(edge, "decode_mp3", fake_decode)
    speech = EdgeVoice(VOICE).synthesize("Hello there.")

    assert texts == ["Hello there."]
    assert decoded == [b"mp3-bytes"]
    assert speech.engine == "edge"
    assert speech.samplerate == 24_000
    assert speech.audio.size == 480
    assert speech.seconds == pytest.approx(0.02)
    assert speech.elapsed_seconds >= 0


@pytest.mark.parametrize(
    "exc",
    [
        aiohttp.ClientConnectionError("dns failed"),
        aiohttp.ClientError("boom"),
        edge_tts.exceptions.ConnectionClosedBeforeAudio("closed early"),
        edge_tts.exceptions.WebSocketError("closed"),
        ConnectionResetError("reset"),
    ],
)
def test_edge_network_failures_become_speech_error_with_outage_cooldown(monkeypatch, exc):
    fake_fetch(monkeypatch, exc)
    with pytest.raises(SpeechError) as caught:
        EdgeVoice(VOICE).synthesize("Hi.")
    assert caught.value.engine == "edge"
    assert caught.value.cooldown_seconds == OUTAGE_COOLDOWN_SECONDS == 30.0
    assert type(exc).__name__ in str(caught.value)
    assert caught.value.__cause__ is exc


def test_edge_timeout_becomes_speech_error_with_outage_cooldown(monkeypatch):
    async def slow():
        await asyncio.sleep(5)
        return b"too late"

    fake_fetch(monkeypatch, slow)
    voice = EdgeVoice(VOICE, timeout_seconds=0.02)
    with pytest.raises(SpeechError, match="no audio within 0.02s") as caught:
        voice.synthesize("Hi.")
    assert caught.value.cooldown_seconds == 30.0


def test_edge_empty_audio_is_a_speech_error(monkeypatch):
    fake_fetch(monkeypatch, b"")
    with pytest.raises(SpeechError, match="no audio") as caught:
        EdgeVoice(VOICE).synthesize("Hi.")
    assert caught.value.engine == "edge"
    assert caught.value.cooldown_seconds == 30.0


def test_edge_undecodable_audio_fails_this_request_only(monkeypatch):
    fake_fetch(monkeypatch, b"this is not an mp3 file at all")
    with pytest.raises(SpeechError, match="could not decode") as caught:
        EdgeVoice(VOICE).synthesize("Hi.")
    assert caught.value.engine == "edge"
    assert caught.value.cooldown_seconds is None


def test_edge_unexpected_errors_are_not_swallowed(monkeypatch):
    fake_fetch(monkeypatch, RuntimeError("programming bug"))
    with pytest.raises(RuntimeError, match="programming bug"):
        EdgeVoice(VOICE).synthesize("Hi.")


# --- decode_mp3 --------------------------------------------------------------


def encode_mp3_tone(seconds: float, samplerate: int, frequency: float = 440.0) -> bytes | None:
    """An in-memory MP3 of a sine tone, or None if this PyAV cannot encode MP3."""
    for codec in ("libmp3lame", "mp3"):
        try:
            buffer = io.BytesIO()
            with av.open(buffer, mode="w", format="mp3") as container:
                stream = container.add_stream(codec, rate=samplerate)
                stream.layout = "mono"
                t = np.arange(int(seconds * samplerate)) / samplerate
                tone = (0.5 * np.sin(2 * np.pi * frequency * t)).astype(np.float32)
                frame_size = stream.codec_context.frame_size or 1152
                for start in range(0, tone.size, frame_size):
                    chunk = tone[start : start + frame_size].reshape(1, -1)
                    frame = av.AudioFrame.from_ndarray(chunk, format="flt", layout="mono")
                    frame.sample_rate = samplerate
                    frame.pts = start
                    for packet in stream.encode(frame):
                        container.mux(packet)
                for packet in stream.encode(None):
                    container.mux(packet)
            data = buffer.getvalue()
            if data:
                return data
        except (av.FFmpegError, ValueError, TypeError, AttributeError):
            continue
    return None


def test_decode_mp3_round_trips_a_tone():
    mp3 = encode_mp3_tone(0.5, 24_000)
    if mp3 is None:
        pytest.skip("this PyAV build cannot encode MP3 in memory")

    audio, samplerate = decode_mp3(mp3)

    assert samplerate == 24_000
    assert audio.dtype == np.float32
    assert audio.ndim == 1
    # MP3 adds encoder padding, so the length is only roughly the original.
    assert 0.45 * 24_000 <= audio.size <= 0.65 * 24_000
    assert np.abs(audio).max() <= 1.0
    # The tone survives: loud and dominated by 440 Hz.
    middle = audio[audio.size // 4 : 3 * audio.size // 4]
    assert np.sqrt(np.mean(middle**2)) > 0.2
    spectrum = np.abs(np.fft.rfft(middle))
    peak_hz = np.argmax(spectrum) * samplerate / middle.size
    assert peak_hz == pytest.approx(440, abs=15)


def test_decode_mp3_rejects_garbage_with_ffmpeg_error():
    with pytest.raises(av.FFmpegError):
        decode_mp3(b"\x00" * 64)


# --- Piper -------------------------------------------------------------------


def test_voice_repo_path_follows_the_piper_voices_layout():
    assert voice_repo_path("en_US-lessac-medium") == (
        "en/en_US/lessac/medium/en_US-lessac-medium.onnx"
    )
    assert voice_repo_path("en_GB-alan-low") == "en/en_GB/alan/low/en_GB-alan-low.onnx"


@pytest.mark.parametrize("bad", ["lessac", "en_US-lessac", "en_US-lessac-medium-extra", ""])
def test_voice_repo_path_rejects_malformed_names(bad):
    with pytest.raises(ValueError, match="TTS_PIPER_VOICE"):
        voice_repo_path(bad)


def test_voice_path_is_under_models_dir_piper(tmp_path):
    assert voice_path(tmp_path, "en_US-lessac-medium") == (
        tmp_path / "piper" / "en" / "en_US" / "lessac" / "medium" / "en_US-lessac-medium.onnx"
    )


def test_piper_missing_model_says_how_to_download(tmp_path):
    with pytest.raises(RuntimeError, match="download_models.py"):
        PiperVoice("en_US-lessac-medium", tmp_path)


def test_piper_model_without_its_config_counts_as_missing(tmp_path, monkeypatch):
    onnx = voice_path(tmp_path, "en_US-lessac-medium")
    onnx.parent.mkdir(parents=True)
    onnx.write_bytes(b"not a real model")
    loads: list = []
    monkeypatch.setattr("app.tts.piper._PiperModel.load", lambda path: loads.append(path))
    with pytest.raises(RuntimeError, match="download_models.py"):
        PiperVoice("en_US-lessac-medium", tmp_path)
    assert loads == []  # never tried to load a half-downloaded voice


def test_piper_malformed_voice_name_is_a_value_error(tmp_path):
    with pytest.raises(ValueError, match="TTS_PIPER_VOICE"):
        PiperVoice("lessac", tmp_path)


# --- FallbackVoice -----------------------------------------------------------


class FakeVoice:
    def __init__(self, name, *outcomes):
        self.name = name
        self.outcomes = list(outcomes)  # a SpeechError to raise, else success
        self.texts: list[str] = []

    def synthesize(self, text):
        self.texts.append(text)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return Speech(np.zeros(10, dtype=np.float32), 22_050, self.name, 0.0)


def test_fallback_voice_uses_first_voice_when_it_works():
    first, second = FakeVoice("edge", "ok"), FakeVoice("piper")
    voice = FallbackVoice([first, second])
    assert voice.name == "edge+piper"
    assert voice.voices == [first, second]
    assert voice.synthesize("Hello.").engine == "edge"
    assert second.texts == []


def test_fallback_voice_falls_back_on_speech_error():
    first = FakeVoice("edge", SpeechError("offline", engine="edge", cooldown_seconds=30.0))
    second = FakeVoice("piper", "ok")
    speech = FallbackVoice([first, second]).synthesize("Hello.")
    assert speech.engine == "piper"
    assert first.texts == second.texts == ["Hello."]


def test_fallback_voice_skips_cooling_down_voice_next_time():
    first = FakeVoice("edge", SpeechError("offline", engine="edge", cooldown_seconds=30.0))
    second = FakeVoice("piper", "ok", "ok")
    voice = FallbackVoice([first, second])
    voice.synthesize("One.")
    assert voice.synthesize("Two.").engine == "piper"
    assert first.texts == ["One."]


def test_fallback_voice_raises_when_every_voice_fails():
    first = FakeVoice("edge", SpeechError("offline", engine="edge"))
    second = FakeVoice("piper", SpeechError("espeak broke", engine="piper"))
    with pytest.raises(SpeechError, match="edge: offline; piper: espeak broke"):
        FallbackVoice([first, second]).synthesize("Hi.")


def test_fallback_voice_does_not_hide_other_errors():
    first = FakeVoice("edge", KeyError("bug"))
    second = FakeVoice("piper", "ok")
    with pytest.raises(KeyError):
        FallbackVoice([first, second]).synthesize("Hi.")
    assert second.texts == []


# --- build_voice -------------------------------------------------------------


def settings(tmp_path, **overrides) -> Settings:
    return Settings(_env_file=None, models_dir=tmp_path, **overrides)


def test_build_voice_edge_only_when_piper_is_not_downloaded(tmp_path):
    voice = build_voice(settings(tmp_path, tts_provider="edge", tts_edge_rate="+5%"))
    assert isinstance(voice, EdgeVoice)
    assert voice.voice == "en-IN-NeerjaNeural"
    assert voice.rate == "+5%"
    assert voice.timeout_seconds == 8.0


def test_build_voice_piper_provider_with_missing_model_raises(tmp_path):
    with pytest.raises(RuntimeError, match="download_models.py"):
        build_voice(settings(tmp_path, tts_provider="piper"))


def test_build_voice_without_fallback_never_tries_piper(tmp_path, monkeypatch):
    attempts: list = []
    monkeypatch.setattr(factory, "build_piper", lambda s: attempts.append(s))
    voice = build_voice(settings(tmp_path, tts_provider="edge", tts_fallback=False))
    assert isinstance(voice, EdgeVoice)
    assert attempts == []


def test_build_voice_edge_with_piper_fallback_makes_a_chain(tmp_path, monkeypatch):
    piper = FakeVoice("piper")
    monkeypatch.setattr(factory, "build_piper", lambda s: piper)
    voice = build_voice(settings(tmp_path, tts_provider="edge"))
    assert isinstance(voice, FallbackVoice)
    assert voice.name == "edge+piper"
    assert isinstance(voice.voices[0], EdgeVoice)
    assert voice.voices[1] is piper


def test_build_voice_piper_provider_uses_piper_alone(tmp_path, monkeypatch):
    piper = FakeVoice("piper")
    edges: list = []
    monkeypatch.setattr(factory, "build_piper", lambda s: piper)
    monkeypatch.setattr(factory, "build_edge", lambda s: edges.append(s))
    assert build_voice(settings(tmp_path, tts_provider="piper")) is piper
    assert edges == []


def test_build_voice_passes_piper_settings(tmp_path, monkeypatch):
    seen: list[tuple] = []

    class FakePiper:
        name = "piper"

        def __init__(self, voice, models_dir):
            seen.append((voice, models_dir))

    monkeypatch.setattr(factory, "PiperVoice", FakePiper)
    build_voice(settings(tmp_path, tts_provider="piper", tts_piper_voice="en_GB-alan-low"))
    assert seen == [("en_GB-alan-low", tmp_path)]


def test_edge_no_audio_for_one_text_fails_only_that_sentence(monkeypatch):
    voice = EdgeVoice("en-IN-NeerjaNeural")

    async def no_audio(text):
        raise edge_tts.exceptions.NoAudioReceived("cannot say this")

    monkeypatch.setattr(voice, "_fetch", no_audio)
    with pytest.raises(SpeechError) as caught:
        voice.synthesize("---.")
    assert caught.value.cooldown_seconds is None  # Edge is not benched


def test_edge_dns_lookups_run_on_daemon_threads(monkeypatch):
    # aiohttp resolves the host on the loop's default executor; ordinary executor
    # threads are joined at exit, so a dead DNS server would hang Ctrl+C.
    import threading

    async def lookup_thread():
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, threading.current_thread)

    seen = {}

    async def _fetch(self, text):
        seen["thread"] = await lookup_thread()
        return b"mp3"

    monkeypatch.setattr(EdgeVoice, "_fetch", _fetch)
    monkeypatch.setattr(edge, "decode_mp3", lambda data: (np.zeros(10, np.float32), 24_000))
    EdgeVoice(VOICE).synthesize("Hi.")
    assert seen["thread"].daemon
