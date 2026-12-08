"""Text-to-speech with Microsoft Edge's online neural voices: free, no API key.

Natural Indian-English voices (en-IN-NeerjaNeural, en-IN-PrabhatNeural), about
0.5 s to synthesize a sentence. Needs the internet; Piper is the offline fallback.
"""

import asyncio
import io
import ssl
import time

import aiohttp
import av
import edge_tts
import numpy as np
import truststore

from app.core.service import OUTAGE_COOLDOWN_SECONDS
from app.core.threads import DaemonThreads
from app.tts.base import Speech, SpeechError


class EdgeVoice:
    name = "edge"

    def __init__(self, voice: str, rate: str = "+0%", timeout_seconds: float = 8.0) -> None:
        # Fail at startup, not mid-conversation, if the voice or rate is malformed.
        try:
            edge_tts.Communicate("check", voice, rate=rate)
        except ValueError as exc:
            raise ValueError(f"bad TTS_EDGE_VOICE or TTS_EDGE_RATE: {exc}") from exc
        self.voice = voice
        self.rate = rate
        self.timeout_seconds = timeout_seconds

    def synthesize(self, text: str) -> Speech:
        start = time.perf_counter()
        try:
            # Called from a worker thread, which has no event loop of its own.
            mp3 = asyncio.run(self._fetch_in_time(text))
        except TimeoutError as exc:
            raise self._error(f"no audio within {self.timeout_seconds}s") from exc
        except edge_tts.exceptions.NoAudioReceived as exc:
            if isinstance(exc, edge_tts.exceptions.ConnectionClosedBeforeAudio):
                raise self._error(f"{type(exc).__name__}: {exc}") from exc
            # The service is up but could not say this text: fail this sentence
            # only, without benching Edge for every sentence after it.
            raise SpeechError(f"no audio for this text: {exc}", engine=self.name) from exc
        except (aiohttp.ClientError, edge_tts.exceptions.EdgeTTSException, OSError) as exc:
            raise self._error(f"{type(exc).__name__}: {exc}") from exc
        if not mp3:
            raise self._error("the service sent no audio")

        try:
            audio, samplerate = decode_mp3(mp3)
        except (av.FFmpegError, ValueError) as exc:
            raise SpeechError(f"could not decode the audio: {exc}", engine=self.name) from exc
        return Speech(audio, samplerate, self.name, time.perf_counter() - start)

    async def _fetch_in_time(self, text: str) -> bytes:
        # aiohttp looks up the host on the loop's default executor, whose threads
        # Python waits for at exit: with a dead DNS server, Ctrl+C would hang.
        asyncio.get_running_loop().set_default_executor(DaemonThreads("edge-dns"))
        return await asyncio.wait_for(self._fetch(text), self.timeout_seconds)

    async def _fetch(self, text: str) -> bytes:
        # Verify HTTPS against the Windows certificate store (corporate TLS inspection).
        ssl_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        async with aiohttp.TCPConnector(ssl=ssl_context) as connector:
            communicate = edge_tts.Communicate(
                text,
                self.voice,
                rate=self.rate,
                connector=connector,
                max_retries=0,  # the fallback chain decides what happens next
            )
            chunks = [
                chunk["data"] async for chunk in communicate.stream() if chunk["type"] == "audio"
            ]
        return b"".join(chunks)

    def _error(self, message: str) -> SpeechError:
        return SpeechError(message, engine=self.name, cooldown_seconds=OUTAGE_COOLDOWN_SECONDS)


def decode_mp3(data: bytes) -> tuple[np.ndarray, int]:
    """MP3 bytes to mono float32 samples and their sample rate."""
    with av.open(io.BytesIO(data), format="mp3") as container:
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="flt", layout="mono")
        pieces = [
            out.to_ndarray().reshape(-1)
            for frame in container.decode(stream)
            for out in resampler.resample(frame)
        ]
        pieces += [out.to_ndarray().reshape(-1) for out in resampler.resample(None)]
        samplerate = stream.rate
    if not pieces:
        raise ValueError("no audio frames")
    return np.concatenate(pieces).astype(np.float32), int(samplerate)
