"""Play speech and chimes through one output stream that can be cut off at once.

Clips are queued and played back to back, so sentence 2 can be queued while
sentence 1 is playing. stop() silences everything immediately: that is how saying
"Hey Jarvis" interrupts a long answer.
"""

import threading
import time
from collections import deque
from collections.abc import Callable
from typing import Self

import numpy as np
import sounddevice as sd

from app.core.logging import get_logger

log = get_logger(__name__)

# If queued audio has not finished this long after it should have, the device
# has stalled (e.g. the headset was unplugged): drop it rather than wait forever.
STALL_GRACE_SECONDS = 2.0


def resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Linear-interpolation resampling: plenty for speech and beeps."""
    if source_rate == target_rate or audio.size == 0:
        return audio
    count = max(1, round(audio.size * target_rate / source_rate))
    positions = np.arange(count) * (source_rate / target_rate)
    return np.interp(positions, np.arange(audio.size), audio).astype(np.float32)


class AudioPlayer:
    def __init__(
        self,
        device: int | None = None,
        *,
        blocksize: int = 1024,
        stream_factory: Callable[..., sd.OutputStream] = sd.OutputStream,
        query_devices: Callable[..., dict] = sd.query_devices,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.device = device
        self.blocksize = blocksize
        self.samplerate: int | None = None  # the device's own rate, once opened
        self._stream_factory = stream_factory
        self._query_devices = query_devices
        self._clock = clock

        self._lock = threading.Lock()  # guards the queue; shared with the audio thread
        self._open_lock = threading.Lock()  # one thread opens the stream at a time
        self._chunks: deque[np.ndarray] = deque()
        self._offset = 0  # samples of _chunks[0] already played
        self._latency = 0.0
        self._audible_until = 0.0  # when the last sample handed over leaves the speaker
        self._deadline = 0.0  # when everything queued should have finished
        self._stream: sd.OutputStream | None = None
        self._broken = False

    def play(self, audio: np.ndarray, samplerate: int) -> bool:
        """Queue mono audio after whatever is already playing. Returns False if
        there is no usable output device (the clip is dropped, never raised)."""
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if audio.size == 0:
            return True
        if not self._ensure_stream():
            return False
        audio = np.clip(resample(audio, samplerate, self.samplerate), -1.0, 1.0)
        with self._lock:
            self._chunks.append(audio)
            queued = sum(c.size for c in self._chunks) - self._offset
            self._deadline = (
                self._clock() + queued / self.samplerate + self._latency + STALL_GRACE_SECONDS
            )
        return True

    def stop(self) -> None:
        """Silence now and forget everything queued."""
        with self._lock:
            self._chunks.clear()
            self._offset = 0
            self._audible_until = 0.0

    @property
    def busy(self) -> bool:
        """True while anything queued has not finished playing."""
        with self._lock:
            now = self._clock()
            if self._chunks and now > self._deadline:
                log.warning("player.stalled", dropped_clips=len(self._chunks))
                self._chunks.clear()
                self._offset = 0
                self._broken = True  # reopen the device on the next play()
            return bool(self._chunks) or now < self._audible_until

    def wait(self, timeout: float | None = None) -> bool:
        """Block until playback ends. Returns False on timeout."""
        end = None if timeout is None else self._clock() + timeout
        while self.busy:
            if end is not None and self._clock() >= end:
                return False
            time.sleep(0.02)
        return True

    def close(self) -> None:
        self.stop()
        with self._open_lock:
            self._close_stream()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _ensure_stream(self) -> bool:
        with self._open_lock:
            if self._stream is not None and not self._broken:
                return True
            self._close_stream()
            stream = None
            try:
                info = (
                    self._query_devices(kind="output")
                    if self.device is None
                    else self._query_devices(self.device)
                )
                samplerate = int(info["default_samplerate"])
                stream = self._stream_factory(
                    device=self.device,
                    samplerate=samplerate,
                    channels=1,
                    dtype="float32",
                    blocksize=self.blocksize,
                    callback=self._callback,
                )
                stream.start()
            except (sd.PortAudioError, ValueError, KeyError, TypeError) as exc:
                log.warning("player.unavailable", device=self.device, error=str(exc))
                if stream is not None:  # opened but would not start: release the device
                    try:
                        stream.close()
                    except sd.PortAudioError:
                        pass
                return False
            self.samplerate = samplerate
            self._latency = float(getattr(stream, "latency", 0.0) or 0.0)
            self._stream = stream
            self._broken = False
            log.info("player.opened", device=self.device, samplerate=samplerate)
            return True

    def _close_stream(self) -> None:
        if self._stream is None:
            return
        try:
            self._stream.stop()
            self._stream.close()
        except sd.PortAudioError as exc:
            log.debug("player.close_failed", error=str(exc))
        self._stream = None

    def _callback(self, outdata, frames, time_info, status) -> None:
        # Runs on PortAudio's thread: copy what is queued, never block.
        out = outdata[:, 0]
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                chunk = self._chunks[0]
                take = min(frames - filled, chunk.size - self._offset)
                out[filled : filled + take] = chunk[self._offset : self._offset + take]
                filled += take
                self._offset += take
                if self._offset >= chunk.size:
                    self._chunks.popleft()
                    self._offset = 0
            if filled:
                self._audible_until = (
                    self._clock() + self._latency + filled / (self.samplerate or 1)
                )
        out[filled:] = 0.0
