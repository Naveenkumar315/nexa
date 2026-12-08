import numpy as np
import pytest
import sounddevice as sd

from app.audio import player as player_module
from app.audio.player import STALL_GRACE_SECONDS, AudioPlayer, resample

RATE = 48_000


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class FakeStream:
    def __init__(self, latency=0.0, **kwargs):
        self.kwargs = kwargs
        self.latency = latency
        self.calls: list[str] = []

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")

    def close(self):
        self.calls.append("close")


class StreamFactory:
    """Stands in for sd.OutputStream: records every stream it opens."""

    def __init__(self, latency=0.0, error: Exception | None = None):
        self.latency = latency
        self.error = error
        self.streams: list[FakeStream] = []

    def __call__(self, **kwargs):
        if self.error is not None:
            raise self.error
        stream = FakeStream(self.latency, **kwargs)
        self.streams.append(stream)
        return stream


class FakeLog:
    def __init__(self):
        self.events: list[tuple[str, str]] = []

    def warning(self, event, **_):
        self.events.append(("warning", event))

    def info(self, event, **_):
        self.events.append(("info", event))

    def debug(self, event, **_):
        self.events.append(("debug", event))


class DeviceQuery:
    def __init__(self, rate=48000.0):
        self.rate = rate
        self.calls: list[tuple[tuple, dict]] = []

    def __call__(self, *args, **kwargs):
        self.calls.append((args, kwargs))
        return {"default_samplerate": self.rate}


def make(device=None, latency=0.0, blocksize=4, error=None):
    factory = StreamFactory(latency, error)
    clock = Clock()
    query = DeviceQuery()
    player = AudioPlayer(
        device,
        blocksize=blocksize,
        stream_factory=factory,
        query_devices=query,
        clock=clock,
    )
    return player, factory, clock, query


def pull(player: AudioPlayer, frames: int) -> np.ndarray:
    """Run one audio-thread callback and return what it wrote."""
    outdata = np.zeros((frames, 1), np.float32)
    player._callback(outdata, frames, None, None)
    return outdata[:, 0].copy()


@pytest.fixture
def fake_log(monkeypatch):
    log = FakeLog()
    monkeypatch.setattr(player_module, "log", log)
    return log


# --- resample -------------------------------------------------------------------


def test_resample_same_rate_returns_input_unchanged():
    audio = np.array([0.1, 0.2, 0.3], np.float32)
    assert resample(audio, 24_000, 24_000) is audio


def test_resample_empty_input_returns_empty():
    audio = np.zeros(0, np.float32)
    assert resample(audio, 24_000, 48_000).size == 0


def test_resample_scales_length_and_keeps_float32():
    audio = np.linspace(0, 1, 100, dtype=np.float32)
    up = resample(audio, 24_000, 48_000)
    down = resample(audio, 48_000, 16_000)
    assert up.size == 200
    assert up.dtype == np.float32
    assert down.size == 33  # round(100 / 3)
    # Linear interpolation: the in-between samples sit halfway between neighbours.
    assert up[0] == pytest.approx(audio[0])
    assert up[1] == pytest.approx((audio[0] + audio[1]) / 2)
    assert up[2] == pytest.approx(audio[1])


def test_resample_never_returns_empty_for_non_empty_input():
    assert resample(np.array([0.5], np.float32), 48_000, 8_000).size == 1


# --- opening the stream ---------------------------------------------------------


def test_first_play_opens_one_mono_float32_stream_at_device_rate():
    player, factory, _, query = make(blocksize=256)
    assert player.play(np.ones(10, np.float32), RATE)
    assert player.play(np.ones(10, np.float32), RATE)

    assert len(factory.streams) == 1
    stream = factory.streams[0]
    assert stream.calls == ["start"]
    assert stream.kwargs["samplerate"] == 48_000
    assert stream.kwargs["channels"] == 1
    assert stream.kwargs["dtype"] == "float32"
    assert stream.kwargs["blocksize"] == 256
    assert stream.kwargs["device"] is None
    assert stream.kwargs["callback"] == player._callback
    assert player.samplerate == 48_000
    assert query.calls == [((), {"kind": "output"})]


def test_specific_device_is_queried_and_opened_by_index():
    player, factory, _, query = make(device=7)
    player.play(np.ones(4, np.float32), RATE)
    assert query.calls == [((7,), {})]
    assert factory.streams[0].kwargs["device"] == 7


def test_empty_audio_is_accepted_without_opening_the_device():
    player, factory, _, query = make()
    assert player.play(np.zeros(0, np.float32), RATE) is True
    assert factory.streams == []
    assert query.calls == []
    assert not player.busy


def test_port_audio_error_drops_the_clip_without_raising(fake_log):
    player, _, _, _ = make(error=sd.PortAudioError("Device unavailable"))
    assert player.play(np.ones(10, np.float32), RATE) is False
    assert not player.busy
    assert ("warning", "player.unavailable") in fake_log.events


def test_failed_open_is_retried_on_next_play():
    player, factory, _, _ = make(error=sd.PortAudioError("Device unavailable"))
    assert player.play(np.ones(4, np.float32), RATE) is False
    factory.error = None  # headset plugged back in
    assert player.play(np.ones(4, np.float32), RATE) is True
    assert len(factory.streams) == 1


# --- the audio callback ---------------------------------------------------------


def test_clips_play_back_to_back_across_blocks_and_pad_with_silence():
    player, _, _, _ = make()
    player.play(np.array([0.1, 0.2, 0.3], np.float32), RATE)
    player.play(np.array([0.4, 0.5, 0.6, 0.7], np.float32), RATE)

    np.testing.assert_allclose(pull(player, 4), [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(pull(player, 4), [0.5, 0.6, 0.7, 0.0])
    np.testing.assert_array_equal(pull(player, 4), [0.0, 0.0, 0.0, 0.0])


def test_clip_longer_than_a_block_is_split_across_callbacks():
    player, _, _, _ = make()
    player.play(np.arange(1, 11, dtype=np.float32) / 10, RATE)
    np.testing.assert_allclose(pull(player, 4), [0.1, 0.2, 0.3, 0.4])
    np.testing.assert_allclose(pull(player, 4), [0.5, 0.6, 0.7, 0.8])
    np.testing.assert_allclose(pull(player, 4), [0.9, 1.0, 0.0, 0.0])


def test_callback_overwrites_stale_buffer_contents_with_silence():
    player, _, _, _ = make()
    outdata = np.full((4, 1), 0.9, np.float32)  # PortAudio may hand over garbage
    player._callback(outdata, 4, None, None)
    np.testing.assert_array_equal(outdata[:, 0], [0.0, 0.0, 0.0, 0.0])


def test_audio_at_another_rate_is_resampled_to_the_device_rate():
    player, _, _, _ = make()
    player.play(np.full(100, 0.5, np.float32), 24_000)
    played = pull(player, 256)
    assert np.count_nonzero(played) == 200
    np.testing.assert_allclose(played[:200], 0.5)


def test_values_are_clipped_to_unit_range():
    player, _, _, _ = make()
    player.play(np.array([2.0, -3.0, 0.25, 1.0], np.float32), RATE)
    np.testing.assert_allclose(pull(player, 4), [1.0, -1.0, 0.25, 1.0])


def test_int_input_is_converted_to_float32():
    player, _, _, _ = make()
    player.play(np.array([0, 1, -1], dtype=np.int64), RATE)
    np.testing.assert_allclose(pull(player, 4), [0.0, 1.0, -1.0, 0.0])


def test_stop_forgets_everything_queued_and_next_callback_is_silent():
    player, _, _, _ = make()
    player.play(np.full(10, 0.5, np.float32), RATE)
    player.play(np.full(10, 0.5, np.float32), RATE)
    pull(player, 4)  # part of the first clip already played

    player.stop()

    assert not player.busy
    np.testing.assert_array_equal(pull(player, 4), [0.0, 0.0, 0.0, 0.0])
    # A new clip after stop() starts from its own first sample.
    player.play(np.array([0.1, 0.2], np.float32), RATE)
    np.testing.assert_allclose(pull(player, 4), [0.1, 0.2, 0.0, 0.0])


# --- busy / wait ----------------------------------------------------------------


def test_busy_while_queued_and_until_last_sample_is_audible():
    player, _, clock, _ = make(latency=0.1)
    assert not player.busy
    player.play(np.full(4800, 0.5, np.float32), RATE)  # 0.1 s
    assert player.busy

    pull(player, 4800)  # all handed to the device at t=1000.0
    # Still audible: latency (0.1 s) + the block's own length (0.1 s).
    assert player.busy
    clock.now += 0.19
    assert player.busy
    clock.now += 0.02
    assert not player.busy


def test_stalled_device_drops_queue_warns_and_reopens_on_next_play(fake_log):
    player, factory, clock, _ = make(latency=0.05)
    player.play(np.full(4800, 0.5, np.float32), RATE)  # 0.1 s, never consumed
    deadline = clock.now + 0.1 + 0.05 + STALL_GRACE_SECONDS

    clock.now = deadline - 0.01
    assert player.busy  # still within the grace period
    assert ("warning", "player.stalled") not in fake_log.events

    clock.now = deadline + 0.01
    assert not player.busy
    assert ("warning", "player.stalled") in fake_log.events
    np.testing.assert_array_equal(pull(player, 4), [0.0, 0.0, 0.0, 0.0])

    assert player.play(np.array([0.3], np.float32), RATE)
    assert len(factory.streams) == 2
    assert factory.streams[0].calls == ["start", "stop", "close"]
    assert factory.streams[1].calls == ["start"]
    np.testing.assert_allclose(pull(player, 2), [0.3, 0.0])


def test_wait_returns_true_at_once_when_idle(monkeypatch):
    player, _, _, _ = make()
    sleeps: list[float] = []
    monkeypatch.setattr(player_module.time, "sleep", sleeps.append)
    assert player.wait(timeout=1.0) is True
    assert sleeps == []


def test_wait_times_out_with_fake_clock(monkeypatch):
    player, _, clock, _ = make()
    player.play(np.full(48_000 * 10, 0.5, np.float32), RATE)  # 10 s, never consumed
    sleeps: list[float] = []

    def fake_sleep(seconds):
        sleeps.append(seconds)
        clock.now += seconds

    monkeypatch.setattr(player_module.time, "sleep", fake_sleep)
    assert player.wait(timeout=0.5) is False
    assert sum(sleeps) == pytest.approx(0.5, abs=0.03)
    assert player.busy  # timing out does not drop the queue


def test_wait_returns_true_once_playback_finishes(monkeypatch):
    player, _, clock, _ = make()
    player.play(np.full(480, 0.5, np.float32), RATE)  # 10 ms

    def fake_sleep(seconds):
        clock.now += seconds
        pull(player, 480)  # the audio thread keeps playing meanwhile

    monkeypatch.setattr(player_module.time, "sleep", fake_sleep)
    assert player.wait(timeout=5.0) is True
    assert not player.busy


# --- close ----------------------------------------------------------------------


def test_close_stops_and_closes_the_stream_and_clears_the_queue():
    player, factory, _, _ = make()
    player.play(np.ones(10, np.float32), RATE)
    player.close()
    assert factory.streams[0].calls == ["start", "stop", "close"]
    assert not player.busy
    # Closing again is harmless; a later play opens a fresh stream.
    player.close()
    assert factory.streams[0].calls == ["start", "stop", "close"]
    assert player.play(np.ones(4, np.float32), RATE)
    assert len(factory.streams) == 2


def test_close_without_ever_playing_is_a_no_op():
    player, factory, _, _ = make()
    player.close()
    assert factory.streams == []


def test_context_manager_closes_the_stream():
    player, factory, _, _ = make()
    with player:
        player.play(np.ones(4, np.float32), RATE)
    assert factory.streams[0].calls == ["start", "stop", "close"]


def test_close_tolerates_port_audio_error(fake_log):
    player, factory, _, _ = make()
    player.play(np.ones(4, np.float32), RATE)

    def broken_stop():
        raise sd.PortAudioError("device gone")

    factory.streams[0].stop = broken_stop
    player.close()  # must not raise
    assert ("debug", "player.close_failed") in fake_log.events
    assert player.play(np.ones(4, np.float32), RATE)
    assert len(factory.streams) == 2


def test_stream_whose_start_fails_is_closed():
    # sounddevice streams have no finalizer, so an unclosed one holds the device.
    factory_streams: list[FakeStream] = []

    class Unstartable(FakeStream):
        def start(self):
            self.calls.append("start")
            raise sd.PortAudioError("cannot start")

    def factory(**kwargs):
        stream = Unstartable(**kwargs)
        factory_streams.append(stream)
        return stream

    player = AudioPlayer(
        stream_factory=factory, query_devices=DeviceQuery(), clock=Clock(), blocksize=4
    )
    assert player.play(np.ones(4, np.float32), RATE) is False
    assert "close" in factory_streams[0].calls
