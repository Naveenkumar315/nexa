import math

import numpy as np
import pytest

from app.stt.base import Transcript, TranscriptionError
from app.stt.fallback import FallbackTranscriber

AUDIO = np.zeros(1280, dtype=np.int16)


class FakeEngine:
    def __init__(self, name, *outcomes):
        self.name = name
        self.outcomes = list(outcomes)  # each is a text (success) or a cooldown (failure)
        self.calls = 0

    def transcribe(self, audio, samplerate=16_000):
        self.calls += 1
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, str):
            return Transcript(outcome, self.name, "en", 0.08, 0.01)
        raise TranscriptionError(f"{self.name} broke", engine=self.name, cooldown_seconds=outcome)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_uses_first_engine_when_it_works():
    groq, local = FakeEngine("groq", "hi"), FakeEngine("local")
    chain = FallbackTranscriber([groq, local])
    assert chain.transcribe(AUDIO).engine == "groq"
    assert local.calls == 0
    assert chain.name == "groq+local"


def test_falls_back_when_first_engine_fails():
    groq, local = FakeEngine("groq", None), FakeEngine("local", "hi")
    assert FallbackTranscriber([groq, local]).transcribe(AUDIO).engine == "local"


def test_skips_failed_engine_during_cooldown_then_tries_again():
    clock = Clock()
    groq = FakeEngine("groq", 30.0, "back")
    local = FakeEngine("local", "one", "two")
    chain = FallbackTranscriber([groq, local], clock=clock)

    assert chain.transcribe(AUDIO).text == "one"  # groq failed, cooldown starts
    clock.now += 10
    assert chain.transcribe(AUDIO).text == "two"  # still cooling down: skipped
    assert groq.calls == 1
    clock.now += 25
    assert chain.transcribe(AUDIO).text == "back"  # cooldown over
    assert groq.calls == 2


def test_failure_without_cooldown_does_not_skip_next_time():
    groq = FakeEngine("groq", None, "ok")
    local = FakeEngine("local", "fallback")
    chain = FallbackTranscriber([groq, local])
    chain.transcribe(AUDIO)
    assert chain.transcribe(AUDIO).engine == "groq"


def test_forever_cooldown_never_retries():
    clock = Clock()
    groq = FakeEngine("groq", math.inf)
    local = FakeEngine("local", "a", "b")
    chain = FallbackTranscriber([groq, local], clock=clock)
    chain.transcribe(AUDIO)
    clock.now += 1e9
    chain.transcribe(AUDIO)
    assert groq.calls == 1


def test_last_engine_is_tried_even_while_cooling_down():
    clock = Clock()
    only = FakeEngine("groq", 60.0, "recovered")
    chain = FallbackTranscriber([only], clock=clock)
    with pytest.raises(TranscriptionError):
        chain.transcribe(AUDIO)
    assert chain.transcribe(AUDIO).text == "recovered"


def test_all_failing_raises_with_every_reason():
    chain = FallbackTranscriber([FakeEngine("groq", None), FakeEngine("local", None)])
    with pytest.raises(TranscriptionError, match="groq: groq broke; local: local broke"):
        chain.transcribe(AUDIO)


def test_needs_an_engine():
    with pytest.raises(ValueError):
        FallbackTranscriber([])
