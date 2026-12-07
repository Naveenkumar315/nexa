from app.audio.endpointer import Endpointer, EndReason

# 0.1 s frames keep the arithmetic readable: 10 frames = 1 second.
FRAME = 0.1
SPEECH = 0.9
QUIET = 0.1


def make(**kwargs) -> Endpointer:
    defaults = {
        "frame_seconds": FRAME,
        "speech_threshold": 0.5,
        "end_silence_seconds": 1.0,
        "start_timeout_seconds": 4.0,
        "max_seconds": 15.0,
        "ignore_initial_seconds": 0.3,
    }
    return Endpointer(**(defaults | kwargs))


def feed(ep: Endpointer, probs: list[float]) -> EndReason | None:
    """Feed probabilities until the endpointer ends; return the reason, or None."""
    for p in probs:
        reason = ep.update(p)
        if reason is not None:
            return reason
    return None


def test_ends_after_silence_following_speech():
    ep = make()
    assert feed(ep, [QUIET] * 3 + [SPEECH] * 15) is None
    assert feed(ep, [QUIET] * 9) is None
    assert ep.update(QUIET) is EndReason.SILENCE


def test_short_pause_does_not_end_command():
    ep = make()
    probs = [QUIET] * 3 + [SPEECH] * 10 + [QUIET] * 6 + [SPEECH] * 10
    assert feed(ep, probs) is None
    assert ep.heard_speech


def test_gives_up_when_nothing_is_said():
    ep = make()
    assert feed(ep, [QUIET] * 39) is None
    assert ep.update(QUIET) is EndReason.NO_SPEECH


def test_wake_word_tail_does_not_count_as_speech():
    # Speech only inside the ignore window, then a pause longer than end_silence:
    # the command must not end yet, because the user has not started speaking.
    ep = make()
    assert feed(ep, [SPEECH] * 3 + [QUIET] * 20) is None
    assert not ep.heard_speech
    assert feed(ep, [SPEECH] * 5 + [QUIET] * 10) is EndReason.SILENCE


def test_stops_at_max_length_while_still_talking():
    ep = make(max_seconds=2.0)
    assert feed(ep, [SPEECH] * 19) is None
    assert ep.update(SPEECH) is EndReason.MAX_LENGTH
