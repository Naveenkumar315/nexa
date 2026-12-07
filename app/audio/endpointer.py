"""Decides when a spoken command, recorded after the wake word, has ended."""

from enum import StrEnum


class EndReason(StrEnum):
    SILENCE = "silence"  # the user spoke, then stopped
    NO_SPEECH = "no_speech"  # the user said nothing after the wake word
    MAX_LENGTH = "max_length"  # the command ran past the length limit


class Endpointer:
    """Feed it one speech probability per frame; it says when the command is over.

    Speech in the first `ignore_initial_seconds` is not counted, because the tail of
    the wake word itself often lands there. Without this, "hey jarvis ... <pause> ...
    what time is it" would end during the pause, before the question started.
    """

    def __init__(
        self,
        frame_seconds: float,
        speech_threshold: float = 0.5,
        end_silence_seconds: float = 1.0,
        start_timeout_seconds: float = 4.0,
        max_seconds: float = 15.0,
        ignore_initial_seconds: float = 0.3,
    ) -> None:
        if frame_seconds <= 0:
            raise ValueError("frame_seconds must be positive")
        self.speech_threshold = speech_threshold
        self._end_silence = max(1, round(end_silence_seconds / frame_seconds))
        self._start_timeout = max(1, round(start_timeout_seconds / frame_seconds))
        self._max = max(1, round(max_seconds / frame_seconds))
        self._ignore = round(ignore_initial_seconds / frame_seconds)
        self.frames = 0
        self.heard_speech = False
        self._silent = 0

    def update(self, speech_probability: float) -> EndReason | None:
        """Record one frame. Returns why the command ended, or None to keep recording."""
        self.frames += 1

        if self.frames > self._ignore:
            if speech_probability >= self.speech_threshold:
                self.heard_speech = True
                self._silent = 0
            elif self.heard_speech:
                self._silent += 1

        if self.heard_speech and self._silent >= self._end_silence:
            return EndReason.SILENCE
        if not self.heard_speech and self.frames >= self._start_timeout:
            return EndReason.NO_SPEECH
        if self.frames >= self._max:
            return EndReason.MAX_LENGTH
        return None
