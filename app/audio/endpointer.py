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

    The user has only started speaking once `min_speech_seconds` of speech frames
    have been heard. A knock or cough scores as speech for a frame or two; sent to
    Whisper, such a clip comes back as an invented phrase ("Thank you.").
    """

    def __init__(
        self,
        frame_seconds: float,
        speech_threshold: float = 0.5,
        end_silence_seconds: float = 1.0,
        start_timeout_seconds: float = 4.0,
        max_seconds: float = 15.0,
        ignore_initial_seconds: float = 0.3,
        min_speech_seconds: float = 0.25,
    ) -> None:
        if frame_seconds <= 0:
            raise ValueError("frame_seconds must be positive")
        self.speech_threshold = speech_threshold
        self._end_silence = max(1, round(end_silence_seconds / frame_seconds))
        self._start_timeout = max(1, round(start_timeout_seconds / frame_seconds))
        self._max = max(1, round(max_seconds / frame_seconds))
        self._ignore = round(ignore_initial_seconds / frame_seconds)
        self._min_speech = max(1, round(min_speech_seconds / frame_seconds))
        self.frames = 0
        self.speech_frames = 0
        self._silent = 0

    @property
    def heard_speech(self) -> bool:
        """True once enough speech has been heard to count as a command."""
        return self.speech_frames >= self._min_speech

    def update(self, speech_probability: float) -> EndReason | None:
        """Record one frame. Returns why the command ended, or None to keep recording."""
        self.frames += 1

        if self.frames > self._ignore:
            if speech_probability >= self.speech_threshold:
                self.speech_frames += 1
                self._silent = 0
            elif self.heard_speech:
                self._silent += 1

        if self.heard_speech and self._silent >= self._end_silence:
            return EndReason.SILENCE
        if not self.heard_speech and self.frames >= self._start_timeout:
            return EndReason.NO_SPEECH
        if self.frames >= self._max:
            return EndReason.MAX_LENGTH if self.heard_speech else EndReason.NO_SPEECH
        return None
