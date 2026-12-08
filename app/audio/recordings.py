"""Save what the assistant heard: wake-word clips, commands and their transcripts.

Every command is kept in data/recordings/ (git-ignored), so speech-to-text accuracy
can be measured later with scripts/compare_stt.py.
"""

import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from app.core.logging import get_logger

log = get_logger(__name__)


def save_wav(path: Path, audio: np.ndarray, samplerate: int, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(samplerate)
        wav.writeframes(np.asarray(audio, dtype=np.int16).tobytes())


def next_file_number(folder: Path) -> int:
    """One more than the highest NNN in detect_NNN.wav / command_NNN.wav, or 1.

    Numbering carries on across runs, so a new session never overwrites old clips.
    """
    numbers = [
        int(stem.rsplit("_", 1)[1])
        for path in folder.glob("*_*.wav")
        if (stem := path.stem).startswith(("detect_", "command_"))
        and stem.rsplit("_", 1)[1].isdigit()
    ]
    return max(numbers, default=0) + 1


def log_transcript(path: Path, wav_name: str, text: str, seconds: float, engine: str) -> None:
    """Append one line per command, so every result can be read back later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as f:
        f.write(f'{stamp}  {wav_name}  {seconds:4.1f}s  {engine:<5}  "{text}"\n')


class ClipRecorder:
    """Numbers and saves clips: detect_NNN.wav (the wake word) and command_NNN.wav."""

    def __init__(self, folder: Path, samplerate: int) -> None:
        self.folder = folder
        self.samplerate = samplerate
        self._next = next_file_number(folder)

    def new_clip(self) -> str:
        clip = f"{self._next:03d}"
        self._next += 1
        return clip

    def save(self, kind: str, clip: str, audio: np.ndarray) -> str:
        """Save as {kind}_{clip}.wav and return the file name, or "" if it could not
        be written (a locked or full disk must never stop the conversation)."""
        name = f"{kind}_{clip}.wav"
        try:
            save_wav(self.folder / name, audio, self.samplerate)
        except OSError as exc:
            log.warning("recording.save_failed", file=name, error=str(exc))
            return ""
        return name
