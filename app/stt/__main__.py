"""Transcribe saved recordings with the configured engines.

    python -m app.stt                      # the newest data/recordings/command_NNN.wav
    python -m app.stt a.wav b.wav          # specific files

To compare engines side by side, use scripts/compare_stt.py instead.
"""

import sys
from pathlib import Path

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.stt.base import TranscriptionError, read_wav
from app.stt.factory import build_transcriber


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        paths = sorted((settings.data_dir / "recordings").glob("command_*.wav"))[-1:]
        if not paths:
            print("No command_NNN.wav yet. Run: python -m app.audio.listener")
            return

    transcriber = build_transcriber(settings)
    for path in paths:
        try:
            t = transcriber.transcribe(read_wav(path))
        except TranscriptionError as exc:
            print(f"{path.name}: FAILED  {exc}")
            continue
        print(
            f'{path.name}: "{t.text}"  '
            f"({t.engine}, {t.audio_seconds:.1f}s audio, {t.elapsed_seconds:.2f}s)"
        )


if __name__ == "__main__":
    main()
