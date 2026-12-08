"""Compare the speech-to-text engines on your own saved recordings.

    python scripts/compare_stt.py                # every data/recordings/command_*.wav
    python scripts/compare_stt.py a.wav b.wav    # specific files
    python scripts/compare_stt.py --init         # create data/eval/expected.csv to fill in

Fill in what you actually said in data/eval/expected.csv (columns: file,text) and the
script also scores each engine by word error rate (WER): 0% is perfect.
"""

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

# Run as `python scripts/compare_stt.py`: make the `app` package importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.core.logging import configure_logging
from app.stt.base import SpeechToText, TranscriptionError, read_wav
from app.stt.factory import build_groq, build_local
from app.stt.metrics import word_errors


@dataclass
class Score:
    runs: int = 0
    failures: int = 0
    seconds: float = 0.0
    errors: int = 0  # word errors, over files that have an expected text
    words: int = 0
    timings: list[float] = field(default_factory=list)


def load_expected(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    # utf-8-sig: Excel's "CSV UTF-8" starts the file with a byte-order mark.
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"file", "text"} <= set(reader.fieldnames or []):
            sys.exit(f"{path} needs a header row: file,text (found {reader.fieldnames})")
        return {
            row["file"].strip(): row["text"].strip()
            for row in reader
            if (row.get("file") or "").strip() and (row.get("text") or "").strip()
        }


def write_template(path: Path, files: list[Path]) -> None:
    if path.exists():
        print(f"{path} already exists; not overwriting it.")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "text"])
        for wav in files:
            writer.writerow([wav.name, ""])
    print(f"Wrote {path}. Type what you really said in the text column, then run again.")


def build_engines() -> list[SpeechToText]:
    settings = get_settings()
    engines: list[SpeechToText] = []
    # A batch run can hit the free-tier rate limit; here it is fine to wait it out.
    groq = build_groq(settings, max_retries=3, max_wait_seconds=30.0)
    if groq is None:
        print("GROQ_API_KEY is not set: comparing local Whisper only.\n")
    else:
        engines.append(groq)
    try:
        engines.append(build_local(settings))
    except RuntimeError as exc:
        print(f"Local Whisper unavailable: {exc}\n")
    return engines


def main() -> None:
    settings = get_settings()
    configure_logging("WARNING")  # keep the table readable

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*", type=Path, help="WAV files (default: all commands)")
    parser.add_argument(
        "--expected",
        type=Path,
        default=settings.data_dir / "eval" / "expected.csv",
        help="CSV of file,text with what was really said",
    )
    parser.add_argument("--init", action="store_true", help="write a blank expected.csv")
    args = parser.parse_args()

    files = args.files or sorted((settings.data_dir / "recordings").glob("command_*.wav"))
    if not files:
        print("No recordings. Run: python -m app.audio.listener")
        return
    if args.init:
        write_template(args.expected, files)
        return

    expected = load_expected(args.expected)
    engines = build_engines()
    if not engines:
        print("No engine available.")
        return
    scores = {engine.name: Score() for engine in engines}

    for path in files:
        audio = read_wav(path)
        reference = expected.get(path.name)
        said = f'   said: "{reference}"' if reference else ""
        print(f"{path.name}  ({audio.size / 16000:.1f}s){said}")

        for engine in engines:
            score = scores[engine.name]
            score.runs += 1
            try:
                t = engine.transcribe(audio)
            except TranscriptionError as exc:
                score.failures += 1
                print(f"  {engine.name:<6} FAILED  {exc}")
                continue
            score.seconds += t.elapsed_seconds
            score.timings.append(t.elapsed_seconds)
            wer = ""
            if reference:
                errors, words = word_errors(reference, t.text)
                score.errors += errors
                score.words += words
                wer = f"WER {errors / words:4.0%}  " if words else ""
            print(f'  {engine.name:<6} {t.elapsed_seconds:5.2f}s  {wer}"{t.text}"')
        print()

    print("Summary")
    print(f"  {'engine':<6} {'files':>5} {'failed':>6} {'avg time':>9} {'max time':>9} {'WER':>6}")
    for name, s in scores.items():
        done = len(s.timings)
        avg = f"{s.seconds / done:.2f}s" if done else "-"
        worst = f"{max(s.timings):.2f}s" if done else "-"
        wer = f"{s.errors / s.words:.0%}" if s.words else "-"
        print(f"  {name:<6} {s.runs:>5} {s.failures:>6} {avg:>9} {worst:>9} {wer:>6}")
    if not expected:
        print(f"\nNo WER yet: run with --init, then fill in {args.expected}")


if __name__ == "__main__":
    main()
