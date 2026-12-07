"""One command to fetch every model Nexa needs. Re-runnable."""

import sys
from pathlib import Path

import truststore

# Verify HTTPS against the Windows certificate store instead of certifi's bundle,
# so downloads work behind corporate TLS inspection. Must run before any request.
truststore.inject_into_ssl()

# Run as `python scripts/download_models.py`: make the `app` package importable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import openwakeword
from faster_whisper import download_model

from app.core.config import get_settings


def main() -> None:
    settings = get_settings()

    print("Downloading openWakeWord models...")
    openwakeword.utils.download_models()
    print("Done.\n")

    print("Available pretrained models:")
    for name in sorted(openwakeword.get_pretrained_model_paths()):
        print(f"  {name}")

    print(f"\nDownloading Whisper '{settings.stt_model}' to {settings.models_dir} ...")
    path = download_model(settings.stt_model, cache_dir=str(settings.models_dir))
    print(f"Done: {path}\n")


if __name__ == "__main__":
    main()
