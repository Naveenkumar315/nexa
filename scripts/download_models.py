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
from huggingface_hub import hf_hub_download

from app.core.config import get_settings
from app.tts.piper import VOICES_REPO, voice_path, voice_repo_path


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

    voice = settings.tts_piper_voice
    print(f"Downloading Piper voice '{voice}' (offline text-to-speech) ...")
    for suffix in ("", ".json"):  # the model and its config
        hf_hub_download(
            VOICES_REPO, voice_repo_path(voice) + suffix, local_dir=settings.models_dir / "piper"
        )
    print(f"Done: {voice_path(settings.models_dir, voice)}\n")


if __name__ == "__main__":
    main()
