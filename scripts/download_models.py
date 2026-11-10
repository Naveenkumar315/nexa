"""One command to fetch every model Nexa needs. Re-runnable."""

import truststore

# Verify HTTPS against the Windows certificate store instead of certifi's bundle,
# so downloads work behind corporate TLS inspection. Must run before any request.
truststore.inject_into_ssl()

import openwakeword  # noqa: E402


def main() -> None:
    print("Downloading openWakeWord models...")
    openwakeword.utils.download_models()
    print("Done.\n")

    print("Available pretrained models:")
    for name in sorted(openwakeword.get_pretrained_model_paths()):
        print(f"  {name}")


if __name__ == "__main__":
    main()