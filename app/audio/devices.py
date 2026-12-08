from dataclasses import dataclass

import sounddevice as sd

from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class AudioDevice:
    index: int
    name: str
    max_input_channels: int
    default_samplerate: float
    hostapi_name: str
    max_output_channels: int = 0


def list_input_devices() -> list[AudioDevice]:
    """Every device on this machine that can record."""
    hostapis = sd.query_hostapis()
    found: list[AudioDevice] = []

    for index, device in enumerate(sd.query_devices()):
        if device["max_input_channels"] < 1:
            continue
        found.append(
            AudioDevice(
                index=index,
                name=device["name"],
                max_input_channels=device["max_input_channels"],
                default_samplerate=device["default_samplerate"],
                hostapi_name=hostapis[device["hostapi"]]["name"],
                max_output_channels=device["max_output_channels"],
            )
        )
    return found


def list_output_devices() -> list[AudioDevice]:
    """Every device on this machine that can play sound."""
    hostapis = sd.query_hostapis()
    return [
        AudioDevice(
            index=index,
            name=device["name"],
            max_input_channels=device["max_input_channels"],
            default_samplerate=device["default_samplerate"],
            hostapi_name=hostapis[device["hostapi"]]["name"],
            max_output_channels=device["max_output_channels"],
        )
        for index, device in enumerate(sd.query_devices())
        if device["max_output_channels"] >= 1
    ]


def supports(device_index: int, samplerate: int, channels: int) -> bool:
    """Can this device actually give us the format we need?"""
    try:
        sd.check_input_settings(
            device=device_index,
            samplerate=samplerate,
            channels=channels,
            dtype="int16",
        )
        return True
    except Exception as exc:  # noqa: BLE001 - PortAudio raises many types; all mean "no"
        log.debug("device.unsupported", index=device_index, error=str(exc))
        return False


def default_input_index() -> int | None:
    try:
        index = sd.default.device[0]
    except Exception:  # noqa: BLE001 - no default device is a normal state
        return None
    return index if isinstance(index, int) and index >= 0 else None


# When one physical mic shows up under several host APIs, try them in this order.
# DirectSound and MME resample to 16 kHz for us; WASAPI shared mode usually refuses.
_HOSTAPI_PREFERENCE = ("Windows DirectSound", "MME", "Windows WASAPI", "Windows WDM-KS")


def _hostapi_rank(device: AudioDevice) -> int:
    try:
        return _HOSTAPI_PREFERENCE.index(device.hostapi_name)
    except ValueError:
        return len(_HOSTAPI_PREFERENCE)


def resolve_input_device(
    name: str | None,
    index: int | None,
    samplerate: int,
    channels: int,
) -> AudioDevice | None:
    """Pick the input device to record from.

    Device indexes change whenever hardware is plugged in or removed, so the
    name is the reliable key. Order of preference:
      1. `index`, if set and it can record in the required format
      2. the first device whose name contains `name` (case-insensitive)
      3. None, meaning the Windows default input
    """
    devices = list_input_devices()

    if index is not None:
        match = next((d for d in devices if d.index == index), None)
        if match and supports(match.index, samplerate, channels):
            return match
        log.warning("device.index_unusable", index=index)

    if name:
        wanted = name.casefold()
        candidates = sorted(
            (d for d in devices if wanted in d.name.casefold()),
            key=_hostapi_rank,
        )
        for device in candidates:
            if supports(device.index, samplerate, channels):
                return device
        log.warning("device.name_not_found", name=name)

    log.info("device.using_windows_default")
    return None


def resolve_output_device(name: str | None) -> AudioDevice | None:
    """The first speaker/headset whose name contains `name` (case-insensitive) and
    that can play mono audio at its own rate, or None for the Windows default."""
    if not name:
        return None
    wanted = name.casefold()
    candidates = sorted(
        (d for d in list_output_devices() if wanted in d.name.casefold()),
        key=_hostapi_rank,
    )
    for device in candidates:
        try:
            sd.check_output_settings(
                device=device.index,
                samplerate=device.default_samplerate,
                channels=1,
                dtype="float32",
            )
        except Exception as exc:  # noqa: BLE001 - PortAudio raises many types; all mean "no"
            log.debug("device.output_unsupported", index=device.index, error=str(exc))
            continue
        return device
    log.warning("device.output_name_not_found", name=name)
    return None


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    devices = list_input_devices()
    if not devices:
        print("No input devices found. Check Windows sound settings.")
        return

    default = default_input_index()
    print(f"\nTarget format: {settings.sample_rate} Hz, {settings.channels} ch, int16\n")

    for device in devices:
        ok = supports(device.index, settings.sample_rate, settings.channels)
        mark = "OK" if ok else "--"
        star = "  <-- Windows default" if device.index == default else ""
        print(
            f"[{mark}] {device.index:>3}  {device.name[:45]:<45} "
            f"{device.hostapi_name:<22} {device.max_input_channels}ch "
            f"{device.default_samplerate:>6.0f} Hz{star}"
        )
    print()


if __name__ == "__main__":
    main()
