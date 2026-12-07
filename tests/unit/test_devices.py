import pytest

from app.audio import devices
from app.audio.devices import AudioDevice, resolve_input_device


def _dev(index: int, name: str, hostapi: str) -> AudioDevice:
    return AudioDevice(index, name, 2, 44100.0, hostapi)


HEADSET_MME = _dev(1, "Headset Microphone (Plantronics", "MME")
LAPTOP_MIC = _dev(5, "Microphone Array (Intel)", "Windows DirectSound")
HEADSET_DS = _dev(8, "Headset Microphone (Plantronics Blackwire)", "Windows DirectSound")
HEADSET_WASAPI = _dev(17, "Headset Microphone (Plantronics Blackwire)", "Windows WASAPI")


@pytest.fixture
def machine(monkeypatch):
    """Fake the device list and which indexes accept 16 kHz mono int16."""

    def install(found: list[AudioDevice], unsupported: set[int] = frozenset()):
        monkeypatch.setattr(devices, "list_input_devices", lambda: found)
        monkeypatch.setattr(devices, "supports", lambda i, sr, ch: i not in unsupported)

    return install


def test_matches_name_case_insensitively_and_prefers_directsound(machine):
    machine([HEADSET_MME, LAPTOP_MIC, HEADSET_DS, HEADSET_WASAPI])
    assert resolve_input_device("plantronics", None, 16000, 1) == HEADSET_DS


def test_skips_matching_devices_that_cannot_record_the_format(machine):
    machine([HEADSET_MME, HEADSET_DS], unsupported={8})
    assert resolve_input_device("Plantronics", None, 16000, 1) == HEADSET_MME


def test_falls_back_to_windows_default_when_headset_unplugged(machine):
    machine([LAPTOP_MIC])
    assert resolve_input_device("Plantronics", None, 16000, 1) is None


def test_explicit_index_wins_when_usable(machine):
    machine([LAPTOP_MIC, HEADSET_DS])
    assert resolve_input_device("Plantronics", 5, 16000, 1) == LAPTOP_MIC


def test_stale_index_is_ignored(machine):
    # Index 8 now belongs to an output-only device, so it is absent from the input list.
    machine([LAPTOP_MIC, HEADSET_MME])
    assert resolve_input_device("Plantronics", 8, 16000, 1) == HEADSET_MME


def test_no_name_and_no_index_uses_default(machine):
    machine([LAPTOP_MIC, HEADSET_DS])
    assert resolve_input_device(None, None, 16000, 1) is None
