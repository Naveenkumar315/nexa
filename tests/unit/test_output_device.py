import pytest

from app.audio import devices
from app.audio.devices import AudioDevice, list_output_devices, resolve_output_device

HOSTAPIS = (
    {"name": "MME"},
    {"name": "Windows DirectSound"},
    {"name": "Windows WASAPI"},
)
MME, DS, WASAPI = 0, 1, 2


def _dev(name: str, hostapi: int, inputs: int = 0, outputs: int = 2, rate: float = 48000.0):
    return {
        "name": name,
        "hostapi": hostapi,
        "max_input_channels": inputs,
        "max_output_channels": outputs,
        "default_samplerate": rate,
    }


DEVICES = [
    _dev("Microsoft Sound Mapper - Input", MME, inputs=2, outputs=0),  # 0
    _dev("Headphones (Plantronics Blackwire)", WASAPI),  # 1
    _dev("Speakers (Realtek Audio)", MME, rate=44100.0),  # 2
    _dev("Headphones (Plantronics Blackwire)", MME),  # 3
    _dev("Headset Microphone (Plantronics Blackwire)", DS, inputs=1, outputs=0),  # 4
    _dev("Headphones (Plantronics Blackwire)", DS),  # 5
]


@pytest.fixture
def machine(monkeypatch):
    """Fake PortAudio's device list and which output indexes accept mono float32."""
    checked: list[dict] = []

    def install(found=DEVICES, unsupported: set[int] = frozenset()):
        def check_output_settings(**kwargs):
            checked.append(kwargs)
            if kwargs["device"] in unsupported:
                raise devices.sd.PortAudioError("Invalid sample rate")

        monkeypatch.setattr(devices.sd, "query_devices", lambda: found)
        monkeypatch.setattr(devices.sd, "query_hostapis", lambda: HOSTAPIS)
        monkeypatch.setattr(devices.sd, "check_output_settings", check_output_settings)
        return checked

    return install


def test_lists_only_devices_that_can_play(machine):
    machine()
    found = list_output_devices()
    assert [d.index for d in found] == [1, 2, 3, 5]
    assert found[1] == AudioDevice(
        index=2,
        name="Speakers (Realtek Audio)",
        max_input_channels=0,
        default_samplerate=44100.0,
        hostapi_name="MME",
        max_output_channels=2,
    )
    assert found[0].hostapi_name == "Windows WASAPI"


@pytest.mark.parametrize("name", [None, ""])
def test_no_name_means_windows_default_without_touching_portaudio(machine, name):
    checked = machine()
    assert resolve_output_device(name) is None
    assert checked == []


def test_matches_name_case_insensitively_and_prefers_directsound(machine):
    machine()
    device = resolve_output_device("plantronics")
    assert device is not None
    assert device.index == 5
    assert device.hostapi_name == "Windows DirectSound"


def test_prefers_mme_over_wasapi_when_no_directsound(machine):
    machine([d for d in DEVICES if d["hostapi"] != DS])
    device = resolve_output_device("PLANTRONICS")
    assert (device.index, device.hostapi_name) == (3, "MME")


def test_checks_mono_float32_at_the_device_rate(machine):
    checked = machine()
    resolve_output_device("Realtek")
    assert checked == [{"device": 2, "samplerate": 44100.0, "channels": 1, "dtype": "float32"}]


def test_skips_candidates_that_fail_the_format_check(machine):
    checked = machine(unsupported={5, 3})
    device = resolve_output_device("Plantronics")
    assert device.index == 1
    assert device.hostapi_name == "Windows WASAPI"
    assert [c["device"] for c in checked] == [5, 3, 1]


def test_input_only_devices_are_never_chosen(machine):
    machine()
    assert resolve_output_device("Headset Microphone") is None


def test_no_match_falls_back_to_windows_default(machine):
    machine()
    assert resolve_output_device("Bose") is None


def test_all_matches_unusable_falls_back_to_windows_default(machine):
    machine(unsupported={1, 3, 5})
    assert resolve_output_device("Plantronics") is None
