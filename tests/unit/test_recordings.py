import wave
from pathlib import Path

import numpy as np

from app.audio.recordings import ClipRecorder, log_transcript, next_file_number


def touch(folder: Path, *names: str) -> None:
    for name in names:
        (folder / name).write_bytes(b"")


def test_empty_folder_starts_at_one(tmp_path):
    assert next_file_number(tmp_path) == 1


def test_missing_folder_starts_at_one(tmp_path):
    assert next_file_number(tmp_path / "not-created-yet") == 1


def test_continues_after_highest_detect_or_command(tmp_path):
    touch(tmp_path, "detect_001.wav", "detect_007.wav", "command_003.wav")
    assert next_file_number(tmp_path) == 8


def test_ignores_unrelated_files(tmp_path):
    touch(tmp_path, "test.wav", "detect_abc.wav", "other_050.wav", "command_002.wav")
    assert next_file_number(tmp_path) == 3


def test_transcript_log_appends_one_line_per_command(tmp_path):
    log = tmp_path / "logs" / "transcripts.log"
    log_transcript(log, "command_001.wav", "Open file explorer", 3.2, "groq")
    log_transcript(log, "command_002.wav", "What time is it", 2.0, "local")
    lines = log.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert lines[0].endswith('command_001.wav   3.2s  groq   "Open file explorer"')
    assert "  local  " in lines[1]
    assert '"What time is it"' in lines[1]


def test_clip_recorder_continues_numbering_after_existing_files(tmp_path):
    touch(tmp_path, "detect_004.wav", "command_011.wav")
    recorder = ClipRecorder(tmp_path, 16_000)
    assert recorder.new_clip() == "012"
    assert recorder.new_clip() == "013"


def test_clip_recorder_starts_at_001_in_a_new_folder(tmp_path):
    recorder = ClipRecorder(tmp_path / "recordings", 16_000)
    assert recorder.new_clip() == "001"
    assert recorder.new_clip() == "002"


def test_clip_recorder_saves_16_bit_mono_wav_and_returns_its_name(tmp_path):
    folder = tmp_path / "recordings"  # created on first save
    recorder = ClipRecorder(folder, 16_000)
    audio = np.array([0, 1000, -1000, 32767, -32768], dtype=np.int16)

    name = recorder.save("command", recorder.new_clip(), audio)

    assert name == "command_001.wav"
    with wave.open(str(folder / name), "rb") as wav:
        assert wav.getnchannels() == 1
        assert wav.getsampwidth() == 2
        assert wav.getframerate() == 16_000
        frames = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    np.testing.assert_array_equal(frames, audio)


def test_saved_clips_keep_numbering_going_for_the_next_session(tmp_path):
    first = ClipRecorder(tmp_path, 16_000)
    clip = first.new_clip()
    first.save("detect", clip, np.zeros(10, np.int16))
    first.save("command", clip, np.zeros(10, np.int16))
    assert ClipRecorder(tmp_path, 16_000).new_clip() == "002"
