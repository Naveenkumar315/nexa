from pathlib import Path

from app.audio.listener import next_file_number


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
