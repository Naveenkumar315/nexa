from pathlib import Path

from app.audio.listener import log_transcript, next_file_number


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
