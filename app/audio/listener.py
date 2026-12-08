"""Listen for the wake word, then record the spoken command that follows it.

Run with: python -m app.audio.listener
"""

import wave
from datetime import datetime
from pathlib import Path

import numpy as np

from app.audio.devices import resolve_input_device
from app.audio.endpointer import Endpointer, EndReason
from app.audio.microphone import Microphone, rms_dbfs
from app.audio.ring_buffer import RingBuffer
from app.audio.vad import SpeechDetector
from app.audio.wake_word import WakeWordDetector
from app.core.config import get_settings
from app.core.logging import configure_logging, get_logger
from app.stt.transcriber import from_settings as load_transcriber

log = get_logger(__name__)


def save_wav(path: Path, audio: np.ndarray, samplerate: int, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(samplerate)
        wav.writeframes(audio.tobytes())


def next_file_number(folder: Path) -> int:
    """One more than the highest NNN in detect_NNN.wav / command_NNN.wav, or 1.

    Numbering carries on across runs, so a new session never overwrites old clips.
    """
    numbers = [
        int(stem.rsplit("_", 1)[1])
        for path in folder.glob("*_*.wav")
        if (stem := path.stem).startswith(("detect_", "command_"))
        and stem.rsplit("_", 1)[1].isdigit()
    ]
    return max(numbers, default=0) + 1


def log_transcript(path: Path, wav_name: str, text: str, seconds: float) -> None:
    """Append one line per command, so every result can be read back later."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as f:
        f.write(f'{stamp}  {wav_name}  {seconds:4.1f}s  "{text}"\n')


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)

    device = resolve_input_device(
        settings.input_device_name,
        settings.input_device_index,
        settings.sample_rate,
        settings.channels,
    )
    label = f"{device.index} ({device.name})" if device else "Windows default"

    capacity = int(settings.ring_buffer_seconds * settings.sample_rate)
    buffer = RingBuffer(capacity)

    detector = WakeWordDetector(threshold=settings.wake_word_threshold)
    detector.reset()
    speech = SpeechDetector()
    transcriber = load_transcriber()

    recordings = settings.data_dir / "recordings"
    transcripts = settings.logs_dir / "transcripts.log"
    pre_roll = int(settings.pre_roll_seconds * settings.sample_rate)
    frame_seconds = settings.frame_size / settings.sample_rate
    file_number = next_file_number(recordings)
    detections = 0
    commands = 0
    peak = 0.0

    # While a command is being recorded these hold its frames and its endpointer;
    # otherwise both are None and we are waiting for the wake word.
    command: list[np.ndarray] | None = None
    endpointer: Endpointer | None = None
    clip = ""  # the NNN shared by this wake word's detect_ and command_ files

    print(f"\nDevice:    {label}")
    print(f"Threshold: {settings.wake_word_threshold}")
    print(f"Silence:   {settings.end_silence_seconds}s ends a command")
    print(f"Results:   {transcripts}")
    print("\nSay the wake word, then your command. Ctrl+C to stop.\n")

    with Microphone(
        device=device.index if device else None,
        samplerate=settings.sample_rate,
        channels=settings.channels,
        frame_size=settings.frame_size,
    ) as mic:
        try:
            for frame in mic.frames(timeout=5.0):
                buffer.write(frame)
                db = rms_dbfs(frame)

                if command is None:
                    score = detector.score(frame)
                    peak = max(peak, score)
                    bars = int(score * 30)
                    print(
                        f"\r{db:6.1f}dB  {score:5.3f} |{'#' * bars:<30}| "
                        f"peak={peak:.3f} hits={detections}   ",
                        end="",
                        flush=True,
                    )

                    if score >= settings.wake_word_threshold:
                        detections += 1
                        clip = f"{file_number:03d}"
                        file_number += 1
                        out = recordings / f"detect_{clip}.wav"
                        save_wav(out, buffer.read_last(pre_roll), settings.sample_rate)
                        print(f"\n  >>> DETECTED  score={score:.3f}  listening for command...\n")
                        log.info("wakeword.detected", score=round(score, 3), file=out.name)

                        command = []
                        endpointer = Endpointer(
                            frame_seconds=frame_seconds,
                            speech_threshold=settings.vad_threshold,
                            end_silence_seconds=settings.end_silence_seconds,
                            start_timeout_seconds=settings.command_start_timeout_seconds,
                            max_seconds=settings.max_command_seconds,
                        )
                        speech.reset()
                    continue

                # Recording a command.
                command.append(frame)
                prob = speech.probability(frame)
                reason = endpointer.update(prob)
                bars = int(prob * 30)
                print(
                    f"\r{db:6.1f}dB  REC {len(command) * frame_seconds:4.1f}s "
                    f"speech={prob:4.2f} |{'#' * bars:<30}|   ",
                    end="",
                    flush=True,
                )
                if reason is None:
                    continue

                seconds = len(command) * frame_seconds
                if reason is EndReason.NO_SPEECH:
                    print("\n  ... no command heard, back to waiting for the wake word\n")
                    log.info("command.none", waited=round(seconds, 1))
                else:
                    commands += 1
                    out = recordings / f"command_{clip}.wav"
                    audio = np.concatenate(command)
                    save_wav(out, audio, settings.sample_rate)
                    print(f"\n  <<< COMMAND  {seconds:.1f}s ({reason})  saved {out.name}")
                    log.info(
                        "command.recorded",
                        seconds=round(seconds, 1),
                        reason=str(reason),
                        file=out.name,
                    )

                    # Blocks the loop for a second or two. Frames keep queuing in the
                    # Microphone meanwhile (up to 16 s), so no audio is lost.
                    transcript = transcriber.transcribe(audio, settings.sample_rate)
                    heard = transcript.text or "(no words recognised)"
                    print(f'  >>> YOU SAID  "{heard}"  ({transcript.elapsed_seconds:.1f}s)\n')
                    log_transcript(transcripts, out.name, heard, seconds)
                    log.info(
                        "command.transcribed",
                        text=transcript.text,
                        file=out.name,
                        seconds=round(transcript.elapsed_seconds, 2),
                    )

                # Back to waiting for the wake word, with fresh model state.
                command = None
                endpointer = None
                detector.reset()

        except KeyboardInterrupt:
            print("\n")

    print(f"Wake words:   {detections}")
    print(f"Commands:     {commands}")
    print(f"Session peak: {peak:.3f}\n")


if __name__ == "__main__":
    main()
