"""Talk to Jarvis.

python -m app.assistant            say "Hey Jarvis", then your question
python -m app.assistant --text     type instead of speaking (Jarvis still talks)
python -m app.assistant --mute     ...and print replies without speaking them
"""

import argparse
import threading

from app.assistant.factory import build_brain
from app.assistant.responder import Responder, Turn
from app.assistant.session import SessionConfig, VoiceSession
from app.audio.devices import resolve_input_device, resolve_output_device
from app.audio.microphone import Microphone
from app.audio.player import AudioPlayer
from app.audio.recordings import ClipRecorder
from app.audio.vad import SpeechDetector
from app.audio.wake_word import WakeWordDetector
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.core.threads import run_in_thread
from app.stt.factory import build_transcriber
from app.tts.base import SpeechError, TextToSpeech
from app.tts.factory import build_voice

log = get_logger(__name__)


def warm_up(voice: TextToSpeech) -> None:
    """Synthesize one word in the background: the first Edge request of a session
    is about a second slower (DNS, TLS), and the first answer should not pay that."""

    def run() -> None:
        try:
            voice.synthesize("Ready.")
        except SpeechError as exc:
            log.warning("tts.warm_up_failed", error=str(exc))

    threading.Thread(target=run, name="tts-warm-up", daemon=True).start()


def text_chat(responder: Responder, player: AudioPlayer) -> None:
    print("\nType a message, or 'exit' to quit.\n")
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text.lower() in ("exit", "quit"):
            return
        if not text:
            continue
        turn = Turn()
        try:
            responder.respond_to_text(text, turn)
            player.wait()
        except KeyboardInterrupt:
            responder.interrupt(turn)
            print("\n  (interrupted)\n")


def voice_chat(settings: Settings, responder: Responder, player: AudioPlayer) -> None:
    device = resolve_input_device(
        settings.input_device_name,
        settings.input_device_index,
        settings.sample_rate,
        settings.channels,
    )
    detector = WakeWordDetector(threshold=settings.wake_word_threshold)
    detector.reset()
    config = SessionConfig.from_settings(settings)

    print(f"Mic:       {f'{device.index} ({device.name})' if device else 'Windows default'}")
    print(f"Wake word: hey jarvis, threshold {settings.wake_word_threshold}")
    follow = f"{settings.follow_up_seconds:.0f}s" if settings.follow_up_seconds else "off"
    print(f"Follow-up: {follow}    Interrupt with the wake word: {settings.barge_in}")
    print('\nSay "Hey Jarvis", wait for the chime, then ask. Ctrl+C to stop.\n')

    session = VoiceSession(
        config,
        detector=detector,
        vad=SpeechDetector(),
        responder=responder,
        player=player,
        submit=run_in_thread,
        recorder=ClipRecorder(settings.data_dir / "recordings", settings.sample_rate),
    )
    with Microphone(
        device=device.index if device else None,
        samplerate=settings.sample_rate,
        channels=settings.channels,
        frame_size=settings.frame_size,
    ) as mic:
        try:
            for frame in mic.frames(timeout=5.0):
                session.feed(frame)
        except KeyboardInterrupt:
            # Turns, and Edge's DNS lookups, run on daemon threads, so this exits at
            # once even if one is still waiting on the network.
            session.stop()
            print("\n")

    print(
        f"Wake words: {session.detections}   Commands: {session.commands}   "
        f"Session peak: {session.peak:.3f}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m app.assistant",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--text", action="store_true", help="type instead of speaking")
    parser.add_argument("--mute", action="store_true", help="print replies, do not speak")
    args = parser.parse_args()

    settings = get_settings()
    configure_logging(settings.log_level)

    try:
        brain = build_brain(settings)
    except RuntimeError as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc
    voice = None if args.mute else build_voice(settings)
    if voice is not None:
        warm_up(voice)
    transcriber = None if args.text else build_transcriber(settings)
    output = resolve_output_device(settings.output_device_name)

    print(f"\nLLM:       {brain.chat.name}")
    print(
        f"Voice:     {voice.name if voice else 'muted'}"
        f"  on {output.name if output else 'the Windows default speaker'}"
    )
    if transcriber is not None:
        print(f"STT:       {transcriber.name}")

    with AudioPlayer(device=output.index if output else None) as player:
        responder = Responder(
            transcriber,
            brain,
            voice,
            player,
            stt_prompt=settings.stt_prompt,
            transcripts_log=settings.logs_dir / "transcripts.log",
        )
        if args.text:
            text_chat(responder, player)
        else:
            voice_chat(settings, responder, player)


if __name__ == "__main__":
    main()
