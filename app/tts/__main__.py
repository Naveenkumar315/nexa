"""Speak a sentence, to try the voice: python -m app.tts "Hello, I am Jarvis."

Add --piper to hear the offline voice.
"""

import sys

from app.audio.devices import resolve_output_device
from app.audio.player import AudioPlayer
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.tts.base import SpeechError
from app.tts.factory import build_piper, build_voice
from app.tts.text import speakable, split_sentences


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    args = [a for a in sys.argv[1:] if a != "--piper"]
    text = " ".join(args) or "Hello! I am Jarvis. How can I help you today?"
    voice = build_piper(settings) if "--piper" in sys.argv else build_voice(settings)
    device = resolve_output_device(settings.output_device_name)

    with AudioPlayer(device=device.index if device else None) as player:
        for sentence in split_sentences(speakable(text)):
            try:
                speech = voice.synthesize(sentence)
            except SpeechError as exc:
                print(f"Could not speak: {exc}")
                return
            print(
                f"[{speech.engine} {speech.elapsed_seconds:.2f}s -> "
                f"{speech.seconds:.1f}s of audio] {sentence}"
            )
            player.play(speech.audio, speech.samplerate)
        player.wait()


if __name__ == "__main__":
    main()
