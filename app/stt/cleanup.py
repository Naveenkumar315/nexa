"""Tidy a raw transcript before it is treated as a command."""

import re
from difflib import SequenceMatcher

from app.stt.metrics import normalize_words

WAKE_NAME = "jarvis"
GREETINGS = frozenset({"hey", "hi", "hello", "ok", "okay"})
# Whisper misspells the name ("Jaros", "Javis", "Jervis"), so it is matched loosely,
# but only where a wake phrase can be: the very start of the text, a word starting
# with J, and followed by punctuation or the end ("Hey Jarvis, ..."). Leaving a stray
# "Hey Jarvis" in a command is harmless; cutting a real word ("Okay, revise the
# email") changes what the user asked for, so every rule errs towards keeping text.
NAME_AFTER_GREETING = 0.7
NAME_ALONE = 0.83

# Letters in any script, so a Tamil or Hindi first word is seen as a word.
_WORD = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)*")
_PUNCTUATION = ",.!?;:-"
_AFTER_NAME = re.compile(rf"\s*(?:[{re.escape(_PUNCTUATION)}]|$)")


def _is_name(match: re.Match[str], text: str, threshold: float) -> bool:
    word = match.group().lower()
    return (
        word.startswith("j")
        and SequenceMatcher(None, word, WAKE_NAME).ratio() >= threshold
        and _AFTER_NAME.match(text, match.end()) is not None
    )


def _starts_text(match: re.Match[str], text: str) -> bool:
    return not text[: match.start()].strip(" \t\n" + _PUNCTUATION)


def strip_wake_phrase(text: str) -> str:
    """Remove a wake phrase repeated at the start of a command.

    The wake word itself is never in the recording (detection fires after it), but
    people repeat it when unsure they were heard:
        "Hey Jarvis, open Chrome."  -> "Open Chrome."
        "Hey Jaros."                -> ""
    """
    while True:
        words = list(_WORD.finditer(text))
        if not words or not _starts_text(words[0], text):
            return text.strip()
        if (
            len(words) >= 2
            and words[0].group().lower() in GREETINGS
            and _is_name(words[1], text, NAME_AFTER_GREETING)
        ):
            cut = words[1].end()
        elif _is_name(words[0], text, NAME_ALONE):
            cut = words[0].end()
        else:
            return text.strip()
        rest = text[cut:].lstrip(" \t\n" + _PUNCTUATION)
        text = rest[:1].upper() + rest[1:]


def is_prompt_echo(text: str, prompt: str | None) -> bool:
    """True if Whisper returned (part of) its spelling prompt instead of speech.

    A known Whisper failure on near-silent audio: it "hears" the hint words.
    Three words or more, so a genuine one- or two-word command ("Arya", "Open
    LinkedIn") that happens to appear in the prompt still counts as speech.
    """
    if not prompt:
        return False
    words = normalize_words(text)
    if len(words) < 3:
        return False
    return f" {' '.join(words)} " in f" {' '.join(normalize_words(prompt))} "


def clean_transcript(text: str, prompt: str | None = None) -> str:
    """The command the user actually gave, or "" if there is none."""
    if is_prompt_echo(text, prompt):
        return ""
    return strip_wake_phrase(text)
