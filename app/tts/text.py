"""Prepare LLM text for a voice: strip formatting, split into sentences.

Speaking sentence by sentence lets the first one play while the next is still
being synthesized, so Jarvis starts talking sooner.
"""

import re

from app.core.text import ends_with_abbreviation, plain_punctuation

# Spoken forms of symbols a voice may read badly or not at all.
_SYMBOLS = (
    ("°C", " degrees Celsius"),
    ("°F", " degrees Fahrenheit"),
    ("°", " degrees"),
    ("&", " and "),
)

_CODE_BLOCK = re.compile(r"```.*?(```|$)", re.DOTALL)
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")  # [text](url) -> text
# A URL, but not the full stop, comma or bracket that follows it in the sentence.
_URL = re.compile(r"https?://\S*[^\s.,;:!?)\]}'\"]")
_LIST_MARK = re.compile(r"^\s*(?:[-*+•]|\d+[.)])\s+", re.MULTILINE)
_HEADING = re.compile(r"^\s*#+\s*", re.MULTILINE)
_EMPHASIS = re.compile(r"(\*\*|__|\*|`|~~)")
_SPACES = re.compile(r"\s+")

# A sentence ends at . ! or ? followed by a space, unless the word before the
# full stop is an abbreviation (see ends_with_abbreviation).
_HAS_WORD = re.compile(r"\w")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
MAX_SENTENCE_CHARS = 300


def speakable(text: str) -> str:
    """Remove markdown and URLs, so the voice reads words, not symbols."""
    text = _CODE_BLOCK.sub(" ", plain_punctuation(text))
    text = _LINK.sub(r"\1", text)
    text = _URL.sub("the link", text)
    # A list item or heading on its own line becomes its own sentence.
    text = _LIST_MARK.sub("\n", text)
    text = _HEADING.sub("\n", text)
    text = _EMPHASIS.sub("", text)
    # Lines with no letters or digits ("---", ":)") cannot be spoken: drop them.
    lines = [line.strip() for line in text.splitlines() if _HAS_WORD.search(line)]
    text = " ".join(line if line[-1] in ".!?:;," else f"{line}." for line in lines)
    for symbol, words in _SYMBOLS:
        text = text.replace(symbol, words)
    return _SPACES.sub(" ", text).strip()


def split_sentences(text: str) -> list[str]:
    """Split into sentences to speak one at a time. Very long sentences are cut
    at a comma, so no single piece takes long to synthesize."""
    pieces: list[str] = []
    for part in _SENTENCE_END.split(text.strip()):
        if not part:
            continue
        if pieces and ends_with_abbreviation(pieces[-1]):
            pieces[-1] = f"{pieces[-1]} {part}"
        else:
            pieces.append(part)
    return [chunk for piece in pieces for chunk in _cut_long(piece) if _HAS_WORD.search(chunk)]


def _cut_long(sentence: str) -> list[str]:
    if len(sentence) <= MAX_SENTENCE_CHARS:
        return [sentence]
    chunks: list[str] = []
    current = ""
    for clause in re.split(r"(?<=[,;:])\s+", sentence):
        if current and len(current) + len(clause) + 1 > MAX_SENTENCE_CHARS:
            chunks.append(current)
            current = clause
        else:
            current = f"{current} {clause}".strip()
    if current:
        chunks.append(current)
    return chunks
