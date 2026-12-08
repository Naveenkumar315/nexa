"""Small text helpers shared by the LLM output, the console and the voice."""

import re

# Typographic characters LLMs like to write, mapped to plain ones that every
# console and every voice handles. Code points keep this file pure ASCII.
_PLAIN = str.maketrans(
    {
        "\u00a0": " ",  # no-break space
        "\u202f": " ",  # narrow no-break space, as in "31 degrees"
        "\u2009": " ",  # thin space
        "\u200b": "",  # zero-width space
        "\u2010": "-",  # hyphen
        "\u2011": "-",  # non-breaking hyphen
        "\u2012": "-",  # figure dash
        "\u2013": "-",  # en dash
        "\u2014": " - ",  # em dash
        "\u2212": "-",  # minus sign
        "\u2018": "'",  # left single quote
        "\u2019": "'",  # right single quote
        "\u201c": '"',  # left double quote
        "\u201d": '"',  # right double quote
        "\u2026": "...",  # ellipsis
    }
)


def plain_punctuation(text: str) -> str:
    return text.translate(_PLAIN)


# Words whose dot does not end a sentence: "Dr. Rao", "Rs. 500".
ABBREVIATIONS = frozenset(
    {"mr", "mrs", "ms", "dr", "prof", "st", "vs", "approx", "rs", "inc", "ltd", "jr", "sr"}
)
_DOTTED = re.compile(r"(?:\w\.)+\w")  # "a.m", "e.g", "U.S"
# A sentence mark, closing quotes or brackets, then a space or the end of the text.
_SENTENCE_MARK = re.compile(r"[.!?][\"')\]]*(?=\s|$)")


def ends_with_abbreviation(piece: str) -> bool:
    """True if the dot at the end of piece belongs to an abbreviation or initial."""
    if not piece.endswith("."):
        return False
    word = piece[:-1].rsplit(" ", 1)[-1].casefold()
    return (
        word in ABBREVIATIONS
        or (len(word) == 1 and word.isalpha())
        or _DOTTED.fullmatch(word) is not None
    )


def last_whole_sentences(text: str) -> str:
    """Text up to its last real sentence end, or all of it if it has none.

    For a reply cut off mid-sentence. A dot inside "31.5", "example.com" or "Dr. Rao"
    is not a sentence end, and neither is a final "31." (it may be "31.5" cut short).
    """
    end = 0
    for match in _SENTENCE_MARK.finditer(text):
        mark = match.start()
        if text[mark] == "." and ends_with_abbreviation(text[: mark + 1]):
            continue
        if match.end() == len(text) and text[mark] == "." and text[mark - 1 : mark].isdigit():
            continue
        end = match.end()
    return text[:end] if end else text
