"""Word error rate (WER): the standard accuracy measure for speech-to-text."""

import unicodedata


def normalize_words(text: str) -> list[str]:
    """Lower-case words without punctuation, so "Open Chrome." equals "open chrome".

    Works on any script: only punctuation, symbols, separators and control
    characters split words, so Tamil vowel signs (combining marks) stay attached.
    """
    text = text.lower().replace("’", "'")  # curly apostrophe -> straight
    return "".join(
        " " if c != "'" and unicodedata.category(c)[0] in "PSZC" else c for c in text
    ).split()


def word_errors(reference: str, hypothesis: str) -> tuple[int, int]:
    """(substitutions + deletions + insertions, number of reference words)."""
    ref = normalize_words(reference)
    hyp = normalize_words(hypothesis)
    # Levenshtein distance over words, one row at a time.
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            current.append(
                min(
                    previous[j] + 1,  # deletion
                    current[j - 1] + 1,  # insertion
                    previous[j - 1] + (ref_word != hyp_word),  # substitution or match
                )
            )
        previous = current
    return previous[-1], len(ref)


def word_error_rate(reference: str, hypothesis: str) -> float:
    """0.0 is perfect. Can exceed 1.0 when the hypothesis adds many extra words."""
    errors, total = word_errors(reference, hypothesis)
    if total == 0:
        return 0.0 if errors == 0 else 1.0
    return errors / total
