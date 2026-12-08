import pytest

from app.stt.metrics import normalize_words, word_error_rate, word_errors


def test_normalize_ignores_case_and_punctuation():
    assert normalize_words("Open Chrome, please!") == ["open", "chrome", "please"]
    assert normalize_words("What's up?") == ["what's", "up"]
    assert normalize_words("Node.js and Fast-API") == ["node", "js", "and", "fast", "api"]


def test_normalize_keeps_other_scripts_and_curly_apostrophes():
    assert normalize_words("நாளைக்கு மழை வருமா?") == ["நாளைக்கு", "மழை", "வருமா"]
    assert normalize_words("Café, naïve") == ["café", "naïve"]
    assert normalize_words("What\u2019s up") == ["what's", "up"]


def test_different_tamil_sentences_are_not_a_perfect_match():
    assert word_error_rate("நாளைக்கு மழை", "இன்று வெயில்") == 1.0


def test_identical_text_has_no_errors():
    assert word_error_rate("Open file explorer.", "open file explorer") == 0.0


@pytest.mark.parametrize(
    ("hypothesis", "errors"),
    [
        ("set a timer for ten minutes", 0),
        ("set a time for ten minutes", 1),  # substitution
        ("set timer for ten minutes", 1),  # deletion
        ("set a timer for ten minutes now", 1),  # insertion
        ("", 6),
    ],
)
def test_counts_each_kind_of_error(hypothesis, errors):
    assert word_errors("Set a timer for ten minutes", hypothesis) == (errors, 6)


def test_rate_is_errors_over_reference_words():
    assert word_error_rate("find jobs in chennai", "find jobs in channel") == 0.25


def test_empty_reference():
    assert word_error_rate("", "") == 0.0
    assert word_error_rate("", "noise") == 1.0
