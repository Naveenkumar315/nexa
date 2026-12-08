import pytest

from app.core.text import plain_punctuation
from app.tts.text import MAX_SENTENCE_CHARS, speakable, split_sentences

# Typographic characters, by code point so this file stays ASCII.
LDQ, RDQ, RSQ = chr(0x201C), chr(0x201D), chr(0x2019)
EM, EN, MINUS, ELLIPSIS = chr(0x2014), chr(0x2013), chr(0x2212), chr(0x2026)
NBSP, NNBSP, THIN, ZWSP = chr(0x00A0), chr(0x202F), chr(0x2009), chr(0x200B)
DEG = chr(0x00B0)

# --- plain_punctuation -------------------------------------------------------


def test_plain_punctuation_maps_typographic_characters_to_ascii():
    fancy = f"{LDQ}Hi{RDQ} {EM} it{RSQ}s 5{EN}6{ELLIPSIS} {MINUS} 2{NBSP}kg{NNBSP}x{THIN}y{ZWSP}z"
    assert plain_punctuation(fancy) == '"Hi"  -  it\'s 5-6... - 2 kg x yz'


def test_plain_punctuation_leaves_plain_text_alone():
    text = "Plain ASCII: 'quotes', \"doubles\", a-b ... done!"
    assert plain_punctuation(text) == text


# --- speakable ---------------------------------------------------------------


def test_speakable_strips_bold_italics_strike_and_inline_code():
    assert speakable("**Bold**, __also__, *it*, ~~gone~~ and `ls -la` here") == (
        "Bold, also, it, gone and ls -la here."
    )


def test_speakable_drops_fenced_code_blocks():
    assert speakable("Run this:\n```python\nprint('hi')\n```\nDone") == "Run this: Done."


def test_speakable_drops_unclosed_code_block_to_the_end():
    assert speakable("Try this:\n```\nrm -rf /") == "Try this:"


def test_speakable_turns_headings_and_list_items_into_sentences():
    text = "# Weather today\n- Sunny\n* Warm\n+ Dry\n1. Light wind\n2) No rain"
    assert speakable(text) == "Weather today. Sunny. Warm. Dry. Light wind. No rain."


def test_speakable_keeps_existing_end_punctuation_on_lines():
    assert speakable("Hello!\nReally?\nYes.\nList:\nend") == "Hello! Really? Yes. List: end."


def test_speakable_markdown_link_becomes_its_text():
    assert speakable("Read [the docs](https://example.com/a?b=1) first") == "Read the docs first."


def test_speakable_bare_url_becomes_the_link():
    assert speakable("Details at https://example.com/path?q=1 for you") == (
        "Details at the link for you."
    )
    assert "http" not in speakable("see http://a.b and https://c.d too")


def test_speakable_reads_temperatures_and_ampersand():
    assert speakable(f"It is 31{DEG}C & sunny") == "It is 31 degrees Celsius and sunny."
    assert speakable(f"Oven at 350{DEG}F") == "Oven at 350 degrees Fahrenheit."
    assert speakable(f"Turn 90{DEG} right") == "Turn 90 degrees right."


def test_speakable_normalises_typographic_dashes_and_quotes():
    fancy = f"Chennai {EM} 31{EN}33 {LDQ}hot{RDQ}, it{RSQ}s fine"
    assert speakable(fancy) == 'Chennai - 31-33 "hot", it\'s fine.'


def test_speakable_collapses_whitespace_and_blank_lines():
    assert speakable("  one   two \n\n\n   three  ") == "one two. three."


def test_speakable_of_nothing_is_empty():
    assert speakable("") == ""
    assert speakable("   \n\n  ") == ""
    assert speakable("**\n``") == ""


def test_speakable_url_at_end_of_sentence_keeps_the_full_stop():
    assert speakable("Go to https://example.com. It is free.") == ("Go to the link. It is free.")


# --- split_sentences ---------------------------------------------------------


def test_split_on_full_stop_exclamation_and_question_mark():
    assert split_sentences("Hi there. How are you? Great! Bye") == [
        "Hi there.",
        "How are you?",
        "Great!",
        "Bye",
    ]


def test_split_ignores_surrounding_whitespace():
    assert split_sentences("  One.   Two.\n\nThree.  ") == ["One.", "Two.", "Three."]


def test_split_empty_text_gives_no_sentences():
    assert split_sentences("") == []
    assert split_sentences("   \n ") == []


@pytest.mark.parametrize(
    "text",
    [
        "Dr. Rao will see you now.",
        "Mr. and Mrs. Smith arrived.",
        "Bring fruit, e.g. apples and pears.",
        "Use plain text, i.e. no markdown.",
        "J. K. Rowling wrote it.",
        "Pi is roughly 3.14 and e is 2.72 today.",
        "Version 3.5 is out.",
    ],
)
def test_split_does_not_cut_after_abbreviations_initials_or_decimals(text):
    assert split_sentences(f"{text} Next one.") == [text, "Next one."]


def test_split_long_sentence_is_cut_at_commas_within_limit():
    clause = "the weather in Chennai is warm and humid with a light breeze"  # 59 chars
    sentence = ", ".join([clause] * 12) + "."
    assert len(sentence) > MAX_SENTENCE_CHARS

    pieces = split_sentences(sentence)

    assert len(pieces) > 1
    assert all(len(piece) <= MAX_SENTENCE_CHARS for piece in pieces)
    assert " ".join(pieces) == sentence  # nothing lost or reordered
    assert all(piece.endswith(",") for piece in pieces[:-1])


def test_split_long_sentence_also_cuts_at_semicolons_and_colons():
    part = "x" * 150
    sentence = f"{part}; {part}: {part}."
    pieces = split_sentences(sentence)
    assert pieces == [f"{part};", f"{part}:", f"{part}."]


def test_split_single_clause_longer_than_limit_is_kept_whole():
    huge = "word " * 80  # 400 chars, no commas
    sentence = huge.strip() + ", short end."
    pieces = split_sentences(sentence)
    assert pieces == [huge.strip() + ",", "short end."]
    assert len(pieces[0]) > MAX_SENTENCE_CHARS


def test_split_sentence_at_exactly_the_limit_is_not_cut():
    sentence = ("a, " * 100)[: MAX_SENTENCE_CHARS - 1] + "."
    assert len(sentence) == MAX_SENTENCE_CHARS
    assert split_sentences(sentence) == [sentence]


def test_speakable_then_split_gives_one_sentence_per_list_item():
    reply = f"**Today:**\n- 31{DEG}C & sunny\n- Light wind"
    assert split_sentences(speakable(reply)) == [
        "Today: 31 degrees Celsius and sunny.",
        "Light wind.",
    ]


# --- review regressions ------------------------------------------------------


def test_symbol_only_lines_are_not_spoken():
    assert split_sentences(speakable("Here is a draft.\n---\nDear Sir, hello.")) == [
        "Here is a draft.",
        "Dear Sir, hello.",
    ]
    assert split_sentences(speakable("Sure!\n:)")) == ["Sure!"]
    assert split_sentences("...") == []


@pytest.mark.parametrize(
    ("text", "pieces"),
    [
        ("Rain is likely after 4 p.m. tomorrow.", ["Rain is likely after 4 p.m. tomorrow."]),
        ("It costs Rs. 500. Okay.", ["It costs Rs. 500.", "Okay."]),
        ("The U.S. is big.", ["The U.S. is big."]),
        ("The answer is no. I checked.", ["The answer is no.", "I checked."]),
    ],
)
def test_common_abbreviations_do_not_end_a_sentence(text, pieces):
    assert split_sentences(text) == pieces
