import pytest

from app.stt.cleanup import clean_transcript, is_prompt_echo, strip_wake_phrase

PROMPT = "Jarvis, Arya, Tyrion, Varys, Sam, Bran, Hodor. LangGraph, FastAPI, React."


@pytest.mark.parametrize(
    ("raw", "command"),
    [
        # seen in real recordings
        ("Hey Jarvis.", ""),
        ("Hey Jaros.", ""),
        ("Hey, Jarvis.", ""),
        # wake phrase followed by a command
        ("Hey Jarvis, open Chrome.", "Open Chrome."),
        ("OK Javis, what's the news?", "What's the news?"),
        ("Jarvis, open LinkedIn", "Open LinkedIn"),
        ("Hey Jarvis. Hey Jarvis, play music", "Play music"),
        ("Hey Jarvis!", ""),
        # without punctuation the name may be a real word: keep everything
        ("hey jarvis set a timer", "hey jarvis set a timer"),
        ("Jarvis open LinkedIn", "Jarvis open LinkedIn"),
        # ordinary commands that start with a filler word (found in review)
        ("Okay, revise the last email.", "Okay, revise the last email."),
        ("Okay, Harris Jayaraj songs on YouTube.", "Okay, Harris Jayaraj songs on YouTube."),
        ("Okay, Paris weather for tomorrow.", "Okay, Paris weather for tomorrow."),
        ("Okay, Java or Python, which is faster?", "Okay, Java or Python, which is faster?"),
        ("Okay, Java, or Python?", "Okay, Java, or Python?"),
        ("Okay, Ravi's birthday is on Friday.", "Okay, Ravi's birthday is on Friday."),
        ("Hi, Arvind's email, read it out.", "Hi, Arvind's email, read it out."),
        ("Hey, Davis report please", "Hey, Davis report please"),
        ("Okay, Mars rover news", "Okay, Mars rover news"),
        # other things that must be left alone
        ("Open file explorer", "Open file explorer"),
        ("Hey, what time is it?", "Hey, what time is it?"),
        ("Hey Jack, call me later", "Hey Jack, call me later"),
        ("Jars of honey on the list", "Jars of honey on the list"),
        ("Ask Tyrion to ask Jarvis.", "Ask Tyrion to ask Jarvis."),
        ("5 minutes, Jarvis.", "5 minutes, Jarvis."),
        # other scripts: "Jarvis" at the end is not at the start (found in review)
        ("நாளைக்கு மழை வருமா Jarvis?", "நாளைக்கு மழை வருமா Jarvis?"),
        ("कल का मौसम कैसा रहेगा, Jarvis?", "कल का मौसम कैसा रहेगा, Jarvis?"),
        ("", ""),
        ("...", "..."),
    ],
)
def test_strip_wake_phrase(raw, command):
    assert strip_wake_phrase(raw) == command


def test_prompt_echo_is_detected():
    assert is_prompt_echo("Arya, Tyrion, Varys.", PROMPT)
    assert is_prompt_echo("langgraph fastapi react", PROMPT)


def test_real_commands_are_not_prompt_echo():
    assert not is_prompt_echo("Arya", PROMPT)  # too short to judge: keep it
    assert not is_prompt_echo("Ask Arya to find jobs", PROMPT)
    assert not is_prompt_echo("Tyrion Arya Bran", PROMPT)  # not in prompt order
    assert not is_prompt_echo("Arya, Tyrion, Varys.", None)


def test_code_mixed_command_is_not_prompt_echo():
    # Tamil/Hindi words break the match even when the English words are in the prompt.
    assert not is_prompt_echo("LangGraph, FastAPI, React பற்றி சொல்லு", PROMPT)
    assert not is_prompt_echo("LangGraph FastAPI React के बारे में बताओ", PROMPT)


def test_clean_transcript_combines_both():
    assert clean_transcript("Arya, Tyrion, Varys.", PROMPT) == ""
    assert clean_transcript("Hey Jarvis, ask Arya for jobs", PROMPT) == "Ask Arya for jobs"
