"""Ask Jarvis's brain one question, in text: python -m app.llm "What is LangGraph?"

Uses the same model, prompt and tools as the voice assistant, without the audio.
"""

import sys

from app.assistant.factory import build_brain
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.llm.base import LLMError


def main() -> None:
    settings = get_settings()
    configure_logging(settings.log_level)
    question = " ".join(sys.argv[1:]) or "Hello! Who are you?"
    try:
        brain = build_brain(settings)
        reply = brain.reply(question)
    except (RuntimeError, LLMError) as exc:
        print(f"Error: {exc}")
        raise SystemExit(1) from exc

    tools = f", tools: {', '.join(reply.tools_used)}" if reply.tools_used else ""
    print(f"\nYou:    {question}\nJarvis: {reply.text}\n")
    print(f"({reply.engine}, {reply.llm_seconds:.2f}s{tools})")


if __name__ == "__main__":
    main()
