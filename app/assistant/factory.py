"""Build Jarvis's brain from settings: the chat model plus its tools."""

from app.assistant.brain import Brain
from app.core.config import Settings, get_settings
from app.llm.factory import build_chat
from app.tools.base import ToolBox
from app.tools.weather import WeatherService


def build_brain(settings: Settings | None = None) -> Brain:
    s = settings or get_settings()
    tools = ToolBox([WeatherService(home_city=s.home_city).tool()])
    return Brain(
        build_chat(s),
        tools,
        home_city=s.home_city,
        history_turns=s.chat_history_turns,
        forget_after_seconds=s.chat_forget_after_minutes * 60,
    )
