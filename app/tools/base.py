"""Tools the LLM can call: a name, a description, a JSON schema and a function.

Plain functions with JSON-schema arguments, so the same tools can later be handed
to the LangGraph agents (Phase 4) without rewriting them.
"""

import inspect
import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from app.core.logging import get_logger

log = get_logger(__name__)


class ToolError(Exception):
    """A tool could not do its job. The message is shown to the LLM, so it should
    say what went wrong in words the LLM can pass on to the user."""


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema of the keyword arguments
    run: Callable[..., str]

    def spec(self) -> dict[str, Any]:
        """The OpenAI-format definition sent to the model."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolBox:
    def __init__(self, tools: Sequence[Tool] = ()) -> None:
        self._tools = {tool.name: tool for tool in tools}

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def call(self, name: str, arguments: str) -> str:
        """Run a tool the model asked for. Never raises: a failure is returned as
        text, so the model can tell the user instead of the turn crashing."""
        tool = self._tools.get(name)
        if tool is None:
            return f"Error: there is no tool called {name!r}."
        try:
            kwargs = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            return f"Error: the arguments for {name} were not valid JSON."
        if not isinstance(kwargs, dict):
            return f"Error: the arguments for {name} must be a JSON object."

        try:
            inspect.signature(tool.run).bind(**kwargs)
        except TypeError as exc:
            # Wrong or missing argument names from the model.
            log.warning("tool.bad_arguments", tool=name, error=str(exc))
            return f"Error: wrong arguments for {name}: {exc}"

        try:
            result = tool.run(**kwargs)
        except ToolError as exc:
            log.warning("tool.failed", tool=name, error=str(exc))
            return f"Error: {exc}"
        except Exception as exc:  # a tool bug must not end the conversation
            log.exception("tool.crashed", tool=name)
            return f"Error: {name} failed unexpectedly ({type(exc).__name__})."
        log.info("tool.called", tool=name, arguments=kwargs)
        return result
