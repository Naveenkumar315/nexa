"""Try engines in order (cloud first, local last) until one succeeds.

Used for speech-to-text, the LLM and text-to-speech alike.
"""

import time
from collections.abc import Callable, Sequence
from typing import Generic, Protocol, TypeVar

from app.core.logging import get_logger
from app.core.service import ServiceError

log = get_logger(__name__)


class Named(Protocol):
    name: str


E = TypeVar("E", bound=Named)
R = TypeVar("R")


class FallbackChain(Generic[E]):
    """Runs a call on each engine in turn until one succeeds.

    An engine that fails with a cooldown is skipped until the cooldown ends, so an
    outage or a bad API key costs one slow request, not every request. The last
    engine is never skipped: it is the safety net.
    """

    def __init__(
        self,
        engines: Sequence[E],
        *,
        kind: str,
        error_type: type[ServiceError],
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not engines:
            raise ValueError(f"need at least one {kind} engine")
        self.engines = list(engines)
        self.kind = kind  # "stt", "llm" or "tts": prefixes the log events
        self.error_type = error_type
        self.name = "+".join(engine.name for engine in self.engines)
        self._clock = clock
        self._skip_until: dict[str, float] = {}

    def run(self, call: Callable[[E], R]) -> R:
        errors: list[ServiceError] = []
        last = len(self.engines) - 1

        for position, engine in enumerate(self.engines):
            now = self._clock()
            if position < last and self._skip_until.get(engine.name, 0.0) > now:
                log.debug(f"{self.kind}.engine_skipped", engine=engine.name)
                continue
            try:
                result = call(engine)
            except self.error_type as exc:
                errors.append(exc)
                if exc.cooldown_seconds:
                    self._skip_until[engine.name] = now + exc.cooldown_seconds
                log.warning(
                    f"{self.kind}.engine_failed",
                    engine=engine.name,
                    error=str(exc),
                    skip_seconds=exc.cooldown_seconds,
                )
                continue

            self._skip_until.pop(engine.name, None)
            if errors:
                log.info(
                    f"{self.kind}.fell_back", used=engine.name, failed=[e.engine for e in errors]
                )
            return result

        raise self.error_type(
            f"every {self.kind} engine failed: " + "; ".join(f"{e.engine}: {e}" for e in errors),
            engine=self.name,
        )
