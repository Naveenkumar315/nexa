"""Daemon threads for work that must never keep the process alive after Ctrl+C."""

import threading
from collections.abc import Callable
from concurrent.futures import Executor, Future


def run_in_thread(fn: Callable, *args, name: str = "turn") -> Future:
    """Run fn(*args) on its own daemon thread and return its future.

    A fresh thread per call, so a job stuck on a slow network call never delays
    the next one. Daemon, so Ctrl+C never waits for it either.
    """
    future: Future = Future()

    def run() -> None:
        if not future.set_running_or_notify_cancel():
            return
        try:
            future.set_result(fn(*args))
        except BaseException as exc:  # noqa: BLE001 - handed to whoever reads the future
            future.set_exception(exc)

    threading.Thread(target=run, name=name, daemon=True).start()
    return future


class DaemonThreads(Executor):
    """An executor whose jobs run on daemon threads and that never waits on shutdown.

    asyncio's default executor uses ordinary threads, which Python joins at exit: a
    DNS lookup stuck on a dead network would then hold up Ctrl+C until it times out.
    """

    def __init__(self, name: str = "worker") -> None:
        self.name = name

    def submit(self, fn: Callable, /, *args, **kwargs) -> Future:
        return run_in_thread(lambda: fn(*args, **kwargs), name=self.name)

    def shutdown(self, wait: bool = True, *, cancel_futures: bool = False) -> None:
        """Nothing to wait for: leftover jobs die with the process."""
