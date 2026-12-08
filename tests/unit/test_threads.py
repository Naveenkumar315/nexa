import asyncio
import threading

import pytest

from app.core.threads import DaemonThreads, run_in_thread


def test_run_in_thread_runs_on_a_daemon_thread_and_returns_the_result():
    seen = {}

    def job(a, b):
        seen["thread"] = threading.current_thread()
        return a + b

    assert run_in_thread(job, 2, 3).result(timeout=5) == 5
    assert seen["thread"].daemon  # Ctrl+C never waits for a turn
    assert seen["thread"].name == "turn"


def test_run_in_thread_hands_exceptions_to_the_future():
    def job():
        raise RuntimeError("bug in a turn")

    with pytest.raises(RuntimeError, match="bug in a turn"):
        run_in_thread(job).result(timeout=5)


def test_daemon_threads_runs_jobs_with_keyword_arguments_on_named_daemon_threads():
    executor = DaemonThreads("edge-dns")
    thread = executor.submit(lambda *, x: (threading.current_thread(), x), x=7).result(5)
    assert thread[0].daemon
    assert thread[0].name == "edge-dns"
    assert thread[1] == 7


def test_daemon_threads_shutdown_does_not_wait_for_a_stuck_job():
    release = threading.Event()
    executor = DaemonThreads()
    future = executor.submit(release.wait, 10)
    executor.shutdown(wait=True)  # returns at once, the job still blocked
    assert not future.done()
    release.set()
    assert future.result(timeout=5) is True


def test_asyncio_lookups_run_on_daemon_threads_once_installed():
    async def lookup():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(DaemonThreads("dns"))
        return await loop.run_in_executor(None, threading.current_thread)

    assert asyncio.run(lookup()).daemon
