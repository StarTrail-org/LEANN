"""The HTTP search handler must not block the server's event loop."""

import inspect
import threading
import time

import pytest
from leann import server


class _RouteRecorder:
    """Stands in for FastAPI so the handlers can be called without installing it."""

    def __init__(self, **_kwargs):
        self.handlers = {}

    def get(self, path, **_kwargs):
        return lambda handler: self.handlers.setdefault(path, handler)

    post = get


def test_search_handler_runs_off_the_event_loop_one_search_at_a_time(monkeypatch):
    running = 0
    peak = 0
    counter_lock = threading.Lock()

    class SlowSearcher:
        def __init__(self, index_path):
            pass

        def search(self, **_kwargs):
            nonlocal running, peak
            with counter_lock:
                running += 1
                peak = max(peak, running)
            time.sleep(0.05)
            with counter_lock:
                running -= 1
            return []

    monkeypatch.setattr(server, "_ensure_fastapi", lambda: (_RouteRecorder, RuntimeError, None))
    monkeypatch.setattr(server, "_resolve_index_path", lambda name: name)
    monkeypatch.setattr(server, "LeannSearcher", SlowSearcher)

    search = server.create_app().handlers["/indexes/{index_name}/search"]

    # FastAPI sends plain functions to its thread pool and awaits coroutines on the loop.
    assert not inspect.iscoroutinefunction(search)

    body = server.SearchRequest(query="hello")
    threads = [threading.Thread(target=search, args=("docs", body)) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert peak == 1


def test_health_answers_while_a_search_is_running(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    search_started = threading.Event()
    release_search = threading.Event()

    class BlockedSearcher:
        def __init__(self, index_path):
            pass

        def search(self, **_kwargs):
            search_started.set()
            release_search.wait(timeout=10)
            return []

    monkeypatch.setattr(server, "_resolve_index_path", lambda name: name)
    monkeypatch.setattr(server, "LeannSearcher", BlockedSearcher)

    # The context manager makes both requests share one event loop, as under uvicorn.
    with TestClient(server.create_app()) as client:
        search = threading.Thread(
            target=client.post,
            args=("/indexes/docs/search",),
            kwargs={"json": {"query": "hello"}},
        )
        search.start()
        try:
            assert search_started.wait(timeout=5)
            started = time.monotonic()
            assert client.get("/health").status_code == 200
            assert time.monotonic() - started < 5
        finally:
            release_search.set()
            search.join()
