"""The HTTP search request must expose the same retrieval options as LeannSearcher.search()."""

import pytest
from leann import server
from pydantic import ValidationError


class _RouteRecorder:
    """Stands in for FastAPI so the handlers can be called without installing it."""

    def __init__(self, **_kwargs):
        self.handlers = {}

    def get(self, path, **_kwargs):
        return lambda handler: self.handlers.setdefault(path, handler)

    post = get


@pytest.fixture
def search_handler(monkeypatch):
    calls = []

    class RecordingSearcher:
        def __init__(self, index_path):
            pass

        def search(self, **kwargs):
            calls.append(kwargs)
            return []

    monkeypatch.setattr(server, "_ensure_fastapi", lambda: (_RouteRecorder, RuntimeError, None))
    monkeypatch.setattr(server, "_resolve_index_path", lambda name: name)
    monkeypatch.setattr(server, "LeannSearcher", RecordingSearcher)
    return server.create_app().handlers["/indexes/{index_name}/search"], calls


def test_metadata_filters_and_vector_weight_reach_the_searcher(search_handler):
    handler, calls = search_handler
    filters = {"chapter": {"<=": 5}, "tags": {"in": ["fiction", "drama"]}}

    handler("docs", server.SearchRequest(query="q", metadata_filters=filters, vector_weight=0.4))

    assert calls[0]["metadata_filters"] == filters
    assert calls[0]["vector_weight"] == 0.4


def test_defaults_keep_the_previous_behaviour(search_handler):
    handler, calls = search_handler

    handler("docs", server.SearchRequest(query="q"))

    assert calls[0]["metadata_filters"] is None
    assert calls[0]["vector_weight"] == 1.0


@pytest.mark.parametrize("weight", [-0.1, 1.5])
def test_vector_weight_outside_zero_to_one_is_rejected(weight):
    with pytest.raises(ValidationError):
        server.SearchRequest(query="q", vector_weight=weight)
