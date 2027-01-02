"""Regression tests for HTTP server index path validation and searcher cleanup."""

from __future__ import annotations

from pathlib import Path

import pytest
from leann import server


def _symlink_dir_or_skip(link: Path, target: Path) -> None:
    """Create a directory symlink, or skip where the OS does not allow it.

    Windows raises WinError 1314 unless Developer Mode is on or the shell is elevated.
    """
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError as exc:
        pytest.skip(f"cannot create symlinks here: {exc}")


class _RouteRecorder:
    """Minimal stand-in for FastAPI to exercise handlers without FastAPI."""

    def __init__(self, **_kwargs):
        self.handlers = {}

    def get(self, path, **_kwargs):
        return lambda handler: self.handlers.setdefault(path, handler)

    post = get


class _StubHTTPRequestError(Exception):
    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


def _create_dummy_index(index_dir: Path) -> Path:
    index_dir.mkdir(parents=True, exist_ok=True)
    meta_file = index_dir / "documents.leann.meta.json"
    meta_file.write_text('{"backend_name": "hnsw"}', encoding="utf-8")
    return index_dir / "documents.leann"


@pytest.mark.parametrize(
    "bad_name",
    [
        "",
        ".",
        "..",
        "../outside",
        "../../outside",
        "nested/index",
        "nested\\index",
        "bad\x00name",
    ],
)
def test_resolve_index_path_rejects_traversal_names(tmp_path, monkeypatch, bad_name):
    project_dir = tmp_path / "project"
    indexes_dir = project_dir / ".leann" / "indexes"
    indexes_dir.mkdir(parents=True)
    _create_dummy_index(project_dir / ".leann" / "outside")
    _create_dummy_index(tmp_path / "outside")

    monkeypatch.chdir(project_dir)

    with pytest.raises(ValueError, match="Invalid index name"):
        server._resolve_index_path(bad_name)


def test_resolve_index_path_rejects_absolute_path(tmp_path, monkeypatch):
    project_dir = tmp_path / "project"
    (project_dir / ".leann" / "indexes").mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    _create_dummy_index(outside_dir)

    monkeypatch.chdir(project_dir)

    with pytest.raises(ValueError, match="Invalid index name"):
        server._resolve_index_path(str(outside_dir))


def test_resolve_index_path_rejects_symlink_outside_indexes_dir(tmp_path, monkeypatch):
    project_dir = tmp_path / "project"
    indexes_dir = project_dir / ".leann" / "indexes"
    indexes_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    _create_dummy_index(outside_dir)
    _symlink_dir_or_skip(indexes_dir / "escaped", outside_dir)

    monkeypatch.chdir(project_dir)

    with pytest.raises(ValueError, match="Invalid index name"):
        server._resolve_index_path("escaped")


def test_resolve_index_path_allows_valid_index(tmp_path, monkeypatch):
    project_dir = tmp_path / "project"
    expected = _create_dummy_index(project_dir / ".leann" / "indexes" / "docs")

    monkeypatch.chdir(project_dir)

    assert Path(server._resolve_index_path("docs")).resolve() == expected.resolve()


def test_search_handler_returns_400_for_invalid_index_name(tmp_path, monkeypatch):
    project_dir = tmp_path / "project"
    (project_dir / ".leann" / "indexes").mkdir(parents=True)
    _create_dummy_index(project_dir / ".leann" / "outside")
    monkeypatch.chdir(project_dir)

    instantiated = False

    class UnexpectedSearcher:
        def __init__(self, index_path):
            nonlocal instantiated
            instantiated = True

    monkeypatch.setattr(
        server, "_ensure_fastapi", lambda: (_RouteRecorder, _StubHTTPRequestError, None)
    )
    monkeypatch.setattr(server, "LeannSearcher", UnexpectedSearcher)

    search = server.create_app().handlers["/indexes/{index_name}/search"]
    with pytest.raises(_StubHTTPRequestError) as exc_info:
        search("../outside", server.SearchRequest(query="secret"))

    assert exc_info.value.status_code == 400
    assert not instantiated


def test_search_endpoint_returns_400_over_http(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    project_dir = tmp_path / "project"
    indexes_dir = project_dir / ".leann" / "indexes"
    indexes_dir.mkdir(parents=True)
    outside_dir = tmp_path / "outside"
    _create_dummy_index(outside_dir)
    _symlink_dir_or_skip(indexes_dir / "escaped", outside_dir)
    monkeypatch.chdir(project_dir)

    with TestClient(server.create_app()) as client:
        resp_backslash = client.post("/indexes/..%5Coutside/search", json={"query": "hello"})
        assert resp_backslash.status_code == 400
        resp_symlink = client.post("/indexes/escaped/search", json={"query": "hello"})
        assert resp_symlink.status_code == 400


def test_search_handler_calls_cleanup_on_success_and_error(monkeypatch):
    cleanup_calls = []

    class TrackingSearcher:
        def __init__(self, index_path):
            self.index_path = index_path

        def search(self, **kwargs):
            if kwargs.get("query") == "boom":
                raise RuntimeError("search failed")
            return []

        def cleanup(self):
            cleanup_calls.append(self.index_path)

    monkeypatch.setattr(
        server, "_ensure_fastapi", lambda: (_RouteRecorder, _StubHTTPRequestError, None)
    )
    monkeypatch.setattr(server, "_resolve_index_path", lambda name: f"/fake/{name}")
    monkeypatch.setattr(server, "LeannSearcher", TrackingSearcher)

    search = server.create_app().handlers["/indexes/{index_name}/search"]

    assert search("docs", server.SearchRequest(query="ok")) == []
    assert cleanup_calls == ["/fake/docs"]

    with pytest.raises(RuntimeError, match="search failed"):
        search("docs", server.SearchRequest(query="boom"))

    assert cleanup_calls == ["/fake/docs", "/fake/docs"]
