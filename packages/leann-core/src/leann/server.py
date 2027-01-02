"""
Minimal HTTP API server for LEANN.

This exposes LEANN indexes over HTTP so clients can:
- List available indexes
- Run semantic search against an index

The design intentionally keeps dependencies optional:
- FastAPI + pydantic are imported lazily inside `create_app()`
- uvicorn is imported lazily inside `serve_async()` (and `main()` calls that)

This way, core LEANN usage is unaffected unless you actually run the server.
"""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel as _BaseModel
from pydantic import Field as _Field

from .api import LeannSearcher
from .cli import LeannCLI


class SearchRequest(_BaseModel):
    query: str
    # Bounds mirror LeannSearcher.search(): counts are positive, and
    # prune_ratio is documented there as a ratio in 0.0-1.0. Without them a
    # negative top_k reaches the BM25 query as LIMIT -1 (every match) and an
    # out-of-range prune_ratio or unknown strategy reaches the backend.
    top_k: int = _Field(default=5, ge=1)
    complexity: int = _Field(default=64, ge=1)
    beam_width: int = _Field(default=1, ge=1)
    prune_ratio: float = _Field(default=0.0, ge=0.0, le=1.0)
    recompute_embeddings: bool = True
    pruning_strategy: Literal["global", "local", "proportional"] = "global"
    use_grep: bool = False
    # Same shape as LeannSearcher.search(): {"field": {"operator": value}}.
    metadata_filters: dict[str, dict[str, Any]] | None = None
    # 1.0 = pure vector search, 0.0 = pure BM25, in between = hybrid.
    vector_weight: float = _Field(default=1.0, ge=0.0, le=1.0)


class SearchResultModel(_BaseModel):
    id: str
    score: float
    text: str
    metadata: dict[str, Any]


def _ensure_fastapi():
    """Lazy import FastAPI and Pydantic, with a clear error if missing."""
    try:
        from fastapi import FastAPI, HTTPException
        from pydantic import BaseModel
    except ImportError as e:  # pragma: no cover - dependency error path
        raise RuntimeError(
            "FastAPI and pydantic are required for the LEANN HTTP server.\n"
            "Install them with:\n\n"
            "  uv pip install 'fastapi>=0.115' 'pydantic>=2' 'uvicorn[standard]'\n"
        ) from e

    return FastAPI, HTTPException, BaseModel


def _validate_index_name(index_name: str, indexes_dir: Path) -> None:
    """Validate that an HTTP index name stays strictly within ``indexes_dir``."""
    if (
        not index_name
        or index_name in {".", ".."}
        or "/" in index_name
        or "\\" in index_name
        or "\x00" in index_name
    ):
        raise ValueError(f"Invalid index name: {index_name!r}")

    indexes_root = indexes_dir.resolve()
    candidate_dir = (indexes_dir / index_name).resolve()
    if candidate_dir == indexes_root or not candidate_dir.is_relative_to(indexes_root):
        raise ValueError(f"Invalid index name: {index_name!r}")


def _resolve_index_path(index_name: str) -> str:
    """
    Resolve an index path for the HTTP server.

    For now we use the same convention as the CLI:
    - Look in the current project's `.leann/indexes/<name>/documents.leann`.

    This keeps behavior predictable when running `leann serve` from a project root.
    """
    cli = LeannCLI()
    _validate_index_name(index_name, cli.indexes_dir)
    index_path = cli.get_index_path(index_name)
    if not cli.index_exists(index_name):
        raise FileNotFoundError(
            f"Index '{index_name}' not found in current project. "
            f"Build it with: leann build {index_name} --docs ./your_docs"
        )
    return index_path


def _list_current_project_indexes() -> list[dict[str, Any]]:
    """
    Return machine-readable index metadata for the current project.

    This mirrors `LeannCLI.list_indexes()` but only for the current project
    and without printing to stdout.
    """
    cli = LeannCLI()
    current_path = Path.cwd()
    indexes: list[dict[str, Any]] = []

    for idx in cli._discover_indexes_in_project(current_path):
        # `idx` includes keys like: name, type (cli/app), status, size_mb
        indexes.append(
            {
                "name": idx.get("name", ""),
                "type": idx.get("type", "cli"),
                "status": idx.get("status", ""),
                "size_mb": idx.get("size_mb", 0.0),
                "project_path": str(current_path),
            }
        )

    return indexes


def create_app():
    """
    Create and return a FastAPI application exposing LEANN as a simple vector DB.

    Endpoints:
    - GET  /health                     -> basic health check
    - GET  /indexes                    -> list indexes in current project
    - POST /indexes/{name}/search      -> semantic search
    """

    FastAPI, HTTPException, BaseModel = _ensure_fastapi()

    app = FastAPI(
        title="LEANN Vector DB Server",
        description=(
            "HTTP API for querying LEANN indexes.\n\n"
            "This is a minimal first version focused on search. "
            "Run it from a project root where `.leann/indexes` exists."
        ),
        version="0.1.0",
    )

    # Searches run one at a time: each one may start or attach to the embedding
    # server on the same port, which is not safe to do from several threads at once.
    search_lock = threading.Lock()

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/indexes")
    async def list_indexes() -> list[dict[str, Any]]:
        """
        List indexes for the current project (the working directory where the server runs).
        """
        return _list_current_project_indexes()

    @app.post("/indexes/{index_name}/search", response_model=list[SearchResultModel])
    def search_index(index_name: str, body: SearchRequest):
        """
        Run semantic search against an existing LEANN index.

        A plain ``def`` on purpose: loading the index and searching block, so FastAPI
        must run this in its thread pool to keep the event loop free for other requests.
        """
        try:
            index_path = _resolve_index_path(index_name)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e
        except FileNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e)) from e

        with search_lock:
            searcher = LeannSearcher(index_path=index_path)
            try:
                results = searcher.search(
                    query=body.query,
                    top_k=body.top_k,
                    complexity=body.complexity,
                    beam_width=body.beam_width,
                    prune_ratio=body.prune_ratio,
                    recompute_embeddings=body.recompute_embeddings,
                    pruning_strategy=body.pruning_strategy,
                    use_grep=body.use_grep,
                    metadata_filters=body.metadata_filters,
                    vector_weight=body.vector_weight,
                )
            finally:
                cleanup = getattr(searcher, "cleanup", None)
                if callable(cleanup):
                    cleanup()

        # Normalize into JSON-serializable structures
        return [
            SearchResultModel(
                id=r.id,
                score=float(r.score),
                text=r.text,
                metadata=dict(r.metadata or {}),
            )
            for r in results
        ]

    return app


async def serve_async() -> None:
    """
    Run the HTTP server on the current asyncio event loop.

    Use this from async contexts (e.g. ``leann serve``, which runs under
    ``asyncio.run()``). Do not use ``uvicorn.run()`` there: it starts its own
    loop and raises "Cannot run the event loop while another loop is running".
    """
    try:
        import uvicorn
    except ImportError as e:  # pragma: no cover - dependency error path
        raise RuntimeError(
            "uvicorn is required to run the LEANN HTTP server.\n"
            "Install it with:\n\n"
            "  uv pip install 'uvicorn[standard]'\n"
        ) from e

    app = create_app()
    host = os.getenv("LEANN_SERVER_HOST", "127.0.0.1")
    port = int(os.getenv("LEANN_SERVER_PORT", "8000"))
    config = uvicorn.Config(app, host=host, port=port)
    server = uvicorn.Server(config)
    await server.serve()


def main() -> None:
    """
    Entrypoint to run the HTTP server with uvicorn.

    Example:
        uv run python -m leann.server
        # or:
        leann serve
    """
    asyncio.run(serve_async())


if __name__ == "__main__":  # pragma: no cover
    main()
