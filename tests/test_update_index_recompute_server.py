"""``update_index()`` must not let FAISS reach a recompute server that is still loading its model.

``index.add()`` fetches from the embedding server with a 30 s timeout per reply and aborts the process when a
distance reply does not come. A warmed-up server loads its model before it binds its port, inside
``start_server()``'s 120 s readiness wait, so the first fetch is answered at once.
"""

import json
import os
import sys
import time
from pathlib import Path
from unittest.mock import patch

import leann.api as api
import numpy as np
import pytest
from leann.api import LeannBuilder
from leann.embedding_server_manager import EmbeddingServerManager

pytest.importorskip("leann_backend_hnsw")

# Long enough that a server without warm-up is still loading when start_server() returns.
MODEL_LOAD_SECONDS = 2.0


def _embed(texts, *args, **kwargs):
    """Each text spells out its own 4-d embedding, as in tests/support/vector_text_hnsw_server.py."""
    return np.array([[float(v) for v in text.split(",")] for text in texts], dtype=np.float32)


def _builder() -> LeannBuilder:
    return LeannBuilder(backend_name="hnsw", dimensions=4, is_compact=False, is_recompute=True)


@pytest.mark.skipif(
    sys.platform in ("darwin", "win32"),
    reason="On macOS and Windows runners the native ``index.add()`` call that ``update_index()`` "
    "makes aborts inside the FAISS bindings, taking the whole pytest session with it.",
)
def test_update_index_server_loads_its_model_before_index_add(tmp_path, monkeypatch):
    support = str(Path(__file__).resolve().parent / "support")
    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", support + (os.pathsep + existing if existing else ""))
    loaded_file = tmp_path / "model_loaded_at"
    monkeypatch.setenv("LEANN_TEST_MODEL_LOAD_SECONDS", str(MODEL_LOAD_SECONDS))
    monkeypatch.setenv("LEANN_TEST_MODEL_LOADED_FILE", str(loaded_file))

    ready_at: list[float] = []

    class RecordingManager(EmbeddingServerManager):
        def start_server(self, *args, **kwargs):
            started = super().start_server(*args, **kwargs)
            ready_at.append(time.time())
            return started

    monkeypatch.setattr(
        api,
        "EmbeddingServerManager",
        lambda backend_module_name: RecordingManager("slow_model_hnsw_server"),
    )

    index = tmp_path / "docs.leann"
    with patch.object(api, "compute_embeddings", side_effect=_embed):
        builder = _builder()
        for text in ("1,0,0,0", "0,1,0,0", "0,0,1,0"):
            builder.add_text(text)
        builder.build_index(str(index))

        updater = _builder()
        for text in ("0,0,0,1", "1,1,0,0"):
            updater.add_text(text)
        updater.update_index(str(index))

    # The slow first embedding finished before start_server() returned, so the first fetch that
    # index.add() made was answered at once rather than after the model load.
    assert ready_at, "update_index() did not start an embedding server"
    assert float(loaded_file.read_text()) <= ready_at[0]

    meta = json.loads(Path(f"{index}.meta.json").read_text(encoding="utf-8"))
    assert meta["total_passages"] == 5
