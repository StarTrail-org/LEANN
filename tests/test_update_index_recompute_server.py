"""An update of a recompute HNSW index starts no embedding server.

#560 had the server that ``update_index()`` started load its model before ``index.add()`` fetched from it: FAISS
gives each fetch 30 s and aborts the process when a distance reply does not come. An update no longer inserts into
the graph. It embeds the new passages in the calling process and keeps them beside the graph, or rebuilds the graph
from vectors it has already computed, so nothing in an update waits on a server's model.
"""

import json
from pathlib import Path
from unittest.mock import patch

import leann.api as api
import numpy as np
import pytest
from leann.api import LeannBuilder
from leann.embedding_server_manager import EmbeddingServerManager

pytest.importorskip("leann_backend_hnsw")


def _embed(texts, *args, **kwargs):
    """Each text spells out its own 4-d embedding, as in tests/support/vector_text_hnsw_server.py."""
    return np.array([[float(v) for v in text.split(",")] for text in texts], dtype=np.float32)


def _builder() -> LeannBuilder:
    return LeannBuilder(backend_name="hnsw", dimensions=4, is_compact=False, is_recompute=True)


# Two passages added to a three-node graph pass the default share of 0.05, so that update rebuilds
# the graph; a share of 1.0 keeps them beside it.
@pytest.mark.parametrize(("share", "buffered"), [(None, 0), ("1.0", 2)], ids=["rebuild", "buffer"])
def test_update_index_starts_no_embedding_server(tmp_path, monkeypatch, share, buffered):
    if share is None:
        monkeypatch.delenv("LEANN_HNSW_REBUILD_SHARE", raising=False)
    else:
        monkeypatch.setenv("LEANN_HNSW_REBUILD_SHARE", share)

    index = tmp_path / "docs.leann"
    starts: list[str] = []

    def refuse_start(self, *args, **kwargs):
        starts.append(self.backend_module_name)
        raise RuntimeError("update_index() started an embedding server")

    with patch.object(api, "compute_embeddings", side_effect=_embed):
        builder = _builder()
        for text in ("1,0,0,0", "0,1,0,0", "0,0,1,0"):
            builder.add_text(text)
        builder.build_index(str(index))

        monkeypatch.setattr(EmbeddingServerManager, "start_server", refuse_start)
        updater = _builder()
        for text in ("0,0,0,1", "1,1,0,0"):
            updater.add_text(text)
        updater.update_index(str(index))

    assert starts == []
    meta = json.loads(Path(f"{index}.meta.json").read_text(encoding="utf-8"))
    assert meta["total_passages"] == 5
    assert (meta.get("side_state") or {}).get("buffered", 0) == buffered
