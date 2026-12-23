"""Passages recomputed at search time get the document template the index was built with."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("leann_backend_hnsw")

SUPPORT = str(Path(__file__).resolve().parent / "support")


@pytest.mark.parametrize(
    "options, document_template, query_template",
    [
        ({"prompt_template": "doc: "}, "doc: ", "doc: "),
        ({"build_prompt_template": "doc: ", "query_prompt_template": "ask: "}, "doc: ", "ask: "),
        ({"query_prompt_template": "ask: "}, "", "ask: "),
    ],
)
def test_search_applies_each_template_once(
    tmp_path, monkeypatch, options, document_template, query_template
):
    from leann.api import LeannBuilder, LeannSearcher
    from leann.embedding_server_manager import EmbeddingServerManager

    existing = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", SUPPORT + (os.pathsep + existing if existing else ""))
    log = tmp_path / "embedded.log"
    monkeypatch.setenv("LEANN_TEST_EMBED_LOG", str(log))

    builder = LeannBuilder(
        backend_name="hnsw",
        embedding_model="template-log",
        dimensions=4,
        is_recompute=True,
        is_compact=False,
        embedding_options=options,
    )
    builder.add_text("apple")
    builder.add_text("banana")
    index_path = tmp_path / "index.leann"
    builder.build_index_from_arrays(str(index_path), ["0", "1"], np.eye(2, 4, dtype=np.float32))

    searcher = LeannSearcher(str(index_path), enable_warmup=False, use_daemon=False)
    monkeypatch.setattr(
        searcher.backend_impl,
        "embedding_server_manager",
        EmbeddingServerManager("template_log_hnsw_server"),
    )
    try:
        searcher.search("fruit", top_k=2)
    finally:
        searcher.cleanup()

    embedded = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert sorted(embedded) == sorted(
        [f"{query_template}fruit", f"{document_template}apple", f"{document_template}banana"]
    )
