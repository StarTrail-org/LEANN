"""Indexes must build, update and search in a folder whose name is not plain ASCII.

FAISS opens index files with the C ``fopen()``. On Windows that reads the UTF-8 name it gets in
the ANSI code page, so for a user named "José" every build stopped after the embeddings were
computed, with "could not open C:\\Users\\José\\... for writing: No such file or directory".
"""

import subprocess
import sys
import textwrap
from unittest.mock import Mock

import pytest
from leann.faiss_io import read_faiss_index, write_faiss_index

# Runs in a fresh interpreter, since a loaded extension module stays loaded for the life of the
# process and the two backends bring their own FAISS bindings.
BUILD_UPDATE_SEARCH = textwrap.dedent(
    """
    import sys
    from unittest.mock import patch

    import leann.api as api
    import numpy as np
    from leann.api import LeannBuilder, LeannSearcher

    index, backend, options = sys.argv[1], sys.argv[2], eval(sys.argv[3])
    vectors = {t: np.eye(4, dtype=np.float32)[i] for i, t in enumerate("abcd")}
    embed = lambda texts, *args, **kwargs: np.stack([vectors[t] for t in texts])

    def builder(texts):
        result = LeannBuilder(backend, dimensions=4, distance_metric="l2", **options)
        for text in texts:
            result.add_text(text, metadata={"id": text})
        return result

    with patch.object(api, "compute_embeddings", side_effect=embed):
        builder("abc").build_index(index)
        builder("d").update_index(index, remove_passage_ids=["a"] if backend == "ivf" else None)

    searcher = LeannSearcher(index, enable_warmup=False, recompute_embeddings=False)
    for text in "bd":
        searcher.backend_impl.compute_query_embedding = lambda *a, **k: vectors[text][None, :]
        print("FOUND=" + searcher.search(text, top_k=1)[0].text)
    """
)


@pytest.mark.parametrize("folder", ["José", "книга", "日本語"])
@pytest.mark.parametrize(
    "backend, options",
    [("hnsw", {"is_compact": False, "is_recompute": False}), ("ivf", {"nlist": 2})],
    ids=["hnsw", "ivf"],
)
def test_index_builds_updates_and_searches(tmp_path, backend, options, folder):
    pytest.importorskip(f"leann_backend_{backend}")
    index = tmp_path / folder / f"{folder}.leann"

    result = subprocess.run(
        [sys.executable, "-c", BUILD_UPDATE_SEARCH, str(index), backend, repr(options)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    assert [line for line in result.stdout.splitlines() if line.startswith("FOUND=")] == [
        "FOUND=b",
        "FOUND=d",
    ]


def test_faiss_opens_an_ascii_path_itself():
    faiss = Mock()

    write_faiss_index(faiss, "index", "docs.index")
    read_faiss_index(faiss, "docs.index", "flags")

    faiss.write_index.assert_called_once_with("index", "docs.index")
    faiss.read_index.assert_called_once_with("docs.index", "flags")
