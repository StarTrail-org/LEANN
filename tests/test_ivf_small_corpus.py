"""An IVF index must build from fewer chunks than its number of lists.

IVF clusters the vectors into ``nlist`` lists (100 by default) with k-means, and FAISS
refuses to train when there are fewer vectors than lists. The MCP ``leann_build`` tool
defaults to IVF, so with the default ``nlist`` any folder that chunked into 1 to 99
passages failed with
"Number of training points (2) should be at least as large as number of clusters (100)".
"""

import subprocess
import sys
import textwrap

import numpy as np
import pytest
from leann.api import LeannBuilder

# Runs in a fresh interpreter. Once an HNSW wheel's FAISS bindings are loaded, which other
# tests in the same pytest process do, FAISS objects that IVF reads back come through those
# bindings and are unreliable, so this process must load only the IVF backend's FAISS.
BUILD_AND_SEARCH = textwrap.dedent(
    """
    import sys
    from unittest.mock import patch

    import leann.api as api
    import numpy as np
    from leann.api import LeannBuilder
    from leann_backend_ivf.ivf_backend import IVFSearcher

    vectors = {
        t: np.random.default_rng(ord(t)).standard_normal(8).astype(np.float32) for t in "abc"
    }
    embed = lambda texts, *args, **kwargs: np.stack([vectors[t] for t in texts])
    with patch.object(api, "compute_embeddings", side_effect=embed):
        builder = LeannBuilder(backend_name="ivf", dimensions=8)
        for text in "abc":
            builder.add_text(text, metadata={"id": text})
        builder.build_index(sys.argv[1])

    result = IVFSearcher(sys.argv[1]).search(vectors["b"][None, :], top_k=3)
    print("LABELS=" + ",".join(result["labels"][0]))
    """
)


def test_ivf_builds_and_searches_fewer_chunks_than_the_default_nlist(tmp_path):
    result = subprocess.run(
        [sys.executable, "-c", BUILD_AND_SEARCH, str(tmp_path / "small.leann")],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    labels = result.stdout.split("LABELS=")[-1].split()[0].split(",")
    assert labels[0] == "b"
    assert sorted(labels) == ["a", "b", "c"]
    assert "building 3 lists instead of 100" in result.stderr


def test_ivf_refuses_to_build_from_zero_vectors(tmp_path):
    # With the list count capped at the number of vectors, zero vectors would give an
    # index with no lists, which saves but can never be searched.
    builder = LeannBuilder(backend_name="ivf", dimensions=2)

    with pytest.raises(ValueError, match="zero vectors"):
        builder.build_index_from_arrays(str(tmp_path / "empty.leann"), [], np.zeros((0, 2)))


@pytest.mark.parametrize(
    "scenario",
    ["timeout", "dimensions", "model", "mode", "missing-vector", "success", "live-id", "batch-id"],
)
def test_ivf_replacement(tmp_path, scenario):
    # Use a fresh interpreter for the native IVF backend, as above.
    script = textwrap.dedent(
        """
        import json
        import sys
        from pathlib import Path
        from unittest.mock import patch

        import leann.api as api
        import numpy as np

        path, scenario = Path(sys.argv[1]), sys.argv[2]
        builder = api.LeannBuilder(backend_name="ivf", dimensions=2, nlist=1)
        builder.add_text("previous text", metadata={"id": "replace-me"})
        builder.add_text("other text", metadata={"id": "keep-me"})
        with patch.object(api, "compute_embeddings", return_value=np.eye(2, dtype=np.float32)):
            builder.build_index(str(path))

        original = {p.name: p.read_bytes() for p in path.parent.iterdir()}
        updater = api.LeannBuilder(backend_name="ivf", dimensions=2, nlist=1)
        if scenario == "model":
            updater.embedding_model = "other/all-MiniLM-L6-v2"
        elif scenario == "mode":
            updater.embedding_mode = "openai"
        updater.add_text("replacement text", metadata={"id": "replace-me"})
        passages = path.parent / (path.name + ".passages.jsonl")
        if scenario in {"live-id", "batch-id"}:
            # A rejected add still applies the requested removal, but never embeds or inserts a row.
            duplicate = "keep-me" if scenario == "live-id" else "replace-me"
            updater.add_text("invalid addition", metadata={"id": duplicate})
            with patch.object(api, "compute_embeddings", side_effect=AssertionError("unexpected embedding")):
                try:
                    updater.update_index(str(path), remove_passage_ids=["replace-me"])
                except ValueError as exc:
                    assert ("already exists" if scenario == "live-id" else "multiple new chunks") in str(exc)
                else:
                    raise AssertionError("duplicate passage ID accepted")

            assert [json.loads(row)["id"] for row in passages.read_text().splitlines()] == ["keep-me"]
            assert set(api.load_offset_map(Path(str(path) + ".passages.idx"))) == {"keep-me"}
            meta = json.loads(Path(str(path) + ".meta.json").read_text())
            assert meta["total_passages"] == 1
            bm25 = api.Fts5BM25Index(str(path.parent / meta["bm25_db"]))
            assert bm25.search("previous") == []
            assert [row.id for row in bm25.search("other")] == ["keep-me"]
            bm25.close()
            from leann_backend_ivf.ivf_backend import IVFSearcher
            labels = IVFSearcher(str(path)).search(np.array([[0, 1]], dtype=np.float32), top_k=2)["labels"][0]
            # FAISS pads an unfilled top-k with the -1 sentinel.
            assert list(labels) == ["keep-me", "-1"]
        elif scenario == "success":
            with patch.object(api, "compute_embeddings", return_value=np.array([[1, 0]], dtype=np.float32)):
                updater.update_index(str(path), remove_passage_ids=["replace-me"])
            assert "previous text" not in passages.read_text()
            assert "replacement text" in passages.read_text() and "other text" in passages.read_text()

            updater.embedding_model = "unused-for-removals"
            with patch.object(api, "compute_embeddings", side_effect=AssertionError("no text to embed")):
                updater.update_index(str(path), remove_passage_ids=["keep-me"])
                assert "replacement text" in passages.read_text() and "other text" not in passages.read_text()
                updater.add_text("   ")
                updater.update_index(str(path), remove_passage_ids=["replace-me"])
                assert not passages.read_text().strip()
        else:
            scenarios = {
                "timeout": (TimeoutError, {"side_effect": TimeoutError("provider timed out")}),
                "dimensions": (ValueError, {"return_value": np.ones((1, 3), dtype=np.float32)}),
                "model": (ValueError, {"side_effect": AssertionError("unexpected embedding")}),
                "mode": (ValueError, {"side_effect": AssertionError("unexpected embedding")}),
                "missing-vector": (ValueError, {"return_value": np.ones((0, 2), dtype=np.float32)}),
            }
            expected_error, mock_options = scenarios[scenario]
            with patch.object(api, "compute_embeddings", **mock_options):
                try:
                    updater.update_index(str(path), remove_passage_ids=["replace-me"])
                except expected_error:
                    pass
                else:
                    raise AssertionError(f"the caller should see {expected_error}")
            assert {p.name: p.read_bytes() for p in path.parent.iterdir()} == original
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path / "replacement.leann"), scenario],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
