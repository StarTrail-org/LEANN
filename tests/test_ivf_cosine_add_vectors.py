"""Cosine IVF indexes must normalize vectors passed to add_vectors(), matching build() and search()."""

import subprocess
import sys
import textwrap

import pytest

# Each case runs in a fresh interpreter so IVF's FAISS bindings stay isolated
# from any HNSW bindings loaded earlier in the same pytest process.
ADD_VECTORS_SCRIPT = textwrap.dedent(
    """
    import json
    import sys
    from pathlib import Path

    import numpy as np
    from leann.api import LeannBuilder
    from leann_backend_ivf import add_vectors
    from leann_backend_ivf.ivf_backend import IVFBuilder, IVFSearcher

    base = Path(sys.argv[1])
    mode = sys.argv[2]
    query = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    if mode in {"cosine", "COSINE"}:
        index_path = str(base / "cosine.leann")
        builder = LeannBuilder(
            backend_name="ivf",
            embedding_model="test-model",
            dimensions=4,
            distance_metric=mode,
            nlist=1,
        )
        builder.add_text("aligned-short")
        builder.add_text("diagonal")
        builder.build_index_from_arrays(
            index_path,
            ["aligned-short", "diagonal"],
            np.array([[0.5, 0.0, 0.0, 0.0], [2.0, 2.0, 0.0, 0.0]], dtype=np.float32),
        )

        new_vecs = np.array(
            [
                [6.0, 5.0, 0.0, 0.0],   # cosine 0.768, dot 6.0
                [1.0, 0.05, 0.0, 0.0],  # cosine 0.999, dot 1.0
                [0.0, 0.0, 3.0, 0.0],   # cosine 0.0,   dot 0.0
                [0.0, 0.0, 0.0, 0.0],   # zero vector,  score 0.0 (must stay finite)
            ],
            dtype=np.float32,
        )
        original = new_vecs.copy()
        add_vectors(index_path, new_vecs, ["skewed-long", "near-unit", "orthogonal", "zero"])
        assert np.array_equal(new_vecs, original), "caller array was mutated"

        res = IVFSearcher(index_path).search(query, top_k=6)
        labels = res["labels"][0]
        scores = [round(float(s), 3) for s in res["distances"][0]]
        assert labels[:3] == ["aligned-short", "near-unit", "skewed-long"], (labels, scores)
        assert labels[3] == "diagonal", (labels, scores)
        assert set(labels[4:]) == {"orthogonal", "zero"}, (labels, scores)
        assert scores == [1.0, 0.999, 0.768, 0.707, 0.0, 0.0], (labels, scores)
    elif mode == "mips":
        index_path = str(base / "mips.leann")
        builder = LeannBuilder(
            backend_name="ivf",
            embedding_model="test-model",
            dimensions=4,
            distance_metric="mips",
            nlist=1,
        )
        builder.add_text("unit")
        builder.build_index_from_arrays(
            index_path, ["unit"], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        )
        add_vectors(index_path, np.array([[6.0, 5.0, 0.0, 0.0]], dtype=np.float32), ["skewed-long"])
        res = IVFSearcher(index_path).search(query, top_k=2)
        assert res["labels"][0] == ["skewed-long", "unit"], res
        assert [round(float(s), 3) for s in res["distances"][0]] == [6.0, 1.0], res
    elif mode == "l2":
        index_path = str(base / "l2.leann")
        builder = LeannBuilder(
            backend_name="ivf",
            embedding_model="test-model",
            dimensions=4,
            distance_metric="l2",
            nlist=1,
        )
        builder.add_text("unit")
        builder.build_index_from_arrays(
            index_path, ["unit"], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        )
        add_vectors(index_path, np.array([[6.0, 5.0, 0.0, 0.0]], dtype=np.float32), ["skewed-long"])
        res = IVFSearcher(index_path).search(query, top_k=2)
        assert res["labels"][0] == ["unit", "skewed-long"], res
        assert [round(float(s), 3) for s in res["distances"][0]] == [0.0, 50.0], res
    elif mode == "null-meta":
        index_path = str(base / "nullmeta.leann")
        builder = LeannBuilder(
            backend_name="ivf",
            embedding_model="test-model",
            dimensions=4,
            distance_metric="l2",
            nlist=1,
        )
        builder.add_text("unit")
        builder.build_index_from_arrays(
            index_path, ["unit"], np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
        )
        meta_path = base / "nullmeta.leann.meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["backend_kwargs"] = None
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        add_vectors(index_path, np.array([[6.0, 5.0, 0.0, 0.0]], dtype=np.float32), ["skewed-long"])
        import faiss
        idx = faiss.read_index(str(base / "nullmeta.index"))
        dists, _ = idx.search(query, 2)
        assert [round(float(s), 3) for s in dists[0]] == [0.0, 50.0], dists
    elif mode == "no-meta":
        index_path = str(base / "nometa.leann")
        IVFBuilder(nlist=1, distance_metric="mips", dimensions=4).build(
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), ["unit"], index_path
        )
        add_vectors(index_path, np.array([[6.0, 5.0, 0.0, 0.0]], dtype=np.float32), ["skewed-long"])
        import faiss
        idx = faiss.read_index(str(base / "nometa.index"))
        dists, _ = idx.search(query, 2)
        assert [round(float(s), 3) for s in dists[0]] == [6.0, 1.0], dists
    """
)


@pytest.mark.parametrize("mode", ["cosine", "COSINE", "mips", "l2", "null-meta", "no-meta"])
def test_ivf_add_vectors_respects_distance_metric(tmp_path, mode):
    result = subprocess.run(
        [sys.executable, "-c", ADD_VECTORS_SCRIPT, str(tmp_path), mode],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
