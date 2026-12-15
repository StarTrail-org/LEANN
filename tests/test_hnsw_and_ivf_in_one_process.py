"""HNSW and IVF indexes must both work in one process, whichever FAISS bindings load first.

The HNSW backend ships its own FAISS bindings (``leann_backend_hnsw.faiss``) and the IVF backend
uses faiss-cpu. While both SWIG modules used SWIG's default type table, FAISS objects that either
of them returned were wrapped in the classes of the module imported last: IVF search after an
HNSW build raised "IndexIVF.search() missing 3 required positional arguments", and HNSW search
raised a TypeError when the HNSW bindings were imported first. Each order runs in its own
interpreter, since a loaded extension module stays loaded for the life of the process.
"""

import subprocess
import sys
import textwrap

import pytest

BUILD_AND_SEARCH_BOTH = textwrap.dedent(
    """
    import sys
    from pathlib import Path
    from unittest.mock import patch

    if sys.argv[2] == "hnsw-bindings-first":
        from leann_backend_hnsw import faiss  # noqa: F401

    import leann.api as api
    import numpy as np
    from leann.api import LeannBuilder
    from leann_backend_hnsw.hnsw_backend import HNSWSearcher
    from leann_backend_ivf.ivf_backend import IVFSearcher

    vectors = {
        t: np.random.default_rng(ord(t)).standard_normal(8).astype(np.float32) for t in "abc"
    }
    embed = lambda texts, *args, **kwargs: np.stack([vectors[t] for t in texts])
    backends = (
        ("hnsw", HNSWSearcher, {"is_compact": False, "is_recompute": False}),
        ("ivf", IVFSearcher, {"nlist": 2}),
    )
    for name, searcher, options in backends:
        index = str(Path(sys.argv[1]) / f"{name}.leann")
        with patch.object(api, "compute_embeddings", side_effect=embed):
            builder = LeannBuilder(
                backend_name=name, dimensions=8, distance_metric="l2", **options
            )
            for text in "abc":
                builder.add_text(text, metadata={"id": text})
            builder.build_index(index)
        result = searcher(index).search(
            vectors["b"][None, :], top_k=3, recompute_embeddings=False
        )
        print(f"{name.upper()}_LABELS=" + ",".join(result["labels"][0]))
    """
)


# Importing leann.api, as the CLI does, imports the IVF backend and with it faiss-cpu; the HNSW
# backend loads its bindings on first use. A script can import them before leann.
@pytest.mark.parametrize("first", ["faiss-cpu-first", "hnsw-bindings-first"])
def test_hnsw_and_ivf_indexes_build_and_search_in_one_process(tmp_path, first):
    result = subprocess.run(
        [sys.executable, "-c", BUILD_AND_SEARCH_BOTH, str(tmp_path), first],
        capture_output=True,
        text=True,
        timeout=300,
    )

    assert result.returncode == 0, result.stderr
    for name in ("HNSW", "IVF"):
        labels = result.stdout.split(f"{name}_LABELS=")[-1].split()[0].split(",")
        assert labels[0] == "b"
        assert sorted(labels) == ["a", "b", "c"]
