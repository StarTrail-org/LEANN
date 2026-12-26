"""A pruned HNSW index must open again whatever its number of passages.

``leann build`` writes a non-compact index and then prunes its embeddings. The pruned file left out
the format flag that FAISS keeps in front of the graph. For every 256th number of passages (255,
511, 767, ...) FAISS then took the first byte of the graph's size, 0x00, for that flag: it could not
read the file, or it read a graph without edges.
"""

import numpy as np
import pytest
from leann.api import LeannBuilder

pytest.importorskip("leann_backend_hnsw")


@pytest.mark.parametrize("num_passages", [255, 256, 511, 767])
def test_a_pruned_index_opens_with_its_whole_graph(tmp_path, num_passages):
    from leann_backend_hnsw.hnsw_backend import HNSWSearcher

    index_path = str(tmp_path / "docs.leann")
    vectors = np.random.default_rng(0).standard_normal((num_passages, 8)).astype(np.float32)
    # What `leann build` uses by default.
    builder = LeannBuilder(backend_name="hnsw", dimensions=8, is_compact=False, is_recompute=True)
    builder.build_index_from_arrays(index_path, list(range(num_passages)), vectors)

    searcher = HNSWSearcher(index_path)
    graph = searcher._index.hnsw

    assert graph.offsets.size() == num_passages + 1
    assert graph.neighbors.size() == graph.offsets.at(num_passages)
