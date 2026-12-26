"""Run the real DiskANN embedding server with the embedder of vector_text_hnsw_server."""

import runpy

import vector_text_hnsw_server  # noqa: F401 - patches compute_embeddings on import

if __name__ == "__main__":
    runpy.run_module("leann_backend_diskann.diskann_embedding_server", run_name="__main__")
