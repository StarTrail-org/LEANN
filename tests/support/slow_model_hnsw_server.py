"""Run the real HNSW embedding server with a model-free embedder whose first call is slow.

The embedder is the one of ``vector_text_hnsw_server.py`` (each text spells out its own embedding). Its first
call stands in for loading a model: it sleeps ``LEANN_TEST_MODEL_LOAD_SECONDS`` and then writes the time the
load finished to ``LEANN_TEST_MODEL_LOADED_FILE``, so a test can tell whether the model was loaded before the
server let clients in.
"""

import os
import runpy
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import vector_text_hnsw_server

_loaded_at: list[float] = []


def compute_embeddings(texts: list[str], model_name: str, *args: Any, **kwargs: Any) -> np.ndarray:
    if not _loaded_at:
        time.sleep(float(os.environ["LEANN_TEST_MODEL_LOAD_SECONDS"]))
        _loaded_at.append(time.time())
        Path(os.environ["LEANN_TEST_MODEL_LOADED_FILE"]).write_text(repr(_loaded_at[0]))
    return vector_text_hnsw_server.compute_embeddings(texts, model_name, *args, **kwargs)


patch("leann.embedding_compute.compute_embeddings", compute_embeddings).start()

if __name__ == "__main__":
    runpy.run_module("leann_backend_hnsw.hnsw_embedding_server", run_name="__main__")
