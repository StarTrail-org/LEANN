"""Run the real HNSW embedding server over an embedder that logs the texts a provider receives.

The stand-in prepends the document template the way the OpenAI and Ollama providers do, then
appends each resulting text to ``LEANN_TEST_EMBED_LOG`` as one JSON line.
"""

import json
import os
import runpy
from typing import Any
from unittest.mock import patch

import numpy as np


def compute_embeddings(texts: list[str], model_name: str, *args: Any, **kwargs: Any) -> np.ndarray:
    options = kwargs.get("provider_options") or {}
    template = options.get("build_prompt_template") or options.get("prompt_template") or ""
    with open(os.environ["LEANN_TEST_EMBED_LOG"], "a", encoding="utf-8") as f:
        f.writelines(json.dumps(f"{template}{text}") + "\n" for text in texts)
    return np.ones((len(texts), 4), dtype=np.float32)


patch("leann.embedding_compute.compute_embeddings", compute_embeddings).start()

if __name__ == "__main__":
    runpy.run_module("leann_backend_hnsw.hnsw_embedding_server", run_name="__main__")
