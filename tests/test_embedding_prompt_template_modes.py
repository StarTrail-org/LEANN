"""The document prompt template reaches the modes that compute_embeddings applies it for."""

import numpy as np
import pytest
from leann import embedding_compute


@pytest.mark.parametrize("mode", ["sentence-transformers", "mlx", "gemini"])
@pytest.mark.parametrize(
    "options, is_query, prefix",
    [
        ({"build_prompt_template": "doc: ", "query_prompt_template": "query: "}, False, "doc: "),
        ({"prompt_template": "doc: "}, False, "doc: "),
        ({"query_prompt_template": "query: "}, False, ""),
        ({"build_prompt_template": "doc: "}, True, ""),
    ],
)
def test_document_template_is_applied(monkeypatch, mode, options, is_query, prefix):
    seen = []

    def embed(texts, *args, **kwargs):
        seen.extend(texts)
        return np.ones((len(texts), 2), dtype=np.float32)

    provider = f"compute_embeddings_{mode.replace('-', '_')}"
    monkeypatch.setattr(embedding_compute, provider, embed)
    embedding_compute.compute_embeddings(
        ["a", "b"], "model", mode, provider_options=options, is_query=is_query
    )
    assert seen == [f"{prefix}a", f"{prefix}b"]
