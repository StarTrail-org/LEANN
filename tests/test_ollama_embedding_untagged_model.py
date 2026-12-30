"""Ollama reads a model name without a tag as ":latest", so embeddings must use that model."""

from unittest.mock import MagicMock

import pytest
from leann import embedding_compute


@pytest.mark.parametrize(
    ("installed", "requested", "used"),
    [
        # Ollama lists the newest model first, so a tag pulled later comes before ":latest".
        (["bge-m3:567m", "bge-m3:latest"], "bge-m3", "bge-m3:latest"),
        (["bge-m3:latest", "bge-m3:567m"], "bge-m3", "bge-m3:latest"),
        (["bge-m3:latest", "bge-m3:567m"], "bge-m3:567m", "bge-m3:567m"),
        (
            ["localhost:5000/team/bge:latest"],
            "localhost:5000/team/bge",
            "localhost:5000/team/bge:latest",
        ),
        # Without ":latest", an installed tag is still accepted.
        (["all-minilm:latest", "bge-m3:567m"], "bge-m3", "bge-m3:567m"),
        (["localhost:5000/team/bge:v1"], "localhost:5000/team/bge", "localhost:5000/team/bge:v1"),
    ],
)
def test_embedding_model_tag(monkeypatch, installed, requested, used):
    embedded_with = []

    def fake_get(url, timeout=None):
        return MagicMock(json=lambda: {"models": [{"name": name} for name in installed]})

    def fake_post(url, json, timeout=None):
        embedded_with.append(json["model"])
        return MagicMock(status_code=200, json=lambda: {"embeddings": [[0.1, 0.2, 0.3]]})

    monkeypatch.setattr("requests.get", fake_get)
    monkeypatch.setattr("requests.post", fake_post)
    monkeypatch.setattr(embedding_compute, "get_model_token_limit", lambda *a, **kw: 2048)

    embedding_compute.compute_embeddings_ollama(["hello"], requested)

    assert set(embedded_with) == {used}
