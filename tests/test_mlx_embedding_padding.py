"""MLX embeddings must not depend on the other texts in the batch."""

import sys
from types import ModuleType

import numpy as np
import pytest
from leann import embedding_compute


class _CharTokenizer:
    def encode(self, text):
        return [ord(char) for char in text]


def _token_id_model(input_ids):
    """Stand-in model: the hidden state at each position is (token id, 1)."""
    return np.stack([input_ids, np.ones_like(input_ids)], axis=-1).astype(np.float32)


@pytest.fixture
def embed(monkeypatch):
    """compute_embeddings_mlx on NumPy, so that it also runs without Apple hardware."""
    core = ModuleType("mlx.core")
    monkeypatch.setattr(core, "array", np.array, raising=False)
    mlx = ModuleType("mlx")
    monkeypatch.setattr(mlx, "core", core, raising=False)
    utils = ModuleType("mlx_lm.utils")
    monkeypatch.setattr(
        utils, "load", lambda name: (_token_id_model, _CharTokenizer()), raising=False
    )
    for name, module in (
        ("mlx", mlx),
        ("mlx.core", core),
        ("mlx_lm", ModuleType("mlx_lm")),
        ("mlx_lm.utils", utils),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(embedding_compute, "_model_cache", {})
    return lambda texts: embedding_compute.compute_embeddings_mlx(texts, "stand-in")


def test_vector_is_the_same_alone_and_beside_a_longer_text(embed):
    alone = embed(["ab"])
    batched = embed(["ab", "abcdefgh"])

    np.testing.assert_allclose(alone[0], [97.5, 1.0])
    np.testing.assert_allclose(batched[0], alone[0])
    np.testing.assert_allclose(batched[1], [100.5, 1.0])


def test_text_without_tokens_still_gets_a_finite_vector(embed):
    assert np.isfinite(embed(["", "ab"])).all()
