"""LeannBuilder.build_index must reject a dimensions value the model does not produce."""

from unittest.mock import Mock

import numpy as np
import pytest


@pytest.mark.parametrize("dimensions", [4, 16])
def test_build_index_rejects_dimension_mismatch(tmp_path, monkeypatch, dimensions):
    from leann import api

    backend = Mock()
    monkeypatch.setitem(api.BACKEND_REGISTRY, "dim-test", backend)
    monkeypatch.setattr(
        api,
        "compute_embeddings",
        lambda texts, *args, **kwargs: np.zeros((len(texts), 8), dtype=np.float32),
    )
    passages = tmp_path / "index.leann.passages.jsonl"
    passages.write_text("existing\n", encoding="utf-8")

    builder = api.LeannBuilder(backend_name="dim-test", dimensions=dimensions)
    builder.add_text("Alpha document")
    with pytest.raises(ValueError, match=f"expected {dimensions}, got 8"):
        builder.build_index(str(tmp_path / "index.leann"))

    backend.builder.return_value.build.assert_not_called()
    assert passages.read_text(encoding="utf-8") == "existing\n"
