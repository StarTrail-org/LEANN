import hashlib
import json
import pickle
from types import SimpleNamespace

import pytest
from leann.api import Fts5BM25Index, LeannBuilder
from leann.cli import LeannCLI


def _content_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def test_builder_content_hash_passage_ids_are_content_stable():
    builder = LeannBuilder(backend_name="hnsw", passage_id_scheme="content-hash")

    builder.add_text("same text", metadata={"source": "a.txt"})
    builder.add_text("same text", metadata={"source": "b.txt"})
    builder.add_text("different text", metadata={"source": "c.txt"})

    same_id = _content_id("same text")
    assert builder.chunks[0]["id"] == same_id
    assert builder.chunks[1]["id"] == same_id
    assert builder.chunks[2]["id"] == _content_id("different text")


def test_existing_index_id_scheme_treats_legacy_meta_as_sequential(tmp_path):
    cli = LeannCLI()
    index_path = tmp_path / "legacy.leann"

    assert cli._existing_index_id_scheme(str(index_path)) is None

    meta_path = tmp_path / "legacy.leann.meta.json"
    meta_path.write_text(json.dumps({"version": "1.0", "backend_name": "hnsw"}), encoding="utf-8")

    assert cli._existing_index_id_scheme(str(index_path)) == "sequential"

    meta_path.write_text(
        json.dumps({"version": "1.1", "backend_name": "hnsw", "passage_id_scheme": "content-hash"}),
        encoding="utf-8",
    )

    assert cli._existing_index_id_scheme(str(index_path)) == "content-hash"


def test_migrate_ids_rewrites_passages_offsets_idmap_meta_and_bm25(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    index_dir = tmp_path / ".leann" / "indexes" / "sample"
    index_dir.mkdir(parents=True)

    passages = [
        {"id": "0", "text": "alpha beta", "metadata": {"source": "a.txt"}},
        {"id": "1", "text": "gamma delta", "metadata": {"source": "b.txt"}},
    ]
    passages_file = index_dir / "documents.leann.passages.jsonl"
    offsets = {}
    with open(passages_file, "w", encoding="utf-8") as f:
        for passage in passages:
            offsets[passage["id"]] = f.tell()
            json.dump(passage, f)
            f.write("\n")

    offset_file = index_dir / "documents.leann.passages.idx"
    with open(offset_file, "wb") as f:
        pickle.dump(offsets, f)

    idmap_file = index_dir / "documents.ids.txt"
    idmap_file.write_text("0\n1\n", encoding="utf-8")

    bm25_db = index_dir / "documents.leann.bm25.sqlite"
    bm25 = Fts5BM25Index(str(bm25_db))
    bm25.fit(passages)
    bm25.close()

    meta_path = index_dir / "documents.leann.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "version": "1.0",
                "backend_name": "hnsw",
                "embedding_model": "dummy",
                "dimensions": 3,
                "backend_kwargs": {},
                "embedding_mode": "sentence-transformers",
                "bm25_backend": "fts5",
                "bm25_db": "documents.leann.bm25.sqlite",
                "passage_id_scheme": "sequential",
            }
        ),
        encoding="utf-8",
    )

    cli = LeannCLI()
    cli.migrate_ids(SimpleNamespace(index_name="sample", dry_run=False, yes=True))

    expected_ids = [_content_id("alpha beta"), _content_id("gamma delta")]
    with open(passages_file, encoding="utf-8") as f:
        migrated_passages = [json.loads(line) for line in f if line.strip()]
    assert [p["id"] for p in migrated_passages] == expected_ids

    with open(offset_file, "rb") as f:
        migrated_offsets = pickle.load(f)
    assert set(migrated_offsets) == set(expected_ids)
    assert idmap_file.read_text(encoding="utf-8").splitlines() == expected_ids

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["version"] == "1.1"
    assert meta["passage_id_scheme"] == "content-hash"
    assert meta["bm25_backend"] == "fts5"
    assert meta["bm25_db"] == "documents.leann.bm25.sqlite"

    migrated_bm25 = Fts5BM25Index(str(bm25_db))
    try:
        bm25_results = migrated_bm25.search("alpha", top_k=1)
    finally:
        migrated_bm25.close()
    assert [result.id for result in bm25_results] == [expected_ids[0]]


@pytest.mark.parametrize(
    "suffix,before,after",
    [
        (
            "ivf_id_map.json",
            {"id_to_passage": {"3": "0"}, "passage_to_id": {"0": 3}, "next_id": 4},
            {"id_to_passage": {"3": "{new}"}, "passage_to_id": {"{new}": 3}, "next_id": 4},
        ),
        (  # a repeated text: updates look up one label per ID
            "ivf_id_map.json",
            {"id_to_passage": {"3": "0", "4": "1"}, "passage_to_id": {"0": 3, "1": 4}},
            {"id_to_passage": {"4": "{new}"}, "passage_to_id": {"{new}": 4}},
        ),
        ("flashlib_id_map.json", {"ids": ["0"]}, {"ids": ["{new}"]}),
        ("flashlib_ivf_id_map.json", {"ids": ["0"]}, {"ids": ["{new}"]}),
    ],
)
def test_migrate_ids_renames_the_ids_in_backend_id_maps(
    tmp_path, monkeypatch, suffix, before, after
):
    """IVF and FlashLib search by these maps: an ID left behind matches no passage."""
    monkeypatch.chdir(tmp_path)
    index_dir = tmp_path / ".leann" / "indexes" / "sample"
    index_dir.mkdir(parents=True)
    lines = [
        json.dumps({"id": pid, "text": "alpha beta", "metadata": {}}) + "\n" for pid in ("0", "1")
    ]
    (index_dir / "documents.leann.passages.jsonl").write_text("".join(lines), encoding="utf-8")
    with open(index_dir / "documents.leann.passages.idx", "wb") as f:
        pickle.dump({"0": 0, "1": len(lines[0])}, f)
    (index_dir / "documents.leann.meta.json").write_text("{}", encoding="utf-8")
    id_map = index_dir / f"documents.{suffix}"
    id_map.write_text(json.dumps(before), encoding="utf-8")

    LeannCLI().migrate_ids(SimpleNamespace(index_name="sample", dry_run=False, yes=True))

    expected = json.loads(json.dumps(after).replace("{new}", _content_id("alpha beta")))
    assert json.loads(id_map.read_text(encoding="utf-8")) == expected


def test_existing_index_backend_name_reads_meta(tmp_path):
    cli = LeannCLI()
    index_path = tmp_path / "idx.leann"
    assert cli._existing_index_backend_name(str(index_path)) is None

    meta_path = tmp_path / "idx.leann.meta.json"
    meta_path.write_text(json.dumps({"backend_name": "ivf"}), encoding="utf-8")
    assert cli._existing_index_backend_name(str(index_path)) == "ivf"


def test_incremental_builder_uses_existing_index_backend(tmp_path):
    """Regression: `leann build` rerun without --backend-name must update an
    IVF index as IVF, not fail on the parser-default hnsw mismatch."""
    cli = LeannCLI()
    cli.indexes_dir = tmp_path / ".leann" / "indexes"
    index_dir = cli.indexes_dir / "sample"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text(
        json.dumps({"backend_name": "ivf"}), encoding="utf-8"
    )

    args = SimpleNamespace(
        index_name="sample",
        backend_name="hnsw",  # parser default — must be overridden by meta
        id_scheme=None,
        embedding_model="dummy",
        embedding_mode="sentence-transformers",
        embedding_host=None,
        embedding_api_base=None,
        embedding_api_key=None,
        query_prompt_template=None,
        embedding_prompt_template=None,
        embedding_batch_size=None,
        graph_degree=None,
        complexity=None,
        num_threads=None,
        compact=False,
        recompute=True,
    )
    builder = cli._make_incremental_builder(args)
    assert builder.backend_name == "ivf"


def test_build_index_rejects_duplicate_content_hash_ids(tmp_path):
    """Two chunks with identical text under content-hash produce the same ID;
    building must fail loudly instead of silently dropping a passage."""
    from unittest.mock import patch

    import leann.api as api
    import numpy as np
    import pytest
    from leann.api import LeannBuilder

    def _embed(texts, *a, **k):
        return np.stack(
            [
                np.random.default_rng(abs(hash(t)) % (2**32)).standard_normal(8).astype(np.float32)
                for t in texts
            ]
        )

    builder = LeannBuilder(backend_name="hnsw", dimensions=8, passage_id_scheme="content-hash")
    builder.add_text("identical text")
    builder.add_text("identical text")
    with patch.object(api, "compute_embeddings", side_effect=_embed):
        with pytest.raises(ValueError, match="Duplicate passage ID"):
            builder.build_index(str(tmp_path / "dup.leann"))
