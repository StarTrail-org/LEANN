"""Generative property tests for the peer-review bug fixes.

Each test encodes an invariant that a fixed bug violated, exercised over
seeded pseudo-random inputs. No hypothesis dependency: deterministic
``random.Random`` loops keep the suite fast, reproducible, and runnable
in CI. Coverage map (bug -> property):

- ``build_index`` silently dropped passages on duplicate IDs (content-hash
  collisions / explicit-ID collisions) -> it must reject exactly those
  cases and accept everything else.
- IVF ``update_index`` could drop, duplicate, or mis-key passages -> after
  every update the offset map, passages.jsonl, meta.total_passages and the
  backend add/remove calls must agree on one consistent live ID set.
- Hybrid fusion assumed every backend returns lower-is-better distances ->
  ``_vector_scores_are_distances`` must return True exactly for l2 metrics
  (IVF's default), DiskANN cosine and flashlib* backends.
- ``Fts5BM25Index`` shared one sqlite connection across threads without
  ``check_same_thread=False`` -> concurrent search must never raise and
  must stay deterministic.
- ``leann build`` incremental path used the parser-default backend ->
  ``_make_incremental_builder`` must follow the backend recorded in the
  existing index's meta.json.

Not covered here: real-FAISS HNSW append properties (the vendored bindings
can abort the whole pytest process on ``index.add`` — see
``test_update_index_auto_passage_ids.py`` for the platform skips) and the
transactional/atomic-write machinery, which lives on the local-only
``peer-review-2026-12-fixes`` branch pending a separate upstream PR.
"""

import hashlib
import json
import pickle
import random
import string
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import leann.api as api
import leann_backend_ivf
import numpy as np
import pytest
from leann.api import Fts5BM25Index, LeannBuilder
from leann.cli import LeannCLI

DIM = 8


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _rand_text(rng: random.Random, alphabet: str = string.ascii_lowercase, n: int = 12) -> str:
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(1, n)))


def _embed(texts, *args, **kwargs):
    """Deterministic 8-dim embedding per text — same text, same vector."""
    import hashlib

    rows = []
    for t in texts:
        digest = hashlib.sha256(t.encode("utf-8")).digest()
        rows.append(
            np.random.default_rng(int.from_bytes(digest[:8], "little"))
            .standard_normal(DIM)
            .astype(np.float32)
        )
    return np.stack(rows)


# ---------------------------------------------------------------------------
# build_index duplicate-ID rejection
# ---------------------------------------------------------------------------


def _chunk_ids(builder: LeannBuilder) -> list:
    return [c.get("id") for c in builder.chunks]


@pytest.mark.parametrize("seed", range(12))
def test_property_build_index_rejects_exactly_duplicate_ids(tmp_path, seed):
    """For any chunk list, build_index raises 'Duplicate passage ID' iff two
    chunks would share an ID; unique-ID inputs must build successfully."""
    rng = _rng(seed)
    scheme = rng.choice(["sequential", "content-hash"])
    # Tiny text alphabet so content-hash collisions actually occur.
    texts = [_rand_text(rng, alphabet="abc", n=4) for _ in range(rng.randint(2, 8))]
    explicit_ids: list = []
    for _ in texts:
        # ~30% of chunks carry an explicit ID drawn from a small pool, so
        # explicit-ID collisions occur too.
        explicit_ids.append(rng.choice([None, None, _rand_text(rng, n=3)]))

    expected_ids: list = []
    if scheme == "content-hash":
        expected_ids = [hashlib.sha256(t.encode()).hexdigest()[:16] for t in texts]
    else:
        expected_ids = [str(i) for i in range(len(texts))]
    for i, eid in enumerate(explicit_ids):
        if eid is not None:
            expected_ids[i] = eid
    has_duplicates = len(expected_ids) != len(set(expected_ids))

    builder = LeannBuilder(backend_name="hnsw", dimensions=DIM, passage_id_scheme=scheme)
    for text, eid in zip(texts, explicit_ids):
        meta = {"id": eid} if eid is not None else None
        builder.add_text(text, metadata=meta)

    index_path = tmp_path / f"prop{seed}.leann"
    with patch.object(api, "compute_embeddings", side_effect=_embed):
        if has_duplicates:
            with pytest.raises(ValueError, match="Duplicate passage ID"):
                builder.build_index(str(index_path))
        else:
            builder.build_index(str(index_path))
            # Invariant: every chunk ID landed in the offset map exactly once.
            with open(f"{index_path}.passages.idx", "rb") as f:
                offset_map = pickle.load(f)
            assert set(_chunk_ids(builder)) <= set(offset_map)
            assert len(offset_map) == len(texts)


# ---------------------------------------------------------------------------
# IVF update_index consistency (fabricated index + faked backend calls)
# ---------------------------------------------------------------------------


def _fabricate_ivf_index(index_dir: Path, entries: list[tuple[str, str]]) -> Path:
    """Write a minimal on-disk IVF index: meta.json + passages.jsonl + .idx
    + an (empty) .index sentinel. Backend add/remove calls are faked, so no
    FAISS bindings are touched."""
    index_dir.mkdir(parents=True, exist_ok=True)
    index_path = index_dir / "docs.leann"
    passages_file = index_dir / "docs.leann.passages.jsonl"
    offset_map: dict[str, int] = {}
    with open(passages_file, "w", encoding="utf-8") as f:
        for pid, text in entries:
            offset_map[pid] = f.tell()
            f.write(json.dumps({"id": pid, "text": text, "metadata": {}}) + "\n")
    with open(index_dir / "docs.leann.passages.idx", "wb") as f:
        pickle.dump(offset_map, f)
    with open(index_dir / "docs.leann.meta.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "backend_name": "ivf",
                "is_compact": False,
                "dimensions": DIM,
                "embedding_model": "prop-model",
                "embedding_mode": "prop-mode",
                "total_passages": len(entries),
            },
            f,
        )
    (index_dir / "docs.index").write_bytes(b"")
    return index_path


def _read_jsonl_ids(index_dir: Path) -> list[str]:
    ids = []
    with open(index_dir / "docs.leann.passages.jsonl", encoding="utf-8") as f:
        for line in f:
            ids.append(json.loads(line)["id"])
    return ids


def _read_offset_map(index_dir: Path) -> dict[str, int]:
    with open(index_dir / "docs.leann.passages.idx", "rb") as f:
        return pickle.load(f)


def _read_meta(index_dir: Path) -> dict:
    with open(index_dir / "docs.leann.meta.json", encoding="utf-8") as f:
        return json.load(f)


def _fake_ivf_backend(monkeypatch) -> dict[str, list]:
    calls: dict[str, list] = {"add": [], "remove": []}

    def add_vectors(index_path, embeddings, passage_ids):
        calls["add"].append(list(passage_ids))

    def remove_ids(index_path, passage_ids):
        calls["remove"].append(list(passage_ids))
        return len(passage_ids)

    monkeypatch.setattr(leann_backend_ivf, "add_vectors", add_vectors)
    monkeypatch.setattr(leann_backend_ivf, "remove_ids", remove_ids)
    return calls


def _ivf_builder() -> LeannBuilder:
    return LeannBuilder(
        backend_name="ivf",
        dimensions=DIM,
        embedding_model="prop-model",
        embedding_mode="prop-mode",
    )


def _run_update(index_path: Path, texts_with_ids: list[tuple[str, str | None]], removes):
    builder = _ivf_builder()
    for text, eid in texts_with_ids:
        builder.add_text(text, metadata={"id": eid} if eid is not None else None)
    with patch.object(api, "compute_embeddings", side_effect=_embed):
        builder.update_index(str(index_path), remove_passage_ids=removes or None)


@pytest.mark.parametrize("seed", range(15))
def test_property_ivf_update_keeps_one_consistent_live_id_set(tmp_path, monkeypatch, seed):
    """Random add/remove/explicit-ID op sequences must leave the on-disk
    state consistent: offset map keys == passages.jsonl IDs == meta
    total_passages, every offset resolves to a passage with the same ID,
    and the faked backend saw exactly the requested removals and the
    actually-added IDs."""
    rng = _rng(10_000 + seed)
    index_dir = tmp_path / f"case{seed}"

    # Initial corpus: sequential string IDs.
    live: dict[str, str] = {}
    for i in range(rng.randint(2, 6)):
        pid = str(i)
        live[pid] = _rand_text(rng)
    index_path = _fabricate_ivf_index(index_dir, list(live.items()))
    calls = _fake_ivf_backend(monkeypatch)

    for _round in range(rng.randint(1, 4)):
        adds: list[tuple[str, str | None]] = []
        n_add = rng.randint(0, 4)
        collision_expected = False
        for _ in range(n_add):
            text = _rand_text(rng)
            mode = rng.random()
            if mode < 0.4:
                # Explicit fresh ID outside the numeric space.
                eid = f"x{rng.randint(0, 10**6)}"
                while eid in live:
                    eid = f"x{rng.randint(0, 10**6)}"
                adds.append((text, eid))
            elif mode < 0.55:
                # Explicit ID guaranteed to collide with a live passage.
                eid = rng.choice(list(live))
                adds.append((text, eid))
                collision_expected = True
            else:
                # Positional auto-ID: update_index must assign a free ID.
                adds.append((text, None))

        # Removals: mix of live IDs and stale IDs.
        all_ids = list(live) + [f"stale{i}" for i in range(2)]
        removes = rng.sample(all_ids, k=rng.randint(0, min(3, len(all_ids))))
        live_removes = [r for r in removes if r in live]

        if not adds and not removes:
            continue

        builder = _ivf_builder()
        for text, eid in adds:
            builder.add_text(text, metadata={"id": eid} if eid is not None else None)
        with patch.object(api, "compute_embeddings", side_effect=_embed):
            try:
                builder.update_index(str(index_path), remove_passage_ids=removes or None)
            except ValueError as exc:
                assert "already exists" in str(exc) or "multiple new chunks" in str(exc), (
                    f"unexpected update_index rejection: {exc}"
                )
                assert collision_expected or "multiple new chunks" in str(exc), (
                    f"unexpected duplicate-ID rejection: {exc}"
                )
                # A rejected update may still have applied removals (they run
                # first); additions must not have landed.
                offset_map = _read_offset_map(index_dir)
                assert set(offset_map) == set(live) - set(live_removes)
                for pid in live_removes:
                    live.pop(pid)
                continue

        # Apply expectations: live already had removals popped (or pops now).
        for pid in live_removes:
            live.pop(pid)
        # Positional adds received fresh IDs — the offset-map keys not
        # explained by post-removal live IDs or explicit adds.
        offset_map = _read_offset_map(index_dir)
        jsonl_ids = _read_jsonl_ids(index_dir)
        meta = _read_meta(index_dir)

        explicit_added = {eid for _, eid in adds if eid is not None}
        positional_new = set(offset_map) - set(live) - explicit_added
        expected_live = set(live) | explicit_added | positional_new

        # --- Invariants -------------------------------------------------
        assert set(offset_map) == set(jsonl_ids) == expected_live
        assert len(jsonl_ids) == len(set(jsonl_ids)), "duplicate IDs in jsonl"
        assert meta["total_passages"] == len(offset_map)
        # Every offset resolves to a passage whose id matches the key.
        passages_path = index_dir / "docs.leann.passages.jsonl"
        with open(passages_path, "rb") as f:
            for pid, off in offset_map.items():
                f.seek(off)
                assert json.loads(f.readline().decode("utf-8"))["id"] == pid
        # Backend saw exactly the requested removals.
        if removes:
            assert calls["remove"][-1] == removes
        # Backend saw exactly the IDs that were appended.
        added_ids = explicit_added | positional_new
        if adds:
            assert (
                calls["add"][-1] == sorted(added_ids, key=str) or set(calls["add"][-1]) == added_ids
            )
        # Fold this round into the tracked live set.
        live = dict.fromkeys(expected_live, "")


# ---------------------------------------------------------------------------
# Hybrid fusion score-direction truth table
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "backend_name,distance_metric,expected",
    [
        (
            b,
            m,
            (m or ("l2" if b == "ivf" else "mips")).lower() == "l2"
            or (b == "diskann" and (m or "").lower() == "cosine")
            or b.startswith("flashlib"),
        )
        for b in ["hnsw", "ivf", "diskann", "flashlib", "flashlib-ivf", "unknown-x"]
        for m in ["mips", "cosine", "l2", "L2", "Cosine", None]
    ],
)
def test_property_vector_score_direction_truth_table(backend_name, distance_metric, expected):
    from leann.api import _vector_scores_are_distances

    assert _vector_scores_are_distances(backend_name, distance_metric) is expected


# ---------------------------------------------------------------------------
# Fts5BM25Index cross-thread safety
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(4))
def test_property_fts5_concurrent_search_never_raises_and_stays_deterministic(tmp_path, seed):
    """Random docs + random queries hammered from multiple threads: no
    ProgrammingError, results always valid IDs with non-increasing scores,
    and identical queries return identical rankings."""
    import threading

    rng = _rng(seed)
    vocab = ["".join(rng.choice(string.ascii_lowercase) for _ in range(5)) for _ in range(30)]
    docs = [
        {"id": f"d{i}", "text": " ".join(rng.choice(vocab) for _ in range(rng.randint(3, 10)))}
        for i in range(40)
    ]
    queries = [" ".join(rng.choice(vocab) for _ in range(rng.randint(1, 4))) for _ in range(15)]

    db_path = tmp_path / f"prop{seed}.sqlite"
    index = Fts5BM25Index(str(db_path))
    index.fit(docs)

    errors: list[Exception] = []
    results: dict[str, list] = {}
    lock = threading.Lock()

    def worker(wid: int):
        try:
            for q in queries:
                hits = index.search(q, top_k=10)
                scores = [h.score for h in hits]
                assert all(h.id in {d["id"] for d in docs} for h in hits)
                assert scores == sorted(scores, reverse=True)
                with lock:
                    results.setdefault(q, []).append([h.id for h in hits])
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    index.close()

    assert not errors, f"cross-thread search raised: {errors[:1]}"
    # Determinism: every thread saw the same ranking for each query.
    for q, rankings in results.items():
        assert len({tuple(r) for r in rankings}) == 1, f"nondeterministic: {q}"


# ---------------------------------------------------------------------------
# Incremental builder follows the index's recorded backend
# ---------------------------------------------------------------------------


def _incremental_args(index_name: str, backend_name: str) -> SimpleNamespace:
    return SimpleNamespace(
        index_name=index_name,
        backend_name=backend_name,
        id_scheme="sequential",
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
        rebuild_share=None,
    )


@pytest.mark.parametrize("seed", range(12))
def test_property_incremental_builder_uses_meta_backend(tmp_path, seed):
    """Whatever backend_name the existing index's meta.json records must win
    over the parser default; missing/corrupt meta falls back to args."""
    rng = _rng(seed)
    cli = LeannCLI()
    cli.indexes_dir = tmp_path / ".leann" / "indexes"
    index_dir = cli.indexes_dir / f"idx{seed}"
    index_dir.mkdir(parents=True)

    from leann.api import get_registered_backends

    registered = get_registered_backends()
    meta_backend = rng.choice(registered)
    others = [b for b in registered if b != meta_backend]
    arg_backend = rng.choice(others) if others else meta_backend
    meta_state = rng.choice(["valid", "missing-field", "corrupt", "absent"])

    meta_path = index_dir / "documents.leann.meta.json"
    if meta_state == "valid":
        meta_path.write_text(json.dumps({"backend_name": meta_backend}), encoding="utf-8")
    elif meta_state == "missing-field":
        meta_path.write_text(json.dumps({"other": 1}), encoding="utf-8")
    elif meta_state == "corrupt":
        meta_path.write_text("{not json", encoding="utf-8")
    # "absent": no meta file at all

    builder = cli._make_incremental_builder(_incremental_args(f"idx{seed}", arg_backend))
    if meta_state == "valid":
        assert builder.backend_name == meta_backend
    else:
        assert builder.backend_name == arg_backend
