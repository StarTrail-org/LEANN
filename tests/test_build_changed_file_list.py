"""`leann build my-project --docs $(git ls-files)` after a file was added or deleted.

The snapshot of the files named on --docs is stored under a hash of the whole list, so a
changed list found no snapshot, every file counted as added, and an incremental update
indexed all of them a second time next to their old passages.
"""

import asyncio
import hashlib
import json

import numpy as np
import pytest
from leann.cli import LeannCLI
from leann.index_offsets import load_offset_map


def _fake_embeddings(texts, *_args, **_kwargs):
    seeds = [int.from_bytes(hashlib.sha256(t.encode()).digest()[:4], "big") for t in texts]
    return np.stack([np.random.default_rng(seed).random(8, dtype=np.float32) for seed in seeds])


@pytest.fixture(params=["ivf", "hnsw"])
def backend(request):
    pytest.importorskip(f"leann_backend_{request.param}")
    return request.param


@pytest.fixture
def build(backend, tmp_path, monkeypatch):
    """Run `leann build proj --docs <paths>` and return the indexed texts, sorted."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("leann.api.compute_embeddings", _fake_embeddings)
    cli = LeannCLI()
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)

    def run(*paths, id_scheme=None):
        command = ["build", "proj", f"--backend-name={backend}", "--no-recompute"]
        if id_scheme:
            command.extend(["--id-scheme", id_scheme])
        args = cli.create_parser().parse_args([*command, "--docs", *map(str, paths)])
        asyncio.run(cli.build_index(args))
        passages = cli.indexes_dir / "proj" / "documents.leann.passages.jsonl"
        lines = passages.read_text(encoding="utf-8").splitlines()
        return sorted(json.loads(line)["text"] for line in lines)

    return run


def _write(directory, **texts):
    paths = []
    for name, text in texts.items():
        paths.append(directory / f"{name}.md")
        paths[-1].write_text(text, encoding="utf-8")
    return paths


def test_a_file_added_to_the_list_is_the_only_one_indexed(build, tmp_path, capsys):
    a, b, c = _write(tmp_path, a="alpha", b="bravo", c="charlie")
    assert build(a, b) == ["alpha", "bravo"]
    capsys.readouterr()

    assert build(a, b, c) == ["alpha", "bravo", "charlie"]
    assert "Changes: +1 added\n" in capsys.readouterr().out


def test_added_files_keep_the_stored_content_id_scheme(build, backend, tmp_path):
    a, b, c = _write(tmp_path, a="alpha", b="bravo", c="charlie")
    build(a, b, id_scheme="content-hash")

    # An incremental build should not require repeating --id-scheme.
    assert build(a, b, c) == ["alpha", "bravo", "charlie"]
    index = tmp_path / ".leann" / "indexes" / "proj"
    ids = load_offset_map(index / "documents.leann.passages.idx")
    assert set(ids) == {
        hashlib.sha256(text.encode()).hexdigest()[:16] for text in ("alpha", "bravo", "charlie")
    }
    if backend == "hnsw":
        labels = (index / "documents.ids.txt").read_text(encoding="utf-8").splitlines()
        assert set(labels) == set(ids)
        assert labels[-1] == hashlib.sha256(b"charlie").hexdigest()[:16]


@pytest.mark.parametrize("backend", ["ivf"], indirect=True)
def test_moving_a_file_keeps_its_content_id_and_updates_its_source(build, tmp_path):
    docs = tmp_path / "docs"
    docs.mkdir()
    a, _b = _write(docs, a="alpha", b="bravo")
    build(docs, id_scheme="content-hash")
    passages = tmp_path / ".leann" / "indexes" / "proj" / "documents.leann.passages.jsonl"

    def alpha():
        rows = map(json.loads, passages.read_text(encoding="utf-8").splitlines())
        return next(row for row in rows if row["text"] == "alpha")

    original = alpha()
    moved = a.rename(docs / "moved.md")
    assert build(docs) == ["alpha", "bravo"]
    current = alpha()
    assert current["id"] == original["id"]
    assert current["metadata"]["file_path"] == str(moved)


@pytest.mark.parametrize("backend", ["ivf"], indirect=True)
@pytest.mark.parametrize("replacement", ["bravo", "charlie"])
def test_duplicate_content_rejects_the_edit_before_removing_old_passages(
    build, tmp_path, replacement
):
    a, b = _write(tmp_path, a="alpha", b="bravo")
    build(a, b, id_scheme="content-hash")
    index = tmp_path / ".leann" / "indexes" / "proj"
    before = {p.name: p.read_bytes() for p in index.iterdir() if p.is_file()}

    # Duplicate an unchanged file or supply two identical replacements.
    _write(tmp_path, a=replacement, b=replacement)
    with pytest.raises(ValueError, match="Duplicate passage ID"):
        build(a, b)
    assert {p.name: p.read_bytes() for p in index.iterdir() if p.is_file()} == before


def test_a_deleted_file_leaves_the_index(build, tmp_path):
    a, b, c = _write(tmp_path, a="alpha", b="bravo", c="charlie")
    build(a, b)
    build(a, b, c)
    c.unlink()

    # The first list again: its own old snapshot does not know c.md.
    assert build(a, b) == ["alpha", "bravo"]


def test_an_edited_file_named_alone_replaces_its_old_passages(build, backend, tmp_path):
    if backend != "ivf":
        pytest.skip("HNSW cannot remove passages in place")
    docs = tmp_path / "docs"
    docs.mkdir()
    a, _b = _write(docs, a="alpha", b="bravo")
    build(docs)
    a.write_text("alpha edited", encoding="utf-8")

    assert build(a) == ["alpha edited", "bravo"]
