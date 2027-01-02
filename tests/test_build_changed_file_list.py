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

    def run(*paths):
        command = ["build", "proj", f"--backend-name={backend}", "--no-recompute"]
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


def test_a_deleted_file_leaves_the_index(build, tmp_path):
    a, b, c = _write(tmp_path, a="alpha", b="bravo", c="charlie")
    build(a, b)
    build(a, b, c)
    c.unlink()

    # The first list again: its own old snapshot does not know c.md.
    assert build(a, b) == ["alpha", "bravo"]


@pytest.mark.parametrize("backend", ["ivf"], indirect=True)
@pytest.mark.parametrize("explicit_files", [False, True], ids=["directory", "explicit-files"])
def test_a_temporarily_unreadable_file_keeps_its_indexed_passages(
    build, tmp_path, monkeypatch, explicit_files
):
    from leann import sync

    docs = tmp_path / "docs"
    docs.mkdir()
    a, b = _write(docs, a="alpha", b="bravo")
    paths = (a, b) if explicit_files else (docs,)
    assert build(*paths) == ["alpha", "bravo"]

    b.write_text("bravo edited", encoding="utf-8")
    hash_file = sync._hash_file_bytes

    def hash_with_read_failure(path):
        if path == b.resolve():
            raise PermissionError("source is temporarily unreadable")
        return hash_file(path)

    with monkeypatch.context() as patch:
        patch.setattr(sync, "_hash_file_bytes", hash_with_read_failure)
        assert build(*paths) == ["alpha", "bravo"]

    assert build(*paths) == ["alpha", "bravo edited"]
    b.unlink()
    assert build(*paths) == ["alpha"]


def test_watch_tracks_a_named_file_beside_a_directory_after_deletion(build, tmp_path, monkeypatch):
    memory = tmp_path / "memory"
    memory.mkdir()
    _write(memory, today="current")
    (memo,) = _write(tmp_path, MEMORY="obsolete")
    assert build(memo, memory) == ["current", "obsolete"]

    cli = LeannCLI()
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    args = cli.create_parser().parse_args(["watch", "proj", "--once"])
    passages = cli.indexes_dir / "proj" / "documents.leann.passages.jsonl"

    def watch():
        asyncio.run(cli.watch_index(args))
        lines = passages.read_text(encoding="utf-8").splitlines()
        return sorted(json.loads(line)["text"] for line in lines)

    memo.unlink()
    assert watch() == ["current"]
    memo.write_text("revised", encoding="utf-8")
    assert watch() == ["current", "revised"]


def test_an_edited_file_named_alone_replaces_its_old_passages(build, backend, tmp_path):
    if backend != "ivf":
        pytest.skip("HNSW cannot remove passages in place")
    docs = tmp_path / "docs"
    docs.mkdir()
    a, _b = _write(docs, a="alpha", b="bravo")
    build(docs)
    a.write_text("alpha edited", encoding="utf-8")

    assert build(a) == ["alpha edited", "bravo"]
