"""Incremental `leann build --use-ast-chunking` on text files with more than one chunk."""

import asyncio
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from leann.chunking_utils import create_text_chunks
from leann.cli import LeannCLI
from llama_index.core import Document

BACKENDS = {"hnsw": "leann_backend_hnsw", "ivf": "leann_backend_ivf"}


def _paragraphs(word: str) -> list[str]:
    """Enough text for several chunks.

    Short paragraphs keep the splitter off NLTK's sentence tokenizer, whose data nltk 3.10
    refuses to read when the installer hard-links it, as uv does (nltk/nltk#4034).
    """
    return [f"Paragraph {i} is about the {word} topic." for i in range(200)]


def _write(path: Path, word: str) -> None:
    path.write_text("\n\n".join(_paragraphs(word)), encoding="utf-8", newline="\n")


def _passages(index_dir: Path, file_name: str) -> list[dict]:
    """The passages of one file that the index still points to."""
    offsets = pickle.loads((index_dir / "documents.leann.passages.idx").read_bytes())
    lines = (index_dir / "documents.leann.passages.jsonl").read_text(encoding="utf-8").splitlines()
    passages = [json.loads(line) for line in lines]
    return [p for p in passages if p["id"] in offsets and p["metadata"]["file_name"] == file_name]


def _assert_whole_file_indexed(passages: list[dict], word: str) -> None:
    assert len(passages) > 1
    assert len({p["id"] for p in passages}) == len(passages)
    assert all(p["metadata"].get("id", p["id"]) == p["id"] for p in passages)
    text = "\n".join(p["text"] for p in passages)
    assert all(paragraph in text for paragraph in _paragraphs(word))


@pytest.fixture(params=BACKENDS)
def build(request, tmp_path, monkeypatch):
    """Run `leann build` on tmp_path/docs with one backend and random embeddings."""
    pytest.importorskip(BACKENDS[request.param])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    rng = np.random.default_rng(0)
    monkeypatch.setattr(
        "leann.api.compute_embeddings",
        lambda texts, *args, **kwargs: rng.random((len(texts), 8), dtype=np.float32),
    )
    (tmp_path / "docs").mkdir()

    def run() -> Path:
        cli = LeannCLI()
        command = "build notes --docs docs --no-compact --no-recompute --use-ast-chunking"
        args = cli.create_parser().parse_args([*command.split(), "--backend-name", request.param])
        asyncio.run(cli.build_index(args))
        return tmp_path / ".leann" / "indexes" / "notes"

    return run


def test_added_text_file_keeps_every_chunk(build, tmp_path):
    (tmp_path / "docs" / "first.md").write_text("The first note.", encoding="utf-8")
    build()

    _write(tmp_path / "docs" / "added.md", "topic")
    index_dir = build()

    _assert_whole_file_indexed(_passages(index_dir, "added.md"), "topic")
    assert len(_passages(index_dir, "first.md")) == 1


def test_edited_text_file_stays_in_the_index(build, tmp_path):
    (tmp_path / "docs" / "first.md").write_text("The first note.", encoding="utf-8")
    _write(tmp_path / "docs" / "edited.md", "old")
    build()

    _write(tmp_path / "docs" / "edited.md", "new")
    index_dir = build()

    passages = _passages(index_dir, "edited.md")
    _assert_whole_file_indexed(passages, "new")
    assert not any("the old topic" in p["text"] for p in passages)
    assert len(_passages(index_dir, "first.md")) == 1


def test_chunks_of_one_document_do_not_share_metadata():
    doc = Document(text="\n\n".join(_paragraphs("shared")), metadata={"file_name": "a.md"})
    chunks = create_text_chunks([doc], chunk_size=64, chunk_overlap=8, use_ast_chunking=True)

    assert len(chunks) > 1
    chunks[0]["metadata"]["id"] = "first"
    assert all("id" not in chunk["metadata"] for chunk in chunks[1:])
