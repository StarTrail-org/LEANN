"""Chunking must not depend on nltk's data files.

SentenceSplitter's default sentence tokenizer also loads nltk's stopwords. nltk refuses to read
them from an environment that uv or conda hard-linked, and from a group-writable one, so
`leann build` stopped with "refusing multiply-linked file" at the first paragraph longer than a
chunk, and create_text_chunks() turned that document into a single chunk.
"""

import asyncio
from types import SimpleNamespace

import pytest
from leann import chunking_utils
from leann.cli import LeannCLI
from llama_index.core import Document
from llama_index.core.node_parser.text.utils import split_by_sentence_tokenizer
from llama_index.core.utils import GlobalsHelper, globals_helper

SENTENCES = [f"Sentence {i} explains how LEANN recomputes embeddings." for i in range(100)]


@pytest.fixture
def nltk_data_refused(monkeypatch):
    def refuse(self):
        raise PermissionError("Security Violation [pathsec.open]: refusing multiply-linked file")

    monkeypatch.setattr(GlobalsHelper, "wait_for_nltk_check", refuse)
    monkeypatch.setattr(globals_helper, "_punkt_tokenizer", None)


def _leann_build(docs_dir, monkeypatch):
    class RecordingBuilder:
        def __init__(self, **_kwargs):
            pass

        def add_text(self, text, metadata=None):
            texts.append(text)

        def build_index(self, index_path):
            pass

    texts: list[str] = []
    cli = LeannCLI()
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    monkeypatch.setattr("leann.cli.LeannBuilder", RecordingBuilder)
    args = cli.create_parser().parse_args(["build", "proj", "--docs", str(docs_dir)])
    asyncio.run(cli.build_index(args))
    return texts


def _load_documents(docs_dir, monkeypatch):
    return [passage["text"] for passage in LeannCLI().load_documents([str(docs_dir)])]


def _create_text_chunks(docs_dir, monkeypatch):
    path = next(docs_dir.iterdir())
    passages = chunking_utils.create_text_chunks([Document(text=path.read_text(encoding="utf-8"))])
    return [passage["text"] for passage in passages]


@pytest.mark.parametrize("name", ["notes.txt", "notes.py"])
@pytest.mark.parametrize("chunk", [_leann_build, _load_documents, _create_text_chunks])
def test_a_long_paragraph_is_split(tmp_path, monkeypatch, nltk_data_refused, chunk, name):
    monkeypatch.chdir(tmp_path)
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / name).write_text(" ".join(SENTENCES), encoding="utf-8")

    texts = chunk(docs_dir, monkeypatch)

    assert len(texts) > 1
    for sentence in SENTENCES:
        assert any(sentence in text for text in texts), sentence


@pytest.mark.parametrize(
    "text",
    [
        " ".join(SENTENCES),
        "  Dr. Smith paid $3.50 (approx.) at 5 p.m. on Jan. 5.  Then he left!\tWhy?  ",
        'He said "Stop." She did not... Version 0.3.9 works, e.g. on Linux.\n\nA new line.',
        "向量检索很快。它节省存储空间。 Yes. すごい。",
        "def f(x):\n    return x.y  # Done. Next.\n",
        "no end",
        "",
    ],
)
def test_sentences_match_the_default_of_sentence_splitter(monkeypatch, text):
    monkeypatch.setattr(GlobalsHelper, "wait_for_nltk_check", lambda self: None)
    monkeypatch.setattr(globals_helper, "_punkt_tokenizer", None)
    monkeypatch.setattr("nltk.corpus.stopwords", SimpleNamespace(words=lambda language: []))

    assert chunking_utils.split_into_sentences(text) == split_by_sentence_tokenizer()(text)
