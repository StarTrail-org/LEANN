"""Offline checks for PDFs in a directory build."""

from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import fitz
import pytest
from leann import chunking_utils, cli
from llama_index.core.node_parser import SentenceSplitter


@pytest.mark.parametrize("preferred_first", [False, True])
def test_pdf_fallback_loads_only_the_requested_file(tmp_path, monkeypatch, preferred_first):
    documents = tmp_path / "docs"
    documents.mkdir()
    texts = {
        "first.pdf": "First document has a blue window.",
        "second.pdf": "Second document has a red door.",
    }
    for filename, text in texts.items():
        with fitz.open() as pdf:
            pdf.new_page().insert_text((72, 72), text)
            pdf.save(documents / filename)

    # Use real PDF fixtures and the real default reader. Force only the branch
    # choice, since these fixtures are readable by every PDF parser.
    def preferred_parser(path):
        return texts["first.pdf"] if preferred_first and Path(path).name == "first.pdf" else None

    monkeypatch.setattr(cli, "extract_pdf_text_with_pymupdf", preferred_parser)
    monkeypatch.setattr(cli, "extract_pdf_text_with_pdfplumber", lambda path: None)
    monkeypatch.setattr(
        "llama_index.core.node_parser.SentenceSplitter",
        lambda *args, **kwargs: SentenceSplitter(*args, **kwargs, tokenizer=str.split),
    )
    monkeypatch.chdir(tmp_path)
    chunks = cli.LeannCLI().load_documents(str(documents), custom_file_types=".pdf")

    assert Counter(
        (Path(chunk["metadata"]["file_path"]).name, chunk["text"]) for chunk in chunks
    ) == Counter(texts.items())


@pytest.mark.parametrize("use_ast_chunking", [False, True])
def test_pdf_chunks_carry_the_same_metadata_as_other_files(tmp_path, monkeypatch, use_ast_chunking):
    """A file_name or date filter used to skip every PDF that a directory build indexed."""
    documents = tmp_path / "docs"
    documents.mkdir()
    (documents / "notes.md").write_text("Notes about a green roof.", encoding="utf-8")
    with fitz.open() as pdf:
        pdf.new_page().insert_text((72, 72), "Report about a blue window.")
        pdf.save(documents / "report.pdf")

    def splitter(*args, **kwargs):
        return SentenceSplitter(*args, **kwargs, tokenizer=str.split)

    monkeypatch.setattr("llama_index.core.node_parser.SentenceSplitter", splitter)
    monkeypatch.setattr(chunking_utils, "SentenceSplitter", splitter)
    monkeypatch.chdir(tmp_path)
    args = cast(Any, SimpleNamespace(use_ast_chunking=use_ast_chunking))
    chunks = cli.LeannCLI().load_documents(str(documents), args=args)

    metadata = {Path(chunk["metadata"]["source"]).name: chunk["metadata"] for chunk in chunks}
    report, notes = metadata["report.pdf"], metadata["notes.md"]
    assert report["file_name"] == "report.pdf"
    assert report["file_path"] == report["source"] == str((documents / "report.pdf").resolve())
    assert report["last_modified_date"] == notes["last_modified_date"]
    assert report["creation_date"] == notes["creation_date"]
