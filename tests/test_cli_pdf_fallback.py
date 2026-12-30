"""Offline checks for the PDF fallback in a directory build."""

from collections import Counter
from pathlib import Path

import fitz
import pytest
from leann import cli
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
