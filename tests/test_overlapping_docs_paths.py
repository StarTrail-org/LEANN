"""A file that several --docs paths cover is indexed once.

This happens with `--docs ./docs ./docs/guide`, or with a shell glob like `docs/**`, which
lists every folder and every file in it. The sync snapshots already treat it as one file.
"""

from collections import Counter

import pytest
from leann.cli import LeannCLI


@pytest.fixture
def docs(tmp_path, monkeypatch):
    guide = tmp_path / "docs" / "guide"
    guide.mkdir(parents=True)
    (tmp_path / "docs" / "office.md").write_text("Office hours", encoding="utf-8")
    (guide / "refunds.md").write_text("Refund policy", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path / "docs"


def _loaded_files(paths, **kwargs):
    chunks = LeannCLI().load_documents([str(path) for path in paths], **kwargs)
    return Counter(chunk["metadata"]["file_name"] for chunk in chunks)


@pytest.mark.parametrize(
    "paths",
    [
        ["docs", "docs/guide"],
        ["docs/guide", "docs"],
        ["docs", "docs"],
        ["docs", "docs/guide/refunds.md"],
        ["docs", "docs/guide", "docs/guide/refunds.md", "docs/office.md"],
    ],
)
def test_overlapping_paths_load_each_file_once(docs, paths):
    assert _loaded_files(paths) == {"office.md": 1, "refunds.md": 1}


def test_relative_and_absolute_path_of_one_folder(docs):
    assert _loaded_files(["docs", docs]) == {"office.md": 1, "refunds.md": 1}


def test_pdf_pages_are_kept_and_not_repeated(docs):
    import pymupdf

    with pymupdf.open() as pdf:
        for text in ("First page", "Second page"):
            pdf.new_page().insert_text((72, 72), text)
        pdf.save(docs / "guide" / "manual.pdf")

    # Named as a file, a PDF gives one document per page
    alone = _loaded_files(["docs/guide/manual.pdf"])
    assert alone == {"manual.pdf": 2}

    both = _loaded_files(["docs", "docs/guide/manual.pdf"])
    assert both == {"office.md": 1, "refunds.md": 1, "manual.pdf": 2}


def test_nested_folder_ignored_by_its_parent_is_still_loaded(docs):
    (docs / ".gitignore").write_text("guide/\n", encoding="utf-8")

    assert _loaded_files(["docs"]) == {"office.md": 1}
    assert _loaded_files(["docs", "docs/guide"]) == {"office.md": 1, "refunds.md": 1}
