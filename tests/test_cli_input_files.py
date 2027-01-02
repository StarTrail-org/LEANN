"""Explicit files named on --docs load independently even when a sibling fails.

LeannCLI.load_documents() used to group explicit files by parent directory and pass
the whole list to one SimpleDirectoryReader call. When any file in the group raised
(for example ImportError for a missing optional reader dependency such as docx2txt,
or OSError when reading a file), the exception aborted the batch and dropped valid
siblings in the same directory.

Offline: no network, no model downloads.
"""

from pathlib import Path

import pytest
from leann import cli
from llama_index.core import SimpleDirectoryReader


def _make_failing_reader(real_reader, failing_names: dict[str, Exception], calls: list[dict]):
    class StubSimpleDirectoryReader:
        supported_suffix_fn = staticmethod(real_reader.supported_suffix_fn)

        def __init__(self, input_dir=None, **kwargs):
            self.input_files = list(kwargs.get("input_files") or [])
            calls.append({"input_dir": input_dir, **kwargs})
            self._error = next(
                (
                    failing_names[Path(path).name]
                    for path in self.input_files
                    if Path(path).name in failing_names
                ),
                None,
            )
            self._real = None if self._error is not None else real_reader(input_dir, **kwargs)

        def load_data(self):
            if self._error is not None:
                raise self._error
            assert self._real is not None
            return self._real.load_data()

    return StubSimpleDirectoryReader


@pytest.mark.parametrize(
    "error",
    [
        ImportError("docx2txt is required"),
        ValueError("invalid document"),
        OSError("permission denied"),
        RuntimeError("corrupt file"),
    ],
    ids=["import-error", "value-error", "os-error", "runtime-error"],
)
def test_failing_explicit_file_does_not_drop_siblings(tmp_path, monkeypatch, capsys, error):
    good_before = tmp_path / "before.md"
    bad = tmp_path / "broken.docx"
    good_after = tmp_path / "after.txt"
    good_before.write_text("First valid sibling.", encoding="utf-8")
    bad.write_bytes(b"placeholder")
    good_after.write_text("Second valid sibling.", encoding="utf-8")

    calls: list[dict] = []
    monkeypatch.setattr(
        "llama_index.core.SimpleDirectoryReader",
        _make_failing_reader(SimpleDirectoryReader, {"broken.docx": error}, calls),
    )

    chunks = cli.LeannCLI().load_documents([str(good_before), str(bad), str(good_after)])
    out = capsys.readouterr().out

    assert [(Path(c["metadata"]["source"]).name, c["text"]) for c in chunks] == [
        ("before.md", "First valid sibling."),
        ("after.txt", "Second valid sibling."),
    ]
    assert [c["input_files"] for c in calls] == [[str(good_before)], [str(bad)], [str(good_after)]]
    default_extractor = cli._build_text_file_extractor()
    assert all(c["file_extractor"].keys() == default_extractor.keys() for c in calls)
    assert all(c["filename_as_id"] is True for c in calls)
    assert f"Could not load file {bad}: {error}" in out
    assert "Loaded 2 documents" in out


def test_all_explicit_files_failing_returns_empty(tmp_path, monkeypatch, capsys):
    first = tmp_path / "first.docx"
    second = tmp_path / "second.pptx"
    first.write_bytes(b"placeholder")
    second.write_bytes(b"placeholder")

    errors = {
        "first.docx": ImportError("docx2txt is required"),
        "second.pptx": RuntimeError("corrupt deck"),
    }
    calls: list[dict] = []
    monkeypatch.setattr(
        "llama_index.core.SimpleDirectoryReader",
        _make_failing_reader(SimpleDirectoryReader, errors, calls),
    )

    chunks = cli.LeannCLI().load_documents([str(first), str(second)])
    out = capsys.readouterr().out

    assert chunks == []
    assert [c["input_files"] for c in calls] == [[str(first)], [str(second)]]
    assert f"Could not load file {first}: {errors['first.docx']}" in out
    assert f"Could not load file {second}: {errors['second.pptx']}" in out
    assert "✅ Loaded" not in out


def test_explicit_file_failure_preserves_custom_text_extractor_and_source(
    tmp_path, monkeypatch, capsys
):
    text = "Recette: crème brûlée."
    bad = tmp_path / "broken.docx"
    rst = tmp_path / "notes.rst"
    txt = tmp_path / "notes.txt"
    bad.write_bytes(b"placeholder")
    rst.write_bytes(text.encode("cp1252"))
    txt.write_bytes(text.encode("cp1252"))

    calls: list[dict] = []
    monkeypatch.setattr(
        "llama_index.core.SimpleDirectoryReader",
        _make_failing_reader(
            SimpleDirectoryReader, {"broken.docx": ImportError("docx2txt is required")}, calls
        ),
    )

    chunks = cli.LeannCLI().load_documents(
        [str(bad), str(rst), str(txt)],
        custom_file_types="rst",
    )
    out = capsys.readouterr().out

    assert [(c["metadata"]["source"], c["text"]) for c in chunks] == [
        (str(rst), text),
        (str(txt), text),
    ]
    assert all(c["filename_as_id"] is True for c in calls)
    assert all(".rst" in c["file_extractor"] and ".txt" in c["file_extractor"] for c in calls)
    assert f"Could not load file {bad}: docx2txt is required" in out
