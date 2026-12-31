"""A file named on --docs is indexed and tracked whatever its extension is.

load_documents() reads any named file, but the sync snapshot dropped names without a
listed extension: `leann build logs --docs app.log` found nothing to do, printed
"Index up to date." and built no index.
"""

import asyncio

import pytest
from leann.cli import LeannCLI


@pytest.fixture
def build(tmp_path, monkeypatch):
    """Run `leann build proj --docs <paths>` and return the texts given to the builder."""
    monkeypatch.chdir(tmp_path)

    class RecordingBuilder:
        def __init__(self, **_kwargs):
            pass

        def add_text(self, text, metadata=None):
            texts.append(text)

        def build_index(self, index_path):
            with open(f"{index_path}.meta.json", "w", encoding="utf-8") as f:
                f.write("{}")

    texts: list[str] = []
    cli = LeannCLI()
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    monkeypatch.setattr("leann.cli.LeannBuilder", RecordingBuilder)

    def run(*options):
        texts.clear()
        asyncio.run(cli.build_index(cli.create_parser().parse_args(["build", "proj", *options])))
        return list(texts)

    return run


@pytest.mark.parametrize("name", ["app.log", "Makefile"])
def test_a_named_file_with_an_unlisted_extension_is_indexed(build, tmp_path, name):
    (tmp_path / name).write_text("disk full on node 7", encoding="utf-8")

    assert build("--docs", name) == ["disk full on node 7"]


def test_file_types_do_not_drop_a_named_file(build, tmp_path):
    (tmp_path / "notes.txt").write_text("named on its own", encoding="utf-8")

    assert build("--docs", "notes.txt", "--file-types", ".py") == ["named on its own"]


def test_an_edit_to_a_named_file_is_noticed(build, tmp_path, capsys):
    log = tmp_path / "app.log"
    log.write_text("disk full on node 7", encoding="utf-8")
    build("--docs", "app.log")
    assert build("--docs", "app.log") == []
    assert "Index up to date." in capsys.readouterr().out

    log.write_text("disk replaced on node 7", encoding="utf-8")
    assert build("--docs", "app.log") == ["disk replaced on node 7"]


def test_a_first_build_that_finds_no_file_does_not_claim_an_index(build, tmp_path, capsys):
    (tmp_path / "empty").mkdir()

    assert build("--docs", "empty") == []
    out = capsys.readouterr().out
    assert "No documents found" in out
    assert "Index up to date." not in out
