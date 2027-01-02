"""`leann remove` deletes the index with the given name and nothing else."""

import json
from pathlib import Path

import pytest
from leann.cli import LeannCLI


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    (home / ".leann").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home


def _register(home, *projects):
    (home / ".leann" / "projects.json").write_text(json.dumps([str(p) for p in projects]))


def _write_index(directory, base="documents"):
    directory.mkdir(parents=True, exist_ok=True)
    for suffix in ("leann.meta.json", "leann.passages.jsonl", "index"):
        (directory / f"{base}.{suffix}").write_text("{}")
    return directory


def _cli_index(project, name):
    """The files of `leann build <name>`, which are called documents.* for every index."""
    directory = _write_index(project / ".leann" / "indexes" / name)
    (directory / "sync_roots.json").write_text("{}")
    return directory


def _files(root):
    return {path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("start", ["parent", "parent/.leann", "elsewhere"])
@pytest.mark.parametrize("nested_name", ["thesis", "team/minutes"])
def test_documents_is_not_the_name_of_a_nested_index(
    home, tmp_path, monkeypatch, capsys, start, nested_name
):
    parent, nested = tmp_path / "parent", tmp_path / "parent" / "nested"
    _cli_index(parent, "notes")
    _cli_index(nested, nested_name)
    _register(home, parent, nested)
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / start)
    before = _files(tmp_path)

    assert LeannCLI().remove_index("documents", force=True) is False
    assert _files(tmp_path) == before

    # `leann search` uses the same lookup and must not open it either
    assert LeannCLI()._resolve_index_path("documents") is None


def test_remove_deletes_the_own_index_called_documents(home, tmp_path, monkeypatch):
    own = _cli_index(tmp_path / "parent", "documents")
    nested = _cli_index(tmp_path / "parent" / "nested", "thesis")
    monkeypatch.chdir(tmp_path / "parent")

    assert LeannCLI().remove_index("documents", force=True) is True

    assert not own.exists()
    assert (nested / "documents.leann.meta.json").exists()


@pytest.mark.parametrize(
    "name, directory, base",
    [
        ("thesis", "nested/.leann/indexes/thesis", "documents"),
        ("documents", "nested/.leann/indexes/documents", "documents"),
        ("documents", ".", "documents"),
        ("mails", "out", "mails"),
        ("out", "out", "mails"),
    ],
    ids=[
        "nested-by-name",
        "nested-called-documents",
        "app-called-documents",
        "app-by-file",
        "app-by-directory",
    ],
)
def test_remove_still_finds_app_and_nested_indexes(
    home, tmp_path, monkeypatch, name, directory, base
):
    project = tmp_path / "project"
    index_dir = _write_index(project / directory, base)
    monkeypatch.chdir(project)

    assert LeannCLI().remove_index(name, force=True) is True

    assert not (index_dir / f"{base}.leann.meta.json").exists()


@pytest.mark.parametrize("force", [True, False], ids=["force", "confirmed"])
@pytest.mark.parametrize(
    "name", ["", ".", "..", "../..", "../../../docs", "notes/..", "link", "link/drafts", "link/.."]
)
def test_remove_does_not_leave_the_indexes_directory(home, tmp_path, monkeypatch, name, force):
    project = tmp_path / "project"
    _cli_index(project, "notes")
    (tmp_path / "docs" / "drafts").mkdir(parents=True)
    (tmp_path / "docs" / "drafts" / "thesis.txt").write_text("not an index")
    (project / ".leann" / "indexes" / "link").symlink_to(tmp_path / "docs")
    monkeypatch.chdir(project)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    before = _files(tmp_path)

    assert LeannCLI().remove_index(name, force=force) is False

    assert _files(tmp_path) == before


def test_symlinked_index_directories_still_work(home, tmp_path, monkeypatch):
    project, disk, elsewhere = (tmp_path / name for name in ("project", "disk", "elsewhere"))
    for directory in (project / ".leann", disk, elsewhere):
        directory.mkdir(parents=True)
    (project / ".leann" / "indexes").symlink_to(disk)
    notes = _cli_index(project, "notes")
    (disk / "shared").symlink_to(_write_index(tmp_path / "shared"))
    _register(home, project)
    monkeypatch.chdir(elsewhere)

    assert LeannCLI()._resolve_index_path("shared") is not None
    assert LeannCLI().remove_index("notes", force=True) is True

    assert not notes.exists()


@pytest.mark.parametrize("name, built_as", [(".", "."), ("notes/..", "."), ("team", "team")])
def test_remove_keeps_the_indexes_below(home, tmp_path, monkeypatch, name, built_as):
    # `leann build .` puts its files directly in .leann/indexes, beside the other indexes
    project = tmp_path / "project"
    _cli_index(project, "notes")
    _cli_index(project, "team/minutes")
    others = _files(project)
    _cli_index(project, built_as)
    monkeypatch.chdir(project)

    assert LeannCLI().remove_index(name, force=True) is True

    assert _files(project) == others


@pytest.mark.parametrize("force", [True, False], ids=["force", "confirmed"])
def test_a_folder_that_only_holds_indexes_is_not_an_index(home, tmp_path, monkeypatch, force):
    project = tmp_path / "project"
    _cli_index(project, "team/notes")
    _cli_index(project, "team/minutes")
    monkeypatch.chdir(project)
    monkeypatch.setattr("builtins.input", lambda _: "y")
    before = _files(project)

    assert LeannCLI().remove_index("team", force=force) is False

    assert _files(project) == before


def test_remove_the_empty_directory_of_a_failed_build(home, tmp_path, monkeypatch):
    failed = tmp_path / "project" / ".leann" / "indexes" / "failed"
    failed.mkdir(parents=True)
    monkeypatch.chdir(tmp_path / "project")

    assert LeannCLI().remove_index("failed", force=True) is True

    assert not failed.exists()


def test_remove_does_not_empty_the_target_of_a_symlink(home, tmp_path, monkeypatch):
    project = tmp_path / "project"
    _cli_index(project, "notes")
    shared = _write_index(tmp_path / "shared")
    _write_index(shared / "minutes")
    (project / ".leann" / "indexes" / "link").symlink_to(shared)
    monkeypatch.chdir(project)
    before = _files(tmp_path)

    assert LeannCLI().remove_index("link", force=True) is False

    assert _files(tmp_path) == before


def test_remove_an_index_with_a_slash_in_its_name(home, tmp_path, monkeypatch):
    project = tmp_path / "project"
    index_dir = _cli_index(project, "team/notes")
    monkeypatch.chdir(project)

    assert LeannCLI().remove_index("team/notes", force=True) is True

    assert not index_dir.exists()
