"""`leann build` skips git submodules, and only them."""

import pytest
from leann.cli import LeannCLI

GITMODULES = """\
[submodule "src/vendor/zlib"]
\tpath = src/vendor/zlib
\turl = https://example.com/zlib.git
[submodule "docs-theme"]
\tpath = docs-theme
\turl = https://example.com/theme.git
"""


@pytest.fixture
def repo(tmp_path, monkeypatch):
    for name in (".git", "src/vendor/zlib", "docs", "docs-theme"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / ".gitmodules").write_text(GITMODULES, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.parametrize("name", ["src/vendor/zlib", "docs-theme"])
def test_submodule_is_detected(repo, name):
    assert LeannCLI()._is_git_submodule(repo / name)


@pytest.mark.parametrize("name", ["src", "src/vendor", "docs", "."])
def test_directory_sharing_a_submodule_path_prefix_is_not_a_submodule(repo, name):
    assert not LeannCLI()._is_git_submodule(repo / name)
