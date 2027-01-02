"""Regression tests for CodeRAG directory exclusion filtering."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from apps.code_rag import CodeRAG


def _make_args(repo_dir: Path | str, **overrides) -> SimpleNamespace:
    defaults = {
        "repo_dir": str(repo_dir),
        "include_extensions": [".py"],
        "exclude_dirs": [
            ".git",
            "__pycache__",
            "node_modules",
            "venv",
            ".venv",
            "build",
            "dist",
            "target",
        ],
        "max_file_size": 1_000_000,
        "ast_chunk_size": 512,
        "ast_chunk_overlap": 64,
        "max_items": -1,
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


@pytest.mark.parametrize("parent_name", ["build", "target", "dist"])
def test_code_rag_indexes_repo_under_excluded_parent_dir(tmp_path: Path, parent_name: str):
    repo = tmp_path / parent_name / "my_project"
    (repo / "src").mkdir(parents=True)
    (repo / "build").mkdir(parents=True)
    (repo / "src" / "app.py").write_text('def greet():\n    return "hello from app"\n')
    (repo / "build" / "generated.py").write_text('def generated():\n    return "excluded output"\n')

    chunks = asyncio.run(CodeRAG().load_data(_make_args(repo)))
    joined = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in chunks)

    assert chunks
    assert "hello from app" in joined
    assert "excluded output" not in joined


def test_code_rag_indexes_repo_whose_own_name_is_excluded(tmp_path: Path):
    repo = tmp_path / "build"
    (repo / "build").mkdir(parents=True)
    (repo / "main.py").write_text('def main():\n    return "root module"\n')
    (repo / "build" / "nested.py").write_text('def nested():\n    return "nested build artifact"\n')

    chunks = asyncio.run(CodeRAG().load_data(_make_args(repo)))
    joined = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in chunks)

    assert chunks
    assert "root module" in joined
    assert "nested build artifact" not in joined


def test_code_rag_handles_relative_repo_dir_under_excluded_parent(tmp_path: Path, monkeypatch):
    repo = tmp_path / "dist" / "pkg"
    (repo / "target").mkdir(parents=True)
    (repo / "app.py").write_text('def run():\n    return "relative repo file"\n')
    (repo / "target" / "out.py").write_text('def out():\n    return "inner target file"\n')

    monkeypatch.chdir(repo)
    chunks = asyncio.run(CodeRAG().load_data(_make_args(".")))
    joined = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in chunks)

    assert chunks
    assert "relative repo file" in joined
    assert "inner target file" not in joined


def test_code_rag_handles_symlinked_repo_under_excluded_parent(tmp_path: Path):
    real_repo = tmp_path / "target" / "real_repo"
    (real_repo / "dist").mkdir(parents=True)
    (real_repo / "app.py").write_text('def work():\n    return "symlinked repo file"\n')
    (real_repo / "dist" / "bundle.py").write_text('def bundle():\n    return "inner dist file"\n')

    link_parent = tmp_path / "build"
    link_parent.mkdir()
    link_repo = link_parent / "workspace_link"
    link_repo.symlink_to(real_repo)

    chunks = asyncio.run(CodeRAG().load_data(_make_args(link_repo)))
    joined = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in chunks)

    assert chunks
    assert "symlinked repo file" in joined
    assert "inner dist file" not in joined


def test_code_rag_excludes_nested_excluded_directory(tmp_path: Path):
    repo = tmp_path / "proj"
    (repo / "src" / "build").mkdir(parents=True)
    (repo / "src" / "ok.py").write_text('def ok():\n    return "nested keep"\n')
    (repo / "src" / "build" / "x.py").write_text('def x():\n    return "nested build excluded"\n')

    chunks = asyncio.run(CodeRAG().load_data(_make_args(repo)))
    joined = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in chunks)

    assert chunks
    assert "nested keep" in joined
    assert "nested build excluded" not in joined


def test_code_rag_excludes_matching_file_name(tmp_path: Path):
    repo = tmp_path / "proj"
    repo.mkdir(parents=True)
    (repo / "keep.py").write_text('def keep():\n    return "kept file"\n')
    (repo / "gen.py").write_text('def gen():\n    return "generated file"\n')

    chunks = asyncio.run(CodeRAG().load_data(_make_args(repo, exclude_dirs=["gen.py"])))
    joined = "\n".join(c["text"] if isinstance(c, dict) else str(c) for c in chunks)

    assert chunks
    assert "kept file" in joined
    assert "generated file" not in joined
