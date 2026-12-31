"""Regression tests for leann.registry project registration and backend discovery."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from leann import registry


def _create_cli_project(project_dir: Path) -> Path:
    (project_dir / ".leann" / "indexes").mkdir(parents=True, exist_ok=True)
    return project_dir


@pytest.mark.parametrize("raw_content", ["{}", "null", '"not-a-list"', "42"])
def test_register_project_directory_recovers_from_non_list_registry_json(
    tmp_path, monkeypatch, raw_content
):
    fake_home = tmp_path / "home"
    registry_file = fake_home / ".leann" / "projects.json"
    registry_file.parent.mkdir(parents=True)
    registry_file.write_text(raw_content, encoding="utf-8")

    project = _create_cli_project(tmp_path / "project")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    registry.register_project_directory(project)

    saved = json.loads(registry_file.read_text(encoding="utf-8"))
    assert saved == [str(project.resolve())]


def test_register_project_directory_creates_missing_home_parents(tmp_path, monkeypatch):
    missing_home = tmp_path / "nonexistent" / "home"
    project = _create_cli_project(tmp_path / "project")
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: missing_home))

    registry.register_project_directory(project)

    registry_file = missing_home / ".leann" / "projects.json"
    assert json.loads(registry_file.read_text(encoding="utf-8")) == [str(project.resolve())]


def test_autodiscover_backends_skips_missing_metadata_and_normalizes_pep503_names(monkeypatch):
    imported: list[str] = []

    fake_dists = [
        SimpleNamespace(metadata=None),
        SimpleNamespace(metadata={}),
        SimpleNamespace(metadata={"Name": "LEANN_Backend_HNSW"}),
        SimpleNamespace(metadata={"Name": "leann-backend-hnsw"}),
        SimpleNamespace(metadata={"Name": "leann.backend.diskann"}),
        SimpleNamespace(metadata={"Name": "unrelated-package"}),
    ]

    monkeypatch.setattr(importlib.metadata, "distributions", lambda: fake_dists)
    monkeypatch.setattr(importlib, "import_module", lambda name: imported.append(name))

    registry.autodiscover_backends()

    assert imported == ["leann_backend_diskann", "leann_backend_hnsw"]
