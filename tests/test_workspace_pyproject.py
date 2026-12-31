"""Checks that the dev workspace installs every backend the leann package ships."""

from pathlib import Path

import pytest
from packaging.requirements import Requirement

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - fallback for Python < 3.11
    tomllib = pytest.importorskip("tomli")

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_pyproject(path):
    return tomllib.loads(path.read_text())


def _leann_backends():
    data = _load_pyproject(REPO_ROOT / "packages" / "leann" / "pyproject.toml")
    names = (Requirement(dep).name for dep in data["project"]["dependencies"])
    return sorted(name for name in names if name.startswith("leann-backend-"))


@pytest.mark.parametrize("backend", _leann_backends())
def test_workspace_installs_leann_backend(backend):
    data = _load_pyproject(REPO_ROOT / "pyproject.toml")
    project = data["project"]
    requirements = list(project["dependencies"])
    for extra in project.get("optional-dependencies", {}).values():
        requirements.extend(extra)

    assert backend in {Requirement(dep).name for dep in requirements}
    assert backend in data["tool"]["uv"]["sources"]
