"""Commands that do not build an index must start without torch, llama-index and pandas.

Importing them takes about 3 seconds, and an MCP client runs a new `leann` process for each search.
"""

import asyncio
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from leann.cli import LeannCLI

# Each passage text is its own embedding (see tests/support/vector_text_hnsw_server.py).
PASSAGES = ["1,0,0,0", "0,1,0,0", "0,0,1,0"]

RUN_LEANN = """
import sys
from leann import cli, searcher_base
from leann.embedding_server_manager import EmbeddingServerManager

searcher_base.EmbeddingServerManager = lambda backend_module_name: EmbeddingServerManager(
    "vector_text_hnsw_server"
)
try:
    cli.main()
finally:
    heavy = [m for m in ("torch", "transformers", "llama_index", "pandas") if m in sys.modules]
    print("heavy imports:", heavy)
"""


def _run_leann(project, *args):
    support = str(Path(__file__).resolve().parent / "support")
    paths = [support, *filter(None, [os.environ.get("PYTHONPATH")])]
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(paths),
        "PYTHONIOENCODING": "utf-8",
        # Path.home(), where `leann list` looks for other projects
        "HOME": str(project),
        "USERPROFILE": str(project),
    }
    result = subprocess.run(
        [sys.executable, "-c", RUN_LEANN, *args],
        cwd=project,
        env=env,
        capture_output=True,
        encoding="utf-8",
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    return result.stdout


@pytest.mark.parametrize("args", [["--help"], ["build", "--help"], ["list"]])
def test_light_commands_skip_the_build_libraries(tmp_path, args):
    assert "heavy imports: []" in _run_leann(tmp_path, *args)


def test_search_skips_the_build_libraries(tmp_path):
    pytest.importorskip("leann_backend_hnsw")
    from leann.api import LeannBuilder

    index_dir = tmp_path / ".leann" / "indexes" / "demo"
    index_dir.mkdir(parents=True)
    builder = LeannBuilder(backend_name="hnsw", embedding_model="vector-text", dimensions=4)
    for text in PASSAGES:
        builder.add_text(text)
    vectors = np.array([text.split(",") for text in PASSAGES], dtype=np.float32)
    builder.build_index_from_arrays(str(index_dir / "documents.leann"), PASSAGES, vectors)

    out = _run_leann(tmp_path, "search", "demo", "0,1,0,0", "--top-k", "1", "--no-daemon")

    assert "0,1,0,0" in out.split("Search results", 1)[1]
    assert "heavy imports: []" in out


@pytest.mark.parametrize(
    "has_cuda,expected",
    [(True, "BAAI/bge-base-en-v1.5"), (False, "sentence-transformers/all-MiniLM-L6-v2")],
)
def test_build_picks_the_default_embedding_model(tmp_path, monkeypatch, has_cuda, expected):
    class RecordingBuilder:
        def __init__(self, **kwargs):
            models.append(kwargs["embedding_model"])

        def add_text(self, text, metadata=None):
            pass

        def build_index(self, index_path):
            pass

    models: list[str] = []
    monkeypatch.chdir(tmp_path)
    (tmp_path / "notes.txt").write_text("A short note.", encoding="utf-8")
    cuda = SimpleNamespace(is_available=lambda: has_cuda)
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    monkeypatch.setattr("leann.embedding_compute.get_model_token_limit", lambda *a, **k: 512)
    monkeypatch.setattr("leann.cli.LeannBuilder", RecordingBuilder)
    cli = LeannCLI()
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)

    for options in ([], ["--embedding-model", "my/model"]):
        args = ["build", "demo", "--docs", "notes.txt", "--force", *options]
        asyncio.run(cli.build_index(cli.create_parser().parse_args(args)))

    assert models == [expected, "my/model"]
