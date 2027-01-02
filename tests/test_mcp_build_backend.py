"""leann_build must update an existing index with the backend it was built with.

`leann build` defaults to HNSW and the MCP tool used to pass `--backend-name=ivf` whenever the
caller named no backend. On an index made by `leann build my-project --docs ...` (the MCP
README's quick start), adding a file then failed with "Index was built with backend 'hnsw',
cannot update with 'ivf'", and editing one started a full rebuild with the IVF backend.
"""

import json
from importlib.machinery import SourceFileLoader
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

module_path = Path(__file__).resolve().parents[1] / "packages/leann-core/src/leann/mcp.py"
mcp = ModuleType("leann_mcp_build_backend_test")
SourceFileLoader(mcp.__name__, str(module_path)).exec_module(mcp)


def _command_passed_to_cli(
    base_dir,
    monkeypatch,
    arguments,
    existing_backend=None,
    model="sentence-transformers/all-MiniLM-L6-v2",
    embedding_options=None,
):
    if existing_backend is not None:
        index_dir = base_dir / ".leann" / "indexes" / "my-project"
        index_dir.mkdir(parents=True)
        (index_dir / "documents.leann.meta.json").write_text(
            json.dumps(
                {
                    "backend_name": existing_backend,
                    "embedding_model": model,
                    "embedding_mode": "sentence-transformers",
                    "embedding_options": embedding_options,
                }
            ),
            encoding="utf-8",
        )
    monkeypatch.setattr(mcp, "_base_dir", str(base_dir))
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="ok", stderr="")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)
    mcp.handle_build(1, {"docs": ["src"], **arguments})

    (command,) = calls
    return command


def _backend_passed_to_cli(*args, **kwargs):
    command = _command_passed_to_cli(*args, **kwargs)
    flags = [arg for arg in command if arg.startswith("--backend-name=")]
    assert len(flags) == 1
    return flags[0].split("=", 1)[1]


@pytest.mark.parametrize("existing_backend", ["hnsw", "ivf"])
def test_an_existing_index_keeps_its_backend(tmp_path, monkeypatch, existing_backend):
    backend = _backend_passed_to_cli(
        tmp_path, monkeypatch, {"index_name": "my-project"}, existing_backend
    )
    assert backend == existing_backend


def test_a_new_index_still_defaults_to_ivf(tmp_path, monkeypatch):
    assert _backend_passed_to_cli(tmp_path, monkeypatch, {"index_name": "my-project"}) == "ivf"


def test_an_explicit_backend_still_wins(tmp_path, monkeypatch):
    backend = _backend_passed_to_cli(
        tmp_path, monkeypatch, {"index_name": "my-project", "backend_name": "ivf"}, "hnsw"
    )
    assert backend == "ivf"


def test_an_index_named_after_the_directory_keeps_its_backend_and_model(tmp_path, monkeypatch):
    project = tmp_path / "my-project"
    project.mkdir()
    command = _command_passed_to_cli(
        project, monkeypatch, {}, existing_backend="hnsw", model="facebook/contriever"
    )
    # The CLI picks the name itself; the tool only has to look up the same index.
    assert command[command.index("build") + 1] == "--docs"
    assert "--backend-name=hnsw" in command
    assert "--embedding-model=facebook/contriever" in command


@pytest.mark.parametrize("force", [False, True])
@pytest.mark.parametrize(
    ("saved", "document", "query"),
    [
        ({}, None, None),
        ({"prompt_template": "shared: "}, "shared: ", "shared: "),
        (
            {"build_prompt_template": "--passage ", "query_prompt_template": "ask: "},
            "--passage ",
            "ask: ",
        ),
        ({"query_prompt_template": "ask: "}, None, "ask: "),
        ({"build_prompt_template": "doc: "}, "doc: ", None),
    ],
)
def test_build_keeps_the_document_and_query_prefixes(
    tmp_path, monkeypatch, saved, document, query, force
):
    from leann.cli import LeannCLI

    monkeypatch.chdir(tmp_path)
    command = _command_passed_to_cli(
        tmp_path,
        monkeypatch,
        {"index_name": "my-project", "force": force},
        existing_backend="ivf",
        embedding_options={**saved, "api_key": "not-for-the-command-line"},
    )
    assert all("not-for-the-command-line" not in arg for arg in command)

    cli = LeannCLI()
    args = cli.create_parser().parse_args(command[command.index("build") :])
    assert args.force is force
    options = cli._build_embedding_options(args)
    shared = options.get("prompt_template")
    assert options.get("build_prompt_template", shared) == document
    assert (options.get("query_prompt_template", shared) or None) == query
