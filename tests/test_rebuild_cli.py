import asyncio
import json
import pickle
from pathlib import Path

import numpy as np
import pytest
from leann.cli import LeannCLI
from leann.registry import register_project_directory


def test_reconstruct_build_args_replays_stored_build_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    docs_file = docs_root / "only.md"
    docs_file.write_text("hello", encoding="utf-8")

    cli = LeannCLI()
    index_dir = tmp_path / ".leann" / "indexes" / "sample"
    index_dir.mkdir(parents=True)
    meta_path = index_dir / "documents.leann.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "backend_name": "hnsw",
                "embedding_model": "text-embedding-3-small",
                "embedding_mode": "openai",
                "backend_kwargs": {
                    "graph_degree": 32,
                    "complexity": 64,
                    "num_threads": 1,
                    "is_compact": False,
                    "is_recompute": True,
                },
                "embedding_options": {
                    "base_url": "https://metadata.example/v1",
                    "api_key": "secret-should-not-be-replayed",
                    "build_prompt_template": "metadata passage: ",
                    "query_prompt_template": "metadata query: ",
                },
            }
        ),
        encoding="utf-8",
    )
    sync_config = {
        "roots": [str(docs_root)],
        "include_extensions": [".md"],
        "ignore_patterns": ["**/.*"],
        "build_config": {
            "docs": [str(docs_file.resolve())],
            "file_types": ".md,.txt",
            "include_hidden": True,
            "doc_chunk_size": 384,
            "doc_chunk_overlap": 96,
            "code_chunk_size": 640,
            "code_chunk_overlap": 80,
            "use_ast_chunking": True,
            "ast_chunk_size": 420,
            "ast_chunk_overlap": 72,
            "ast_fallback_traditional": True,
            "graph_degree": 48,
            "complexity": 96,
            "num_threads": 4,
            "compact": True,
            "recompute": False,
            "embedding_api_base": "https://stored.example/v1",
            "embedding_prompt_template": "stored passage: ",
            "query_prompt_template": "stored query: ",
        },
    }
    (index_dir / "sync_roots.json").write_text(json.dumps(sync_config), encoding="utf-8")

    reconstructed = cli._reconstruct_build_args("sample", force=True)

    assert reconstructed is not None
    assert "--embedding-api-key" not in reconstructed
    parsed = cli.create_parser().parse_args(reconstructed)
    assert parsed.docs == [str(docs_file.resolve())]
    assert parsed.file_types == ".md,.txt"
    assert parsed.include_hidden is True
    assert parsed.doc_chunk_size == 384
    assert parsed.doc_chunk_overlap == 96
    assert parsed.code_chunk_size == 640
    assert parsed.code_chunk_overlap == 80
    assert parsed.use_ast_chunking is True
    assert parsed.ast_chunk_size == 420
    assert parsed.ast_chunk_overlap == 72
    assert parsed.graph_degree == 48
    assert parsed.complexity == 96
    assert parsed.num_threads == 4
    assert parsed.compact is True
    assert parsed.recompute is False
    assert parsed.embedding_api_base == "https://stored.example/v1"
    assert parsed.embedding_prompt_template == "stored passage: "
    assert parsed.query_prompt_template == "stored query: "
    assert parsed.force is True


def test_reconstruct_build_args_falls_back_to_metadata_and_sync_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs_root = tmp_path / "docs"
    docs_root.mkdir()

    cli = LeannCLI()
    index_dir = tmp_path / ".leann" / "indexes" / "legacy"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text(
        json.dumps(
            {
                "backend_name": "hnsw",
                "embedding_model": "facebook/contriever",
                "embedding_mode": "ollama",
                "backend_kwargs": {
                    "graph_degree": 40,
                    "complexity": 88,
                    "num_threads": 3,
                    "is_compact": True,
                    "is_recompute": False,
                },
                "embedding_options": {
                    "host": "http://ollama.example:11434",
                    "prompt_template": "passage: ",
                },
            }
        ),
        encoding="utf-8",
    )
    (index_dir / "sync_roots.json").write_text(
        json.dumps(
            {
                "roots": [str(docs_root)],
                "include_extensions": [".md", ".py"],
                "ignore_patterns": None,
            }
        ),
        encoding="utf-8",
    )

    reconstructed = cli._reconstruct_build_args("legacy")

    assert reconstructed is not None
    parsed = cli.create_parser().parse_args(reconstructed)
    assert parsed.docs == [str(docs_root)]
    assert parsed.file_types == ".md,.py"
    assert parsed.include_hidden is True
    assert parsed.graph_degree == 40
    assert parsed.complexity == 88
    assert parsed.num_threads == 3
    assert parsed.compact is True
    assert parsed.recompute is False
    assert parsed.embedding_host == "http://ollama.example:11434"
    # No recorded passage_id_scheme: the replayed build keeps the sequential default.
    assert parsed.id_scheme == "sequential"
    assert parsed.embedding_prompt_template == "passage: "


def test_reconstruct_build_args_accepts_explicit_files_only(tmp_path, monkeypatch):
    # `leann build --docs a.md b.md` records the files under "files" and leaves "roots" empty.
    monkeypatch.chdir(tmp_path)
    doc = tmp_path / "notes.md"
    doc.write_text("note", encoding="utf-8")

    cli = LeannCLI()
    index_dir = tmp_path / ".leann" / "indexes" / "files-only"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text(
        json.dumps({"backend_name": "hnsw"}), encoding="utf-8"
    )
    (index_dir / "sync_roots.json").write_text(
        json.dumps({"directories": [], "files": [str(doc)], "roots": []}),
        encoding="utf-8",
    )

    reconstructed = cli._reconstruct_build_args("files-only")

    assert reconstructed is not None
    assert cli.create_parser().parse_args(reconstructed).docs == [str(doc)]


def test_successful_full_build_persists_rebuild_config(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    docs_file = docs_root / "only.py"
    docs_file.write_text("def hello():\n    return 'world'\n", encoding="utf-8")

    cli = LeannCLI()
    args = cli.create_parser().parse_args(
        [
            "build",
            "sample",
            "--docs",
            str(docs_file),
            "--backend-name",
            "hnsw",
            "--file-types",
            ".py",
            "--include-hidden",
            "--doc-chunk-size",
            "10",
            "--doc-chunk-overlap",
            "12",
            "--code-chunk-size",
            "20",
            "--code-chunk-overlap",
            "25",
            "--use-ast-chunking",
            "--ast-chunk-size",
            "123",
            "--ast-chunk-overlap",
            "17",
            "--graph-degree",
            "44",
            "--complexity",
            "77",
            "--num-threads",
            "2",
            "--compact",
            "--no-recompute",
        ]
    )

    class FakeSynchronizer:
        def detect_changes(self):
            return {str(docs_file.resolve())}, set(), set()

        def create_snapshot(self):
            pass

    class SuccessfulBuilder:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def add_text(self, _text, metadata=None):
            pass

        def build_index(self, index_path):
            target_dir = Path(index_path).parent
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "documents.leann.meta.json").write_text(
                json.dumps(
                    {
                        "backend_name": self.kwargs["backend_name"],
                        "embedding_model": self.kwargs["embedding_model"],
                        "embedding_mode": self.kwargs["embedding_mode"],
                        "backend_kwargs": {
                            "graph_degree": self.kwargs["graph_degree"],
                            "complexity": self.kwargs["complexity"],
                            "num_threads": self.kwargs["num_threads"],
                            "is_compact": self.kwargs["is_compact"],
                            "is_recompute": self.kwargs["is_recompute"],
                        },
                    }
                ),
                encoding="utf-8",
            )

    monkeypatch.setattr(cli, "_build_synchronizers", lambda *_args, **_kwargs: [FakeSynchronizer()])
    monkeypatch.setattr(
        cli,
        "load_documents",
        lambda *_args, **_kwargs: [{"text": "rebuilt", "metadata": {"file_path": str(docs_file)}}],
    )
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    monkeypatch.setattr("leann.cli.LeannBuilder", SuccessfulBuilder)

    asyncio.run(cli.build_index(args))

    sync_config = json.loads(
        (tmp_path / ".leann" / "indexes" / "sample" / "sync_roots.json").read_text(encoding="utf-8")
    )
    build_config = sync_config["build_config"]
    assert build_config["docs"] == [str(docs_file.resolve())]
    assert build_config["file_types"] == ".py"
    assert build_config["include_hidden"] is True
    assert build_config["doc_chunk_size"] == 10
    assert build_config["doc_chunk_overlap"] == 9
    assert build_config["code_chunk_size"] == 20
    assert build_config["code_chunk_overlap"] == 19
    assert build_config["use_ast_chunking"] is True
    assert build_config["ast_chunk_size"] == 123
    assert build_config["ast_chunk_overlap"] == 17
    assert build_config["graph_degree"] == 44
    assert build_config["complexity"] == 77
    assert build_config["num_threads"] == 2
    assert build_config["compact"] is True
    assert build_config["recompute"] is False


def test_full_rebuild_failure_preserves_existing_index(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    docs_file = docs_root / "only.md"
    docs_file.write_text("hello", encoding="utf-8")

    cli = LeannCLI()
    index_dir = tmp_path / ".leann" / "indexes" / "sample"
    index_dir.mkdir(parents=True)
    meta_path = index_dir / "documents.leann.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "backend_name": "hnsw",
                "embedding_model": "facebook/contriever",
                "embedding_mode": "sentence-transformers",
                "backend_kwargs": {"is_compact": False, "is_recompute": True},
            }
        ),
        encoding="utf-8",
    )
    passages_file = index_dir / "documents.leann.passages.jsonl"
    passages_file.write_text(
        json.dumps({"id": "old", "text": "old text", "metadata": {}}) + "\n",
        encoding="utf-8",
    )
    offset_file = index_dir / "documents.leann.passages.idx"
    with open(offset_file, "wb") as f:
        pickle.dump({"old": 0}, f)
    original_artifacts = {
        path: path.read_bytes() for path in (meta_path, passages_file, offset_file)
    }
    args = cli.create_parser().parse_args(
        [
            "build",
            "sample",
            "--docs",
            str(docs_file),
            "--backend-name",
            "hnsw",
            "--force",
        ]
    )
    built_paths: list[str] = []

    class FakeSynchronizer:
        def create_snapshot(self):
            pass

    class FailingBuilder:
        def __init__(self, **_kwargs):
            pass

        def add_text(self, _text, metadata=None):
            pass

        def build_index(self, index_path):
            built_paths.append(index_path)
            target_dir = Path(index_path).parent
            target_dir.mkdir(parents=True, exist_ok=True)
            (target_dir / "documents.leann.passages.jsonl").write_text(
                json.dumps({"id": "new", "text": "new text", "metadata": {}}) + "\n",
                encoding="utf-8",
            )
            raise RuntimeError("simulated build failure")

    monkeypatch.setattr(cli, "_build_synchronizers", lambda *_args, **_kwargs: [FakeSynchronizer()])
    monkeypatch.setattr(
        cli,
        "load_documents",
        lambda *_args, **_kwargs: [{"text": "rebuilt", "metadata": {"file_path": str(docs_file)}}],
    )
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    monkeypatch.setattr("leann.cli.LeannBuilder", FailingBuilder)

    with pytest.raises(RuntimeError, match="simulated build failure"):
        asyncio.run(cli.build_index(args))

    assert built_paths
    assert built_paths[0] != str(index_dir / "documents.leann")
    assert {
        path: path.read_bytes() for path in (meta_path, passages_file, offset_file)
    } == original_artifacts
    assert not list(index_dir.parent.glob(".sample.rebuild-*"))


@pytest.mark.parametrize("scheme", ["content-hash", "sequential"])
def test_reconstruct_build_args_keeps_passage_id_scheme(tmp_path, monkeypatch, scheme):
    # `leann rebuild` and `leann watch` replay the build through these args; without
    # --id-scheme the parser default (sequential) renumbered a content-hash index.
    monkeypatch.chdir(tmp_path)
    docs_root = tmp_path / "docs"
    docs_root.mkdir()

    cli = LeannCLI()
    index_dir = tmp_path / ".leann" / "indexes" / "hashed"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text(
        json.dumps({"backend_name": "hnsw", "passage_id_scheme": scheme}), encoding="utf-8"
    )
    (index_dir / "sync_roots.json").write_text(
        json.dumps({"roots": [str(docs_root)]}), encoding="utf-8"
    )

    reconstructed = cli._reconstruct_build_args("hashed", force=True)

    assert reconstructed is not None
    assert cli.create_parser().parse_args(reconstructed).id_scheme == scheme


@pytest.mark.parametrize(
    "stored, requested, rebuild",
    [
        ("team-a/encoder", "team-b/encoder", True),
        ("team-a/encoder", "encoder", True),
        ("sentence-transformers/all-MiniLM-L6-v2", "all-MiniLM-L6-v2", False),
        ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2", False),
        ("sentence-transformers/local", "local", True),
    ],
)
def test_incremental_build_checks_the_model_namespace(
    tmp_path, monkeypatch, stored, requested, rebuild
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "local").mkdir()
    docs = tmp_path / "docs"
    docs.mkdir()
    embedded = []

    def embed(texts, *args, **kwargs):
        if kwargs.get("is_build"):
            embedded.extend(texts)
        return np.array([[len(text), 1.0] for text in texts], dtype=np.float32)

    monkeypatch.setattr("leann.api.compute_embeddings", embed)
    monkeypatch.setattr("leann.embedding_compute.get_model_token_limit", lambda *a, **kw: 512)
    cli = LeannCLI()
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    build = ["build", "sample", "--docs", str(docs), "--no-recompute", "--embedding-model"]

    (docs / "a.md").write_text("first", encoding="utf-8")
    asyncio.run(cli.build_index(cli.create_parser().parse_args([*build, stored])))
    embedded.clear()
    (docs / "b.md").write_text("second", encoding="utf-8")
    asyncio.run(cli.build_index(cli.create_parser().parse_args([*build, requested])))

    assert sorted(embedded) == (["first", "second"] if rebuild else ["second"])
    index = cli.indexes_dir / "sample"
    meta = json.loads((index / "documents.leann.meta.json").read_text(encoding="utf-8"))
    assert meta["embedding_model"] == (requested if rebuild else stored)
    passages = (index / "documents.leann.passages.jsonl").read_text(encoding="utf-8")
    assert sorted(json.loads(line)["text"] for line in passages.splitlines()) == ["first", "second"]


def test_rebuild_keeps_backend_options_after_an_update_without_them(tmp_path, monkeypatch):
    # The update records its own command's options, None for each one it was not given, while
    # the index keeps the graph that the options of its first build made.
    monkeypatch.chdir(tmp_path)
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    (docs_root / "first.md").write_text("alpine lakes freeze", encoding="utf-8")

    def embed(texts, *_args, **_kwargs):
        return np.array([[len(text), 1.0] for text in texts], dtype=np.float32)

    monkeypatch.setattr("leann.api.compute_embeddings", embed)
    cli = LeannCLI()
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    build = ["build", "sample", "--docs", str(docs_root)]
    options = ["--graph-degree", "16", "--complexity", "96", "--num-threads", "2"]
    options += ["--no-recompute"]

    def run(arguments):
        asyncio.run(cli.build_index(cli.create_parser().parse_args(arguments)))

    run([*build, *options])
    (docs_root / "second.md").write_text("coral reefs grow slowly", encoding="utf-8")
    run(build)

    index_dir = tmp_path / ".leann" / "indexes" / "sample"
    meta = json.loads((index_dir / "documents.leann.meta.json").read_text(encoding="utf-8"))
    assert meta["total_passages"] == 2
    assert meta["backend_kwargs"]["graph_degree"] == 16
    assert meta["is_pruned"] is False

    replayed = cli.create_parser().parse_args(cli._reconstruct_build_args("sample", force=True))
    assert (replayed.graph_degree, replayed.complexity, replayed.num_threads) == (16, 96, 2)
    assert replayed.recompute is False


@pytest.mark.parametrize("flag, recompute", [([], True), (["--no-recompute"], False)])
def test_rebuild_follows_an_update_that_asks_for_no_recompute(
    tmp_path, monkeypatch, flag, recompute
):
    monkeypatch.chdir(tmp_path)
    docs_root = tmp_path / "docs"
    docs_root.mkdir()
    (docs_root / "first.md").write_text("alpine lakes freeze", encoding="utf-8")
    monkeypatch.setattr(
        "leann.api.compute_embeddings",
        lambda texts, *_args, **_kwargs: np.ones((len(texts), 2), dtype=np.float32),
    )
    cli = LeannCLI()
    monkeypatch.setattr(cli, "register_project_dir", lambda: None)
    # Adding to an index without stored embeddings would start an embedding server.
    monkeypatch.setattr(cli, "_incremental_add_only", lambda *_args: True)
    build = ["build", "sample", "--docs", str(docs_root)]

    asyncio.run(cli.build_index(cli.create_parser().parse_args(build)))
    (docs_root / "second.md").write_text("coral reefs grow slowly", encoding="utf-8")
    asyncio.run(cli.build_index(cli.create_parser().parse_args([*build, *flag])))

    replayed = cli.create_parser().parse_args(cli._reconstruct_build_args("sample", force=True))
    assert replayed.recompute is recompute


@pytest.mark.parametrize("command", [["rebuild", "notes"], ["watch", "notes", "--once"]])
def test_rebuild_and_watch_update_the_index_of_another_project(tmp_path, monkeypatch, command):
    """An index found in another registered project is updated there, not copied to the cwd."""
    home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", lambda: home)
    project = tmp_path / "project"
    docs_root = project / "docs"
    docs_root.mkdir(parents=True)
    (docs_root / "a.md").write_text("first note", encoding="utf-8")
    index_dir = project / ".leann" / "indexes" / "notes"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text(
        json.dumps({"backend_name": "hnsw"}), encoding="utf-8"
    )
    (index_dir / "sync_roots.json").write_text(
        json.dumps({"directories": [str(docs_root)], "ignore_patterns": ["**/.*"]}),
        encoding="utf-8",
    )
    register_project_directory(project)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    cli = LeannCLI()
    built: list[Path] = []

    async def fake_build_index(args):
        built.append(Path(cli.get_index_path(args.index_name)).parent)
        cli.register_project_dir()

    monkeypatch.setattr(cli, "build_index", fake_build_index)
    asyncio.run(cli.run(cli.create_parser().parse_args(command)))

    assert [path.resolve() for path in built] == [index_dir.resolve()]
    registered = json.loads((home / ".leann" / "projects.json").read_text(encoding="utf-8"))
    assert registered == [str(project.resolve())]
