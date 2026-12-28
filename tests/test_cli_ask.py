import asyncio
import builtins
import io
import json
from pathlib import Path

from leann import cli as cli_module
from leann.cli import LeannCLI


def test_cli_ask_accepts_positional_query(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    cli = LeannCLI()
    parser = cli.create_parser()

    args = parser.parse_args(["ask", "my-docs", "Where are prompts configured?"])

    assert args.command == "ask"
    assert args.index_name == "my-docs"
    assert args.query == "Where are prompts configured?"


def test_cli_ask_parses_metadata_filters_flag():
    cli = LeannCLI()
    parser = cli.create_parser()

    filters_json = '{"chapter": {"<=": 5}, "genre": {"==": "fiction"}}'
    args = parser.parse_args(
        ["ask", "my-docs", "Summarize early chapters", "--metadata-filters", filters_json]
    )

    assert args.command == "ask"
    assert args.metadata_filters == filters_json
    # The raw string parses to the expected dict so downstream consumers can rely on it.
    assert json.loads(args.metadata_filters) == {
        "chapter": {"<=": 5},
        "genre": {"==": "fiction"},
    }


def test_cli_ask_metadata_filters_default_is_none():
    cli = LeannCLI()
    parser = cli.create_parser()

    args = parser.parse_args(["ask", "my-docs", "any query"])

    assert args.metadata_filters is None


def test_cli_ask_rejects_invalid_metadata_filters_json(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    cli = LeannCLI()
    parser = cli.create_parser()
    # Set up an empty index dir so the existence check passes and we reach the JSON parser.
    index_dir = tmp_path / ".leann" / "indexes" / "my-docs"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text("{}")

    args = parser.parse_args(["ask", "my-docs", "any query", "--metadata-filters", "not-json"])

    asyncio.run(cli.ask_questions(args))

    captured = capsys.readouterr()
    assert "--metadata-filters is not valid JSON" in captured.out


def test_cli_ask_rejects_non_object_metadata_filters(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)

    cli = LeannCLI()
    parser = cli.create_parser()
    index_dir = tmp_path / ".leann" / "indexes" / "my-docs"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text("{}")

    # A valid JSON value that is not an object (dict) — must be rejected.
    args = parser.parse_args(["ask", "my-docs", "any query", "--metadata-filters", "[1, 2, 3]"])

    asyncio.run(cli.ask_questions(args))

    captured = capsys.readouterr()
    assert "--metadata-filters must be a JSON object" in captured.out


def _make_fake_chat(recorded: list[dict]):
    class FakeChat:
        def __init__(self, index_path, llm_config, recompute_embeddings=True):
            recorded.append(
                {
                    "index_path": index_path,
                    "llm_config": llm_config,
                    "recompute_embeddings": recompute_embeddings,
                }
            )

        def ask(self, prompt, **_kwargs):
            recorded[-1]["prompt"] = prompt
            return "stubbed answer"

    return FakeChat


def _register_projects(home: Path, projects: list[Path]) -> None:
    reg = home / ".leann" / "projects.json"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text(json.dumps([str(p) for p in projects]), encoding="utf-8")


def test_cli_ask_resolves_registered_project_index(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    other_project = tmp_path / "project-a"
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()

    index_dir = other_project / ".leann" / "indexes" / "shared-docs"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text("{}", encoding="utf-8")
    _register_projects(home, [other_project])

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(caller_dir)

    recorded: list[dict] = []
    monkeypatch.setattr(cli_module, "LeannChat", _make_fake_chat(recorded))

    cli = LeannCLI()
    args = cli.create_parser().parse_args(["ask", "shared-docs", "What is inside?"])
    asyncio.run(cli.ask_questions(args))

    captured = capsys.readouterr()
    assert "not found" not in captured.out
    assert len(recorded) == 1
    assert recorded[0]["index_path"] == str(index_dir / "documents.leann")
    assert recorded[0]["prompt"] == "What is inside?"


def test_cli_ask_resolves_app_index_in_current_project(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    app_dir = tmp_path / "app-data"
    app_dir.mkdir()
    (app_dir / "email_index.leann.meta.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)

    recorded: list[dict] = []
    monkeypatch.setattr(cli_module, "LeannChat", _make_fake_chat(recorded))

    cli = LeannCLI()
    args = cli.create_parser().parse_args(["ask", "email_index", "Any updates?"])
    asyncio.run(cli.ask_questions(args))

    captured = capsys.readouterr()
    assert "not found" not in captured.out
    assert len(recorded) == 1
    assert recorded[0]["index_path"] == str(app_dir / "email_index.leann")


def test_cli_ask_multiple_matches_skips_prompt_when_non_interactive_or_non_tty(
    tmp_path, monkeypatch, capsys
):
    home = tmp_path / "home"
    proj_a = tmp_path / "alpha"
    proj_b = tmp_path / "beta"
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    for proj in (proj_a, proj_b):
        d = proj / ".leann" / "indexes" / "dup-docs"
        d.mkdir(parents=True)
        (d / "documents.leann.meta.json").write_text("{}", encoding="utf-8")
    _register_projects(home, [proj_a, proj_b])

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(caller_dir)

    def forbid_input(_prompt=""):
        raise AssertionError("input() must not be called when stdin is not an interactive tty")

    monkeypatch.setattr(builtins, "input", forbid_input)

    class NonTtyStdin(io.StringIO):
        def isatty(self) -> bool:
            return False

    class TtyStdin(io.StringIO):
        def isatty(self) -> bool:
            return True

    class DummySession:
        def run_interactive_loop(self, _callback):
            pass

    monkeypatch.setattr(cli_module, "create_cli_session", lambda _name: DummySession())

    for stdin_obj, extra_args in (
        (NonTtyStdin(""), []),
        (TtyStdin(""), []),
        (NonTtyStdin(""), ["--interactive"]),
    ):
        monkeypatch.setattr(cli_module.sys, "stdin", stdin_obj)
        recorded: list[dict] = []
        monkeypatch.setattr(cli_module, "LeannChat", _make_fake_chat(recorded))
        cli = LeannCLI()
        args = cli.create_parser().parse_args(["ask", "dup-docs", "Hello?", *extra_args])
        asyncio.run(cli.ask_questions(args))

        captured = capsys.readouterr()
        assert "not found" not in captured.out
        assert len(recorded) == 1
        assert recorded[0]["index_path"] == str(
            proj_a / ".leann" / "indexes" / "dup-docs" / "documents.leann"
        )


def test_cli_ask_multiple_matches_prompts_when_interactive_tty(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    proj_a = tmp_path / "alpha"
    proj_b = tmp_path / "beta"
    caller_dir = tmp_path / "caller"
    caller_dir.mkdir()
    for proj in (proj_a, proj_b):
        d = proj / ".leann" / "indexes" / "dup-docs"
        d.mkdir(parents=True)
        (d / "documents.leann.meta.json").write_text("{}", encoding="utf-8")
    _register_projects(home, [proj_a, proj_b])

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(caller_dir)

    class TtyStdin(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setattr(cli_module.sys, "stdin", TtyStdin(""))
    prompts: list[str] = []

    def choose_second(prompt=""):
        prompts.append(prompt)
        return "2"

    monkeypatch.setattr(builtins, "input", choose_second)

    class DummySession:
        def run_interactive_loop(self, _callback):
            pass

    monkeypatch.setattr(cli_module, "create_cli_session", lambda _name: DummySession())

    recorded: list[dict] = []
    monkeypatch.setattr(cli_module, "LeannChat", _make_fake_chat(recorded))

    cli = LeannCLI()
    args = cli.create_parser().parse_args(["ask", "dup-docs", "Hello?", "--interactive"])
    asyncio.run(cli.ask_questions(args))

    captured = capsys.readouterr()
    assert "not found" not in captured.out
    assert prompts == ["Which index to ask? (1-2): "]
    assert len(recorded) == 1
    assert recorded[0]["index_path"] == str(
        proj_b / ".leann" / "indexes" / "dup-docs" / "documents.leann"
    )


def test_cli_ask_missing_index_prints_not_found(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)

    recorded: list[dict] = []
    monkeypatch.setattr(cli_module, "LeannChat", _make_fake_chat(recorded))

    cli = LeannCLI()
    args = cli.create_parser().parse_args(["ask", "no-such-index", "Hello?"])
    asyncio.run(cli.ask_questions(args))

    captured = capsys.readouterr()
    assert "Index 'no-such-index' not found." in captured.out
    assert recorded == []


def _make_fake_searcher(recorded: list[dict]):
    class FakeSearcher:
        def __init__(self, index_path, **_kwargs):
            recorded.append({"index_path": index_path})

        def search(self, query, **_kwargs):
            recorded[-1]["query"] = query
            return []

    return FakeSearcher


def test_cli_ask_ignores_leftover_index_folder_without_metadata(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    (tmp_path / ".leann" / "indexes" / "stale").mkdir(parents=True)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)

    recorded: list[dict] = []
    monkeypatch.setattr(cli_module, "LeannChat", _make_fake_chat(recorded))

    cli = LeannCLI()
    args = cli.create_parser().parse_args(["ask", "stale", "Hello?"])
    asyncio.run(cli.ask_questions(args))

    captured = capsys.readouterr()
    assert "Index 'stale' not found." in captured.out
    assert recorded == []


def test_cli_search_ignores_leftover_index_folder_without_metadata(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    (tmp_path / ".leann" / "indexes" / "stale").mkdir(parents=True)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)

    recorded: list[dict] = []
    monkeypatch.setattr(cli_module, "LeannSearcher", _make_fake_searcher(recorded))

    cli = LeannCLI()
    args = cli.create_parser().parse_args(["search", "stale", "Hello?"])
    asyncio.run(cli.search_documents(args))

    captured = capsys.readouterr()
    assert "Index 'stale' not found." in captured.out
    assert recorded == []


def test_cli_ask_prefers_registered_usable_index_over_current_leftover_folder(
    tmp_path, monkeypatch, capsys
):
    home = tmp_path / "home"
    other_project = tmp_path / "other-project"
    current_project = tmp_path / "current-project"

    (current_project / ".leann" / "indexes" / "shared-docs").mkdir(parents=True)
    good_dir = other_project / ".leann" / "indexes" / "shared-docs"
    good_dir.mkdir(parents=True)
    (good_dir / "documents.leann.meta.json").write_text("{}", encoding="utf-8")
    _register_projects(home, [other_project])

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(current_project)

    recorded: list[dict] = []
    monkeypatch.setattr(cli_module, "LeannChat", _make_fake_chat(recorded))

    cli = LeannCLI()
    args = cli.create_parser().parse_args(["ask", "shared-docs", "What is inside?"])
    asyncio.run(cli.ask_questions(args))

    captured = capsys.readouterr()
    assert "not found" not in captured.out
    assert len(recorded) == 1
    assert recorded[0]["index_path"] == str(good_dir / "documents.leann")


def test_cli_ask_and_search_handle_missing_absolute_path(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)

    missing_abs = str(tmp_path / "nothing.leann")
    chat_recorded: list[dict] = []
    search_recorded: list[dict] = []
    monkeypatch.setattr(cli_module, "LeannChat", _make_fake_chat(chat_recorded))
    monkeypatch.setattr(cli_module, "LeannSearcher", _make_fake_searcher(search_recorded))

    cli = LeannCLI()
    ask_args = cli.create_parser().parse_args(["ask", missing_abs, "Hello?"])
    asyncio.run(cli.ask_questions(ask_args))
    ask_out = capsys.readouterr().out
    assert f"Index '{missing_abs}' not found." in ask_out
    assert chat_recorded == []

    search_args = cli.create_parser().parse_args(["search", missing_abs, "Hello?"])
    asyncio.run(cli.search_documents(search_args))
    search_out = capsys.readouterr().out
    assert f"Index '{missing_abs}' not found." in search_out
    assert search_recorded == []


def test_cli_remove_still_finds_and_deletes_leftover_index_folder(tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    leftover_dir = tmp_path / ".leann" / "indexes" / "stale"
    leftover_dir.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)

    cli = LeannCLI()
    removed = cli.remove_index("stale", force=True)

    captured = capsys.readouterr()
    assert removed is True
    assert not leftover_dir.exists()
    assert "not found" not in captured.out


def test_cli_watch_resolver_still_finds_leftover_index_folder(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    leftover_dir = tmp_path / ".leann" / "indexes" / "stale"
    leftover_dir.mkdir(parents=True)

    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    monkeypatch.chdir(tmp_path)

    resolved = LeannCLI()._resolve_index_for_watch("stale")

    assert resolved is not None
    assert resolved["index_dir"] == leftover_dir
