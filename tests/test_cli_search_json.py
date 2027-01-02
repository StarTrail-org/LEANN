import asyncio
import json
import os
from types import SimpleNamespace

import pytest
from leann.cli import LeannCLI


@pytest.mark.parametrize(
    "filters",
    ["not-json", "[1, 2, 3]"],
)
def test_json_search_invalid_metadata_filters(tmp_path, monkeypatch, capsys, filters):
    monkeypatch.chdir(tmp_path)

    cli = LeannCLI()
    parser = cli.create_parser()

    # Mock index resolution to avoid loading a real index.
    monkeypatch.setattr(
        cli,
        "_resolve_index_path",
        lambda *args, **kwargs: "mock.leann",
    )

    # Simulate a search with invalid metadata filters.
    args = parser.parse_args(
        [
            "search",
            "my-docs",
            "test query",
            "--json",
            "--metadata-filters",
            filters,
        ]
    )

    # Verify that invalid input returns exit code 2.
    with pytest.raises(SystemExit) as exc:
        asyncio.run(cli.search_documents(args))

    assert exc.value.code == 2

    # Verify that errors do not contaminate stdout.
    captured = capsys.readouterr()

    assert captured.out == ""
    assert "Error:" in captured.err
    assert "--metadata-filters" in captured.err


@pytest.mark.parametrize("verbose", [False, True])
def test_json_search_routes_backend_messages_to_stderr(tmp_path, monkeypatch, capfd, verbose):
    monkeypatch.chdir(tmp_path)
    cli = LeannCLI()
    monkeypatch.setattr(cli, "_resolve_index_path", lambda *a, **kw: "mock.leann")

    class Searcher:
        def __init__(self, **kwargs):
            print("Starting backend")

        def search(self, *args, **kwargs):
            print("Falling back to direct model loading...")
            os.write(1, b"Native progress")
            return [SimpleNamespace(id="1", score=0.5, text="result", metadata={})]

    monkeypatch.setattr("leann.cli.LeannSearcher", Searcher)
    args = cli.create_parser().parse_args(["search", "docs", "query", "--json"])
    args.verbose = verbose
    asyncio.run(cli.run(args))

    captured = capfd.readouterr()
    assert json.loads(captured.out) == [{"id": "1", "score": 0.5, "text": "result", "metadata": {}}]
    assert "Starting backend" in captured.err
    assert "Falling back to direct model loading..." in captured.err
