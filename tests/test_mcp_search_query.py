"""leann_search must pass any query on as text.

An agent that looks for a flag searches for exactly that, e.g. "--no-recompute". The MCP tool
put the query where the CLI also accepts options, so argparse rejected the whole call.
"""

from types import SimpleNamespace

import pytest
from leann import mcp
from leann.cli import LeannCLI, parse_metadata_filters


@pytest.mark.parametrize(
    "query", ["authentication middleware", "--no-recompute", "--top-k", "-O2", "-1", "a -- b"]
)
def test_the_cli_reads_the_query_as_text(monkeypatch, query):
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="[]", stderr="")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)
    mcp.handle_search(1, {"index_name": "my-project", "query": query, "top_k": 7})

    (command,) = commands
    args = LeannCLI().create_parser().parse_args(command[command.index("search") :])
    assert args.index_name == "my-project"
    assert args.query == query
    assert args.top_k == 7
    assert args.json is True
    assert args.non_interactive is True
    assert args.metadata_filters is None


def test_mcp_search_passes_structured_filters_to_the_cli(monkeypatch):
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return SimpleNamespace(returncode=0, stdout="[]", stderr="")

    monkeypatch.setattr(mcp.subprocess, "run", fake_run)
    filters = {"chapter": {"<=": 5}, "section": {"in": ["Part A", "Part B"]}}
    mcp.handle_search(1, {"index_name": "docs", "query": "--help", "metadata_filters": filters})
    (command,) = commands
    args = LeannCLI().create_parser().parse_args(command[command.index("search") :])
    assert args.query == "--help"
    assert parse_metadata_filters(args.metadata_filters) == filters


def test_mcp_search_advertises_optional_filters():
    tool = next(tool for tool in mcp.TOOLS if tool["name"] == "leann_search")
    schema = tool["inputSchema"]
    assert "metadata_filters" not in schema["required"]
    filters = schema["properties"]["metadata_filters"]
    assert filters["type"] == "object"
    assert filters["additionalProperties"]["type"] == "object"


@pytest.mark.parametrize("invalid", [{"chapter": 5}, "{}", [], None])
def test_invalid_metadata_filters_do_not_run_an_unfiltered_search(monkeypatch, invalid):
    monkeypatch.setattr(mcp, "_run_leann", lambda *_: pytest.fail("unexpected search"))
    response = mcp.handle_search(
        1, {"index_name": "docs", "query": "example", "metadata_filters": invalid}
    )
    assert response["result"]["isError"]
    assert "metadata_filters" in response["result"]["content"][0]["text"]
