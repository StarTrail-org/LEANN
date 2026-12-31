"""leann_search must pass any query on as text.

An agent that looks for a flag searches for exactly that, e.g. "--no-recompute". The MCP tool
put the query where the CLI also accepts options, so argparse rejected the whole call.
"""

from types import SimpleNamespace

import pytest
from leann import mcp
from leann.cli import LeannCLI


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
