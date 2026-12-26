"""The MCP server must read its requests as UTF-8, whatever the locale.

MCP clients write UTF-8 to the server's stdin, but before Python 3.15 Windows decodes
piped stdin with the ANSI code page (cp1252 on English systems), so ``crème brûlée``
reached the tools as ``crÃ¨me brÃ»lÃ©e``. A cp1252 stdin reproduces that on any platform.
"""

import io
import json
import os
import subprocess
import sys

from leann import mcp


def _tool_call(name, arguments):
    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments},
    }
    return (json.dumps(request, ensure_ascii=False) + "\n").encode("utf-8")


def test_search_query_reaches_the_cli_unchanged(monkeypatch):
    query = "crème brûlée"
    calls = []

    def fake_run_leann(*args, **kwargs):
        calls.append(args)
        return 0, "[]", ""

    stdin = io.TextIOWrapper(
        io.BytesIO(_tool_call("leann_search", {"index_name": "docs", "query": query})),
        encoding="cp1252",
    )
    monkeypatch.setattr(sys, "argv", ["leann_mcp"])
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(mcp, "_run_leann", fake_run_leann)

    mcp.main()

    # Assert on the positionals after "--" rather than fixed indices: the flags
    # before it are free to change (and did, when the "--" guard was added), but
    # the index name and query must arrive last and byte-for-byte unchanged.
    argv = calls[0]
    assert argv[0] == "search"
    assert argv[argv.index("--") + 1 :] == ("docs", query)


def test_status_finds_a_non_ascii_index_under_a_legacy_code_page(tmp_path):
    index_dir = tmp_path / ".leann" / "indexes" / "café"
    index_dir.mkdir(parents=True)
    (index_dir / "documents.leann.meta.json").write_text(
        json.dumps({"backend_name": "ivf"}), encoding="utf-8"
    )
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    env.pop("PYTHONUTF8", None)

    result = subprocess.run(
        [sys.executable, "-m", "leann.mcp"],
        input=_tool_call("leann_status", {"index_name": "café"}),
        capture_output=True,
        timeout=120,
        cwd=tmp_path,
        env=env,
    )

    assert result.returncode == 0, result.stderr
    text = json.loads(result.stdout)["result"]["content"][0]["text"]
    assert text.startswith("Index: café\n")
    assert "Backend: ivf" in text
