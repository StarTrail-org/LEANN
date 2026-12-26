"""An MCP search result should contain the whole code snippet in one Markdown block."""

import json

import pytest
from leann import mcp


@pytest.mark.parametrize(
    ("snippet", "block"),
    [
        ("    if ready:\n        run()", "```\n    if ready:\n        run()\n```"),
        ("\tbuild  \n", "```\n\tbuild  \n```"),
        ("```py\nrun()\n```\nAfter", "````\n```py\nrun()\n```\nAfter\n````"),
        ("Before\n````\nAfter", "`````\nBefore\n````\nAfter\n`````"),
    ],
)
def test_search_preserves_snippet_and_next_result(monkeypatch, snippet, block):
    stdout = json.dumps([{"text": snippet}, {"text": "second"}])
    monkeypatch.setattr(mcp, "_run_leann", lambda *args: (0, stdout, ""))

    response = mcp.handle_search(1, {"index_name": "code", "query": "run"})
    text = response["result"]["content"][0]["text"]

    assert f"\n{block}\n\n### Result 2" in text
    assert text.endswith("\n```\nsecond\n```")
