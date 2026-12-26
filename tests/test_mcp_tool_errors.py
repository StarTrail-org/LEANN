"""A failed tool call must carry ``isError``; without it the client takes the message for output."""

import subprocess

import pytest
from leann import mcp


def _call(name, **arguments):
    response = mcp.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": name, "arguments": arguments},
        }
    )
    assert response["id"] == 7
    return response["result"]


def _cli_returns(monkeypatch, returncode, stdout="", stderr=""):
    monkeypatch.setattr(mcp, "_run_leann", lambda *args, **kwargs: (returncode, stdout, stderr))


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("leann_search", {"index_name": "docs", "query": "q"}),
        ("leann_list", {}),
        ("leann_build", {"docs": ["src"]}),
    ],
)
def test_cli_failure_is_an_error(monkeypatch, name, arguments):
    _cli_returns(monkeypatch, 1, stderr="boom")

    result = _call(name, **arguments)

    assert result["isError"] is True
    assert "boom" in result["content"][0]["text"]


@pytest.mark.parametrize("name", ["leann_search", "leann_build", "leann_status"])
def test_missing_arguments_are_an_error(name):
    assert _call(name)["isError"] is True


def test_missing_index_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setattr(mcp, "_base_dir", str(tmp_path))
    assert _call("leann_status", index_name="nope")["isError"] is True

    # `leann search` reports this on stdout with exit code 0.
    _cli_returns(monkeypatch, 0, stdout="Index 'nope' not found")
    result = _call("leann_search", index_name="nope", query="q")
    assert result["isError"] is True
    assert "not found" in result["content"][0]["text"]


def test_timeout_is_an_error(monkeypatch):
    def time_out(*args, **kwargs):
        raise subprocess.TimeoutExpired("leann", 120)

    monkeypatch.setattr(mcp, "_run_leann", time_out)
    assert _call("leann_list")["isError"] is True


def test_success_is_not_an_error(monkeypatch):
    _cli_returns(monkeypatch, 0, stdout="[]")

    # Finding nothing is a valid answer.
    assert "isError" not in _call("leann_search", index_name="docs", query="q")
    assert "isError" not in _call("leann_list")
