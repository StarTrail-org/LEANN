"""Regression tests for the CSV that Slack MCP servers return, as `apps.slack_rag` reads it."""

import csv
import io
import sys
from pathlib import Path

# Add the parent directory to the path so we can import from apps
sys.path.append(str(Path(__file__).parent.parent))

from apps.slack_data.slack_mcp_reader import SlackMCPReader

HEADER = ["MsgID", "UserID", "UserName", "RealName", "Channel", "ThreadTs", "Text", "Time"]


def _row(ts, text):
    return [ts, "U1", "ada", "Ada", "#general", "", text, "2026-12-01T10:00:00Z"]


def _csv(*rows):
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def _parse(csv_text):
    return SlackMCPReader("slack-mcp-server")._parse_csv_messages(csv_text, "general")


def test_message_with_line_breaks_keeps_all_its_text():
    text = 'Release steps:\n1. tag, then push\n\n2. run "make publish"'

    messages = _parse(_csv(HEADER, _row("1.0", text), _row("2.0", "Done")))

    assert [message["text"] for message in messages] == [text, "Done"]
    assert messages[0]["time"] == "2026-12-01T10:00:00Z"


def test_quoted_line_that_looks_like_a_row_is_not_a_message():
    text = "Pasted from the log:\na,b,c,d,e,f,g,h"

    messages = _parse(_csv(HEADER, _row("1.0", text)))

    assert [message["text"] for message in messages] == [text]


def test_csv_without_header_and_with_short_rows():
    messages = _parse(_csv(_row("1.0", "Hello"), ["too", "short"]))

    assert [(message["ts"], message["text"]) for message in messages] == [("1.0", "Hello")]
