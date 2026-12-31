## 2026-12-23: Keep every line of multi-line Slack messages

- `python -m apps.slack_rag` indexed only the first line of a Slack message that has line breaks. The Slack MCP server returns messages as CSV, where such a message is one quoted field that spans several lines, but the reader parsed each line as a row of its own and dropped the rest.
- The reader now parses the CSV as a whole, so the full text of the message is indexed, and a pasted line with commas is no longer taken for a separate message.
