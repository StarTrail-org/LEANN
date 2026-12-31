## 2026-12-22: Claude exports load in `leann index-claude` and `apps.claude_rag`

- The conversations in a claude.ai export keep their messages under `chat_messages`, a key the
  reader did not look for, so every export ended with "No conversations found in JSON content".
- Message content stored as a list of blocks is now indexed as its text. Before, the Python
  representation of the list was indexed. Thinking and tool blocks are left out.
