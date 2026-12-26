## 2026-12-27: Find the sessions of Gemini CLI

- `python -m apps.gemini_rag` found no sessions. It looked for `session-*` files directly in
  `~/.gemini`, while Gemini CLI writes them to `~/.gemini/tmp/<project>/chats`.
- The messages in those files have a `type` instead of a `role`, so the reader would have skipped
  them. It now reads both, and takes only the text of messages that are lists of parts.
