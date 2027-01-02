## 2026-12-27: Find the sessions of Qwen Code

- `python -m apps.qwen_rag` found no sessions. It looked for `session-*` files directly in
  `~/.qwen-code`, while Qwen Code writes them to `~/.qwen/projects/<project>/chats`. The default of
  `--qwen-path` is now `~/.qwen`.
- The reader now also understands the records in those files. It loads what the user and the model
  said, and leaves out tool results, telemetry and other system records.
