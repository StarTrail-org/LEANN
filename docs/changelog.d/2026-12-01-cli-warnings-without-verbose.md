## 2026-12-01: CLI commands show library warnings without `-v`

- Without `-v`, the CLI runs build, search, ask and the other heavy commands with fd 2
  pointed at devnull, to hide FAISS and HNSW output. Logging handlers keep the stream they
  were created with, and the old `sys.stderr` writes to fd 2, so every warning and error
  logged during those commands was dropped: the IVF warning about a capped list count, or
  why `leann ask` could not reach Ollama.
- Those handlers now write to the real stderr while native output stays hidden.
- `leann search`, `leann ask` and `LeannChat.ask()` passed `recompute_embeddings` to
  `LeannSearcher.search()`, which is deprecated and logs a warning, so each search would
  have printed it. They now set it on the searcher instead. `LeannChat.ask()` defaults to
  `None`, so it uses the searcher's setting rather than forcing `True`.
