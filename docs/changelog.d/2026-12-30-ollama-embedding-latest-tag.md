## 2026-12-30: Use the `:latest` Ollama embedding model when the name has no tag

- With `--embedding-mode ollama`, a model name without a tag (such as `qwen3-embedding`) used the first installed tag that Ollama listed. Ollama lists the most recently changed model first, so pulling `qwen3-embedding:0.6b` after building an index with `qwen3-embedding:latest` made searches embed the query with the 0.6b model, which could return wrong results without an error.
- A name without a tag now uses `:latest` when it is installed, as Ollama does. If it is not installed, another installed tag is still used.
- Names with a registry port and no tag, such as `localhost:5000/team/bge`, are now found.
- **Existing indexes:** if an index was built from a name without a tag while another tag was listed before `:latest`, it holds that other tag's vectors. Searching it now uses `:latest` and can return wrong results without an error. Rebuild it with `leann build <name> --force`.
