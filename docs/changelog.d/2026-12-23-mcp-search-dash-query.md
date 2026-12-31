## 2026-12-23: Let `leann_search` look for text that starts with a dash

- The MCP tool `leann_search` failed with an argparse usage error when the query was a
  single word starting with `-`, such as `--no-recompute` or `-O2`.
- The query is now passed after `--`, so the CLI always reads it as text.
