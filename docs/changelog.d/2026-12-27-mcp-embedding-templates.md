## 2026-12-27: Keep embedding templates when updating an index with leann_build

- The Model Context Protocol tool `leann_build` used to embed new passages without the
  index's document prefix, which could put the wrong passage first in search results.
  A forced rebuild also lost the query prefix.
- Updates and rebuilds now keep the saved templates. An explicitly empty
  `--query-prompt-template` keeps a document prefix off queries.
