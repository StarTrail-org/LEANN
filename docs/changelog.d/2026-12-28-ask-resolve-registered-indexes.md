## 2026-12-28: `leann ask` finds indexes in other projects and app folders

- `leann ask <name>` only checked `.leann/indexes/<name>` in the current directory and reported
  the index as missing even when `leann search <name>` found it in another registered project or
  as an app-format index.
- `leann ask` now uses the same cross-project and app-index lookup as `leann search`, prompting
  for a choice on duplicate names only when `--interactive` is set on a terminal.
- Leftover index folders without `documents.leann.meta.json` and missing absolute paths now print
  the normal not-found message in `leann search` (and `leann ask` keeps printing it too) instead
  of failing or shadowing a usable index in another project, while `leann remove` still finds and
  deletes leftover folders.
