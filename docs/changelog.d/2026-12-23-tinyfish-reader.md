## 2026-12-23: Opt-in TinyFish web document reader

- `python -m apps.tinyfish_data` searches the web with TinySearch and exports
  source-attributed Markdown for `leann build`; `--fetch` reads the result
  pages with TinyFetch and keeps the snippet for any page that fails.
- `python -m apps.tinyfish_rag` searches, indexes and answers in one command.
  Both need `TINYFISH_API_KEY`; see `docs/tinyfish.md`.
