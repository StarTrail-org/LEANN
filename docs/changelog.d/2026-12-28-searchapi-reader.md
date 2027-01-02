## 2026-12-28: Opt-in SearchApi web document reader

- `python -m apps.searchapi_data` searches Google through SearchApi and exports
  one source-attributed Markdown document per result (title, snippet, date and
  publisher) for `leann build`; Google's `google.com/goto` redirect links are
  resolved to the publisher URL, and `--time-period` narrows results by date.
- `python -m apps.searchapi_rag` searches, indexes and answers in one command.
  Both need `SEARCHAPI_API_KEY`; see `docs/searchapi.md`.
