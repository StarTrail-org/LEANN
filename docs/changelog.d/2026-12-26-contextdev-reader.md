## 2026-12-26: Filter web documents before importing them from Context.dev

- `python -m apps.contextdev_data` exports source-attributed search summaries
  for `leann build`. Filter by domain, language and publication date.
  This optional reader requires `CONTEXT_DEV_API_KEY`; see `docs/contextdev.md`.
