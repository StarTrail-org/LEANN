## 2027-01-01: Opt-in Keenable web search provider for ReAct agent

- `WebSearcher`, `ReActAgent`, and `create_react_agent()` now accept an optional
  `provider` / `web_search_provider` setting (`"serper"` or `"keenable"`), defaulting
  to `"serper"` and also configurable via `LEANN_WEB_SEARCH_PROVIDER`.
- `leann react` adds `--web-search-provider {serper,keenable}` and
  `--keenable-api-key` (or `KEENABLE_API_KEY`). Keenable calls
  `POST https://api.keenable.ai/v1/search` and maps `results[].title/url/snippet`
  onto the `title/link/snippet` format used by `ReActAgent`, leaving Serper and
  `visit_page` (Jina Reader) behavior unchanged.
