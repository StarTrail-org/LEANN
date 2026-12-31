## 2026-12-22: HTTP calls for web search and Ollama startup time out instead of hanging

- `WebSearcher.search()` (Serper) and `WebSearcher.get_page_content()` (Jina Reader)
  called `requests` with no timeout, so a stalled search or page fetch blocked the
  calling process forever. `search()` now passes an 8-second timeout, matching the
  remote HTTP calls in `chat.py`; `get_page_content()` passes `(5, 30)` — 5 seconds
  to connect and 30 seconds between bytes — so slow-loading pages still finish. Both
  report timeouts through their existing error results.
- `OllamaChat.__init__()` checked the Ollama server with `requests.get(self.host)` and
  no timeout, so starting a chat against an unresponsive host hung forever. The check
  now passes a 5-second timeout, matching `check_ollama_models()`, and a timeout raises
  `ConnectionError("Timed out connecting to Ollama at ...")` instead of going uncaught.
