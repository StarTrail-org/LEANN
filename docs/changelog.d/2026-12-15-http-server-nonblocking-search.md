## 2026-12-15: Keep the HTTP server responsive while a search runs

- `leann serve` ran the whole search (index load, embedding, lookup) inside an `async def`
  handler, so the event loop was blocked until it finished and every other request, including
  `GET /health`, waited behind it.
- The search handler now runs in FastAPI's thread pool. Searches still run one at a time, as
  before, because each may start or attach to the embedding server on the same port.
