## 2026-12-15: Load the embedding model before `update_index()` adds to a recompute HNSW index

- `update_index()` on a recompute HNSW index starts an embedding server and then calls FAISS
  `index.add()`, which asks that server for neighbour embeddings and distances over ZeroMQ and
  waits 30 s for each reply. The server was started without warm-up, so it loaded its model on the
  first request. When the server stayed silent for two such waits (a model load of 60 s or more,
  or a server that died while loading), the distance fetch failed and FAISS threw inside an OpenMP
  region, which aborts the whole process (exit 134). Measured with the server's first embedding
  slowed to 65-70 s: 4 of 4 runs aborted about 60 s after the first fetch, leaving the new passages
  in the passage files but not in the graph, and the server process still running.
- The server now warms up before it binds its port, as it already does for `LeannSearcher`, so the
  model loads inside `start_server()`'s 120 s readiness wait and the first fetch is answered at
  once. With a 70 s first embedding the append completes; a server that dies while loading, or is
  not ready within 120 s, now gives the existing `RuntimeError("Failed to start HNSW embedding
  server for recompute update.")` with the new passages rolled back, instead of an abort.
