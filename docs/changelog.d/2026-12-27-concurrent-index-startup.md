## 2026-12-27: Keep concurrent index searches on separate embedding servers

- Starting searches on different indexes at the same time could send both
  requests to the first server to start. With recomputed embeddings, one
  search could then rank its passages using the other index's vectors.
  Independent launches now reserve distinct ports until the servers are ready.
  Searches on the same index can still share a daemon.
