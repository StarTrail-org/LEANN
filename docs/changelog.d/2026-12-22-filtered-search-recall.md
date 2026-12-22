## 2026-12-22: Filtered searches find every matching passage

- `LeannSearcher.search(metadata_filters=...)` ranks passages first and filters them afterwards.
  When fewer than `top_k` matched it asked the backend for four times as many (#480), but with the
  same `complexity`. HNSW ends its search by `complexity` and not by the number of passages asked
  for, so every round visited the same part of the graph, and matching passages elsewhere were
  never found. In an index of LEANN's own files a filter on one small file returned 0.25 of 5
  results on average. IVF had the same problem with the lists it does not probe.
- The `complexity` now grows together with the number of passages asked for. An index with stored
  embeddings is searched for up to one in 32 of its passages; one that recomputes embeddings is
  searched when a sample of 1,000 passages says that many match. When that finds too few, the
  filter is evaluated on every passage, which needs no model, and only the matching passages are
  ranked. The IDs that match the last filter are kept for the next search.
- HNSW and IVF score a small number of matching passages exactly, through a new optional backend
  method, `search_among()`. A recompute index then embeds only these passages, and nothing when
  there are none. Backends without the method (DiskANN, FlashLib) search for more and more
  passages until enough match.
