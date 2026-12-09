## 2026-12-04: Two-level search on the HNSW backend (breaking)

- **A non-zero `prune_ratio` now needs an HNSW index built with `--pq-bytes N`.** Until now
  `prune_ratio` and `pruning_strategy` had no effect on HNSW indexes: no code path wrote the PQ
  codes they use, so a search with `prune_ratio > 0` recomputed exactly what a search without it
  did, and a benchmark that set it measured the default search. Such a search is now a
  `ValueError` that names the remedy: rebuild the index with `--pq-bytes N` (`leann build
  <name> --docs <folders> --pq-bytes N --force`, or `pq_bytes=N` in `LeannBuilder`), or set
  `prune_ratio=0`.
- `leann build --pq-bytes N` stores an N-byte PQ code per passage next to an HNSW recompute
  index, and the searcher loads it, so `prune_ratio` and `pruning_strategy` now skip recomputing
  the least promising neighbors (paper section 4.1).
- The metadata records the codes' format, size, count and codebook hash, and the searcher uses
  the codes only while they match the graph. LEANN 0.3.9 searches such an index without them
  and adds passages without codes; after that, search works as before and a non-zero
  `prune_ratio` is refused with the same remedy. `update_index` encodes added passages with the
  codebook of the build and refuses another `pq_bytes`.
- The last byte of each code completes the norm of the passage's PQ reconstruction, so the codes
  rank by inner product for unnormalized embeddings such as contriever's.
- On LEANN's DPR evaluation data (2,101,532 passages, `facebook/contriever-msmarco`, 1,000 NQ
  queries, default HNSW graph), `--pq-bytes 32 --pruning-strategy local --prune-ratio 0.8
  --complexity 128` recomputed 998 passages per query for recall@10 0.963 against exact search,
  where `--complexity 64` alone recomputed 2,282 for 0.953.
