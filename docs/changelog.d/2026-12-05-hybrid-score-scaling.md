## 2026-12-05: Hybrid search scales both scores to [0, 1] before weighting them

- `LeannSearcher.search()` with `0 < vector_weight < 1` added `vector_weight` times the vector
  backend's score to `1 - vector_weight` times the BM25 score of the FTS5 index. The two are on
  unrelated scales: a BM25 score is unbounded and grows with the number of matched query terms
  (median top score 28.8 on BEIR SciFact, 481 on ArguAna), while an inner product of
  `all-MiniLM-L6-v2` embeddings stays below 1 (median top 0.62 and 0.94). So the weight had no
  say: for every weight from 0.1 to 0.9, the hybrid top 10 was the BM25 top 10, only
  re-ordered, for all 300 SciFact queries and all 1,000 SciDocs queries.
- The weighted sum stays, with each search's scores scaled to [0, 1] first: vector scores,
  once #538 has negated L2 distances so that higher is better, from 0 for the worst passage
  the search returned to 1 for the best, and BM25 scores divided by the best one (FTS5 scores
  every match above 0). A passage that one search did not return gets 0 from it. The entries
  FAISS pads a short list with (label `-1`; IVF returns them once removals have emptied the
  lists it probes) are skipped, so the worst real passage is the 0.
- The negation now also covers two set-ups whose scores are L2 distances but which
  `_vector_scores_are_distances()` read as similarities, so that their vector ranking entered
  reversed: an IVF index that records no `distance_metric` (IVF then uses `l2`, and
  `leann build --backend-name ivf` passes no metric), and a DiskANN `cosine` index (DiskANN
  searches it as L2 over the normalized vectors and returns that distance).
- Both searches now return `max(top_k, min(50, complexity))` passages instead of `top_k`,
  because a list's worst passage scores 0, like a passage the list does not hold. For the
  vector search this is the traversal it did before (HNSW already searches
  `max(complexity, k)` candidates; IVF probes `min(complexity, nlist)` lists either way): on
  the default recompute path, each of 20 SciFact queries recomputed the same number of
  passages before and after (1,058 on average). 50 fits under the default `complexity` of
  64; with exact vector lists, lists of 20, 50 and 100 passages gave a mean nDCG@10 of 0.506,
  0.510 and 0.512 over the weights 0.3, 0.5 and 0.7 (the first six sets below, in 11
  combinations of set, model and index).
- nDCG@10 at `vector_weight=0.5`, before -> after, with vector search alone in brackets
  (`all-MiniLM-L6-v2`, HNSW index with the default graph and search parameters, `top_k=10`):
  SciFact (5,183 passages, 300 queries) 0.675 -> 0.707 (0.645); NFCorpus (3,633; 323)
  0.320 -> 0.342 (0.314); ArguAna (8,674; a fixed sample of 400 queries) 0.517 -> 0.559
  (0.522); SciDocs (25,657; 1,000) 0.154 -> 0.206 (0.216); FiQA-2018 (57,638; 648)
  0.242 -> 0.369 (0.366); CoIR's StackOverflow QA (19,931; a fixed sample of 400)
  0.695 -> 0.860 (0.850); CQADupStack unix (47,382; 1,072) 0.288 -> 0.385 (0.413), wordpress
  (48,605; 541) 0.284 -> 0.343 (0.331) and mathematica (16,705; 804) 0.214 -> 0.291 (0.293).
  With 500 function and class names of LEANN's own sources (8,899 passages) and of networkx
  3.7 (30,230) asked as "how does <name> work": 0.036 -> 0.817 (0.695) and 0.116 -> 0.785
  (0.585).
- Lower than before, in three cases. The same names asked bare, at `0.5` and above (0.968 ->
  0.958 and 0.967 -> 0.929 at `0.5`; 0.970 -> 0.856 and 0.968 -> 0.790 at `0.7`): keyword
  search alone is the stronger search for a bare name (0.966 and 0.964), and the raw BM25
  scores used to decide the order at every weight. At `0.3` the result is now 0.973 and
  0.972, above keyword search alone. SciFact and NFCorpus at `0.9` (0.695 -> 0.664 and
  0.330 -> 0.320), where a weight near 1 now returns mostly the vector search's passages.
  And SciFact with `facebook/contriever` on an IVF (L2) index, where vector search alone
  scores 0.293 against 0.668 for keyword search, at `0.3` to `0.9` (0.667 -> 0.565 at `0.5`).
- Unchanged: the default `vector_weight=1.0` (vector search only), the results at `1.0` and
  `0.0`, the deprecated `gemma=` alias, and metadata filters. `SearchResult.score` of a hybrid
  result is now between 0 and 1. `docs/configuration-guide.md`, "Hybrid Search Weight", has
  the usage and the full table.
