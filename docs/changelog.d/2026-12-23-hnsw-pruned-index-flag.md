## 2026-12-23: Open HNSW indexes of 255, 511, 767, ... passages again

- `leann build` reported success for an index with 255, 511, 767, ... passages (one less than a
  multiple of 256), but `leann search` stopped with `RuntimeError: Error in ... faiss::read_vector`,
  and so did the next `leann build` that had a new file to add.
- Dropping the embeddings after a build left out the byte that tells FAISS how the graph is stored.
  It is written now.
- An index that already fails to open needs one rebuild with `leann build --force`.
