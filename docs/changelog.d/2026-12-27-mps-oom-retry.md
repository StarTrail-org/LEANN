## 2026-12-27: Retry with smaller embedding batches when a Mac runs out of memory

- Embedding long texts with sentence-transformers on Apple Silicon could stop with
  `Insufficient Memory` or `Invalid buffer size`. LEANN already halves the batch and tries again
  when memory runs out, but it did not recognize these two errors. It now does, and it releases
  cached MPS memory before each retry.
