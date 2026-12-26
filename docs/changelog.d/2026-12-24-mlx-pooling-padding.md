## 2026-12-24: Leave padding out of MLX embeddings

- `compute_embeddings_mlx` right-pads each batch with token 0 and then averaged over every position,
  padding included. A chunk's vector therefore depended on the longest chunk in its batch, and
  differed from the vector of the same text embedded alone, as a query is. Search ranking was
  affected for indexes built with `--embedding-mode mlx`.
- The mean is now taken over each text's own tokens.
- Rebuild indexes made in MLX mode (`leann build <name> --force ...`): their search graphs, and any
  stored vectors, were computed with the old pooling.
