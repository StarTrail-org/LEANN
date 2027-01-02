## 2026-12-27: Record the requested hit count in search logs

- When metadata filters widen the candidate pool, `LEANN_QUERY_LOG` now records
  the requested `top_k` and the hits returned to the caller. Previously the
  log could include candidates that the caller never received.
