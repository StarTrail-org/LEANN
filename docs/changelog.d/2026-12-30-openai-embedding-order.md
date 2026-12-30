## 2026-12-30: Keep OpenAI-compatible embeddings in passage order

- When a full batch of embeddings arrives out of order, LEANN now uses the response
  indices to match the vectors to the input passages. It rejects ambiguous indices
  and keeps the response order for providers that omit indices entirely.
