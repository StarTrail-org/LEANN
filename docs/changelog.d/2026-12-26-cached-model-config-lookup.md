## 2026-12-26: Skip the Hugging Face Hub lookup when the embedding model is cached

- `compute_embeddings_sentence_transformers()` read the model's config from the Hugging Face Hub on every call, to refuse models that need `LEANN_TRUST_REMOTE_CODE`, even when the model was already loaded. Each call waited for the network: 187 ms instead of 3 ms for one short text with `all-MiniLM-L6-v2` on an Apple M4. Searches that recompute embeddings go through the same function in the embedding server.
- The config is now read only when the model is loaded. A model that needs `LEANN_TRUST_REMOTE_CODE` is still refused on every call.
