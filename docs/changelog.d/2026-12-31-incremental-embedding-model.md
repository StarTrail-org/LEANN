## 2026-12-31: Keep incremental updates in the original embedding space

- When new documents arrived, switching from `team-a/encoder` to `team-b/encoder` could mix same-sized vectors from different models. Searches still used the first model.
- `leann build` now rebuilds the corpus in that case. `LeannBuilder.update_index()` rejects a different model or mode before embedding or removing passages. Removal-only updates and Sentence Transformers short names such as `all-MiniLM-L6-v2` still work.
