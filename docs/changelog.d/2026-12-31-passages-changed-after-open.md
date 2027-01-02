## 2026-12-31: Report an index that was updated while a searcher had it open

- A `LeannSearcher` reads the passage offsets once but opens the passage file for every lookup. When another process updated the index in between, for example with `leann build`, searches failed with a bare `JSONDecodeError` or `UnicodeDecodeError`, or returned the text of a different passage when the lines had the same length.
- A lookup now checks that it read the passage it asked for. If not, it raises a `RuntimeError` that says the index was probably updated and to create a new `LeannSearcher`. Passages that did not move are still returned.
