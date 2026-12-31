## 2026-12-23: Keep decomposed accents inside FTS5 query terms

- Searching for `caféine` with a separate combining accent could match a document containing only `cafe` and miss the full word.
- Normalize the query to NFC before splitting it into terms in the CJK-aware search path. Existing indexes do not need to be rebuilt.
