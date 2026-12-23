## 2026-12-23: Normalize CJK passages before building BM25 n-grams

- BM25 could miss Korean syllables or voiced Japanese kana stored as separate Unicode components, even when the query and passage looked identical.
- Apply the same NFC normalization to new and updated passages as to queries. Reindex affected passages to refresh their existing postings.
