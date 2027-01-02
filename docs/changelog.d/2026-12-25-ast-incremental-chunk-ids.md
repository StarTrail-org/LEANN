## 2026-12-25: Incremental builds with `--use-ast-chunking` work for text files with several chunks

- With `--use-ast-chunking`, all chunks of a text file, or of a code file that fell back to
  traditional chunking, shared one metadata dict. An incremental `leann build` writes each
  chunk's passage ID into that dict, so all of them ended up with the last ID and the build
  stopped with "Passage ID '...' is used by multiple new chunks". This happened when such a file
  was added to a non-compact HNSW or an IVF index, or edited in an IVF index. In the IVF case the
  old passages were already removed, so the edited file was missing from the index.
- `create_traditional_chunks()` now gives each chunk its own copy of the metadata.
- A file that a failed update left out of an IVF index is added by the next `leann build`.
