## 2027-01-01: Build and search indexes in a Windows folder with a non-ASCII name

- On Windows, `leann build` stopped after computing the embeddings with "could not open ... for
  writing: No such file or directory" when the path of the index had a letter outside ASCII, for
  example a project under `C:\Users\José`. FAISS, the library that stores the vectors, opens files
  with the C `fopen()`, which does not read such a path as UTF-8 there.
- For such a path on Windows, the HNSW (the default graph index) and IVF (the clustered index that
  supports removals) backends now open the index file in Python and pass its contents to FAISS.
  Every other path is still opened by FAISS itself. The file format is the same.
