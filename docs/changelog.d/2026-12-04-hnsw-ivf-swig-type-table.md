## 2026-12-04: HNSW and IVF indexes work in one process

- The HNSW backend builds its own FAISS Python bindings, and the IVF backend uses faiss-cpu.
  Both are SWIG modules on SWIG's default type table, so in one process the FAISS objects
  either of them returned, such as an index from `read_index()`, were wrapped in the classes
  of the module imported last. Importing `leann.api` loads faiss-cpu and the HNSW bindings
  load on first use, so after any HNSW build or search, IVF search, `add_vectors()` and
  `remove_ids()` raised `TypeError` ("IndexIVF.search() missing 3 required positional
  arguments"). With the HNSW bindings imported first, HNSW search and `update_index()`
  failed instead.
- The HNSW bindings now have a type table of their own (`SWIG_TYPE_TABLE=leann_backend_hnsw`
  in the backend's CMake build), so each module wraps only its own objects. A process that
  uses one of the two backends is unchanged.
