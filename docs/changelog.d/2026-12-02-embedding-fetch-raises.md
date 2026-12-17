## 2026-12-02: A failed embedding-server fetch raises instead of aborting the search

- With recompute, the HNSW search fetches distances from the embedding server inside an
  OpenMP parallel region. A failed fetch threw a C++ exception that could not leave the
  region, so the process aborted ("terminate called after throwing an instance of
  'faiss::FaissException'", exit status 134) and no Python `try` could catch it
  (#208, #432). It happened when the embedding server exited or stopped answering, and
  when a signal (Ctrl-C, a Python signal handler) interrupted the wait.
- The search now raises the failure in Python as a `RuntimeError`, and the next search
  starts a new embedding server if the old one has exited.
- A signal no longer fails the fetch: the wait resumes within the same 30 s timeout, and
  Ctrl-C raises `KeyboardInterrupt`.
- A failed fetch closes its socket, so a long-running process that sees repeated failures
  does not accumulate sockets and file descriptors.
