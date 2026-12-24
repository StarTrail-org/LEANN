## 2026-12-24: Return the right passages from DiskANN searches

- The DiskANN backend used the position of a vector as its passage ID. With explicit IDs, content-hash IDs, or a blank chunk that the build dropped, a search returned a different passage or none. The backend and its embedding server now look up the ID in `<name>.ids.txt`, which the builder already writes.
- Asking for more results than `complexity` (the size of DiskANN's candidate list, 64 by default) returned made-up labels for the rest. The candidate list now has at least `top_k` entries.
- Indexes built with 0.3.5 or later do not need to be rebuilt. Older ones have no `<name>.ids.txt`, so rebuild those that have this problem. If an embedding daemon is still running from before the upgrade, stop it with `leann daemon stop`.
