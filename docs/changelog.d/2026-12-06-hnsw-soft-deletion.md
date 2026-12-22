## 2026-12-06: HNSW indexes take updates without inserting into the graph

- `LeannBuilder.update_index()` inserted each new passage into an HNSW graph with `index.add()`. On
  a pruned index every insertion recomputes the passages it visits: adding a 45-chunk file to an
  index of LEANN's own sources (3,589 chunks, all-MiniLM-L6-v2, CPU) recomputed 82,853 passages and
  took 1,744 s, where building the whole index takes about 66 s. Removals were not applied to HNSW,
  so `leann build` rebuilt the whole index for every modified or removed file, and compact indexes
  refused updates. Updates now ask no embedding server for passages, so the passage cache of
  2026-12-05 serves searches only; its `update_index()` figures describe the insertion path this
  change replaces.
- A removed passage now keeps its graph node, which searches route through but never return (an
  `IDSelectorBitmap` in `SearchParametersHNSW.sel`); the embedding server answers it from the vector
  kept in `<name>.leann.side.npz`. An added passage is kept in the same file and scored exactly at
  search time. Removals follow the paper's soft deletion; additions do not follow its delayed
  insertion: they are never inserted into the graph, and every query scores all of them until the
  update that rebuilds the graph from the passage store, once removed and added passages together
  pass a share of the graph's nodes. That cost grows linearly
  with the buffered passages and needs no recomputation: on the index of LEANN's sources above,
  with 1, 2.5 and 5% of its 3,589 nodes as buffered additions, the exact scoring took 0.20, 0.22
  and 0.24 ms per query, and the passages a query recomputes stayed the same (about 830, about
  20 s per query).
- `leann build --rebuild-share R`, or `rebuild_share=R` in `LeannBuilder`, sets that share for one
  index (default 0.05, the paper's example). The metadata records it, and later updates, `leann
  rebuild` and `leann watch` use it; a value given with a later update replaces it.
  `LEANN_HNSW_REBUILD_SHARE` changes the default for indexes that record none.
- The metadata records the side file (`side_state`: counts, the graph's size, its SHA-256) and is
  the update's commit; every file an update writes is replaced whole (written beside, synced,
  renamed), so an update that stops leaves the old index or the new one. A side file that the
  metadata does not record, a missing one, or one written for another graph is refused, and
  while files that change together are replaced, `<name>.leann.rebuilding` makes a searcher
  refuse the index; both refusals name the command that makes the index open again (`leann
  rebuild <name> --force` for an index that `leann build` made).
- On the same index `leann build` takes 6.8 s for a one-line edit of a 31-chunk file (66.5 s
  before), 6.9 s for a deleted 122-chunk file (66.6 s) and 6.4 s for the added 45-chunk file
  (1,744 s). Searches miss what the unchanged graph misses, and a few results more on questions
  that land on a deleted file: 127 of 130 exact results after the 122-chunk deletion, against 129
  for a fresh build.
- Compact indexes take updates, and `leann build` uses one incremental path for HNSW and IVF. For
  IVF this also drops the index of a corpus whose every file was deleted, as #491 does for HNSW
  (the emptied IVF index raised an `AssertionError` on search), and updates an index built with
  `--compact`.
- Costs: a pruned or compact index embeds each removed passage once, also in an update that
  rebuilds; the side file holds 4·d bytes per removed or added passage until the rebuild, and a
  removed passage's vector stays on disk until then while its text goes at once. An older `leann`
  reading an updated index returns no removed passage but does not see the added ones until the
  rebuild.
