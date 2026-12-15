## 2026-12-09: `leann rebuild` and `leann watch` keep an index's passage ID scheme

- `leann rebuild` and `leann watch` re-run `leann build` with arguments rebuilt from the
  index's stored config, but those arguments left out `--id-scheme`. A rebuild therefore
  used the parser default, `sequential`, so an index built with `--id-scheme content-hash`
  (or converted by `leann migrate-ids`) was renumbered `0, 1, 2, ...` the first time a
  rebuild fell back to a full build (a modified or removed file, or any change to a compact
  index). Every passage ID changed, including those of untouched files, which breaks any
  stored reference to a passage, the reason content-hash IDs exist.
- The rebuilt arguments now pass the `passage_id_scheme` recorded in the index's
  `meta.json`. Indexes from before that field was recorded stay sequential, as before.
