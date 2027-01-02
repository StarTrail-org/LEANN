## 2026-12-27: `leann remove` only deletes the index it is asked to delete

- `leann remove documents --force` deleted the index of a project inside a registered one,
  whatever that index was called, if it was the only match. `leann build` names the files of
  every index `documents.leann.*`, and the lookup matched these names in nested projects and
  when run inside `.leann`. It now ignores them there too. Nested indexes are still found by
  their own name, and app indexes by their file or folder name.
- `leann remove team` deleted the indexes `team/notes` and `team/minutes`. A folder that only
  holds other indexes no longer counts as an index, and removing an index keeps the ones in
  folders below it. This includes the index that `leann build .` puts directly into
  `.leann/indexes/`.
- Run in the only registered project, `leann remove "" --force` and `leann remove . --force`
  deleted all its indexes. A name such as `../../docs`, or `link/docs` with `link` being a
  symlink in `.leann/indexes/`, deleted that folder, whether it was an index or not. Names no
  longer match a directory outside `.leann/indexes/`, except the files of an app index.
- `search`, `watch`, `rebuild`, `react`, `warmup`, `daemon` and `migrate-ids` share the lookup
  and no longer pick an index in these ways either.
