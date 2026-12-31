## 2026-12-23: Do not index every file again when the --docs file list changes

- `leann build my-project --docs $(git ls-files)` looked for a snapshot named after the exact
  file list. After a file was added or deleted there was none, so every file counted as new and
  its passages were added a second time, and a deleted file stayed in the index.
- The build now continues from the last list's snapshot when the new list only lacks files that
  are gone from disk, so only the files that changed are processed.
- An IVF update also removes the old passages of a file that an earlier build indexed under
  another scope, such as `--docs src` followed by `--docs src/a.py`.
