## 2026-12-23: Index files named on --docs whatever their extension

- `leann build logs --docs app.log` printed "Index up to date." and built no index: the loader
  reads any file named on `--docs`, but the change check skipped names without a listed
  extension (`Makefile`, `.log`, `.csv`, or anything outside `--file-types`).
- Next to other sources such a file was indexed once, and later edits to it were not noticed.
- The change check now tracks every named file, and a first build that finds nothing to index
  says "No documents found".
