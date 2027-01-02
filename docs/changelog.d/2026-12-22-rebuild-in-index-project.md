## 2026-12-22: `leann rebuild` and `leann watch` update an index of another project in place

- `leann rebuild <name>` and `leann watch <name>` also find an index that belongs to another
  registered project (a directory listed in `~/.leann/projects.json`), but the build they
  started wrote to `.leann/indexes` of the current directory. The index they had found stayed
  out of date, and a second full copy appeared under the current directory, which later
  commands run there used instead.
- Both commands now build in the project that holds the index. For an index in the current
  project nothing changes. A copy left by an earlier run can be deleted with `leann remove`.
