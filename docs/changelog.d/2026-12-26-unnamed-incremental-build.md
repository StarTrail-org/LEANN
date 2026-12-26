## 2026-12-26: Update an index that was built without a name

- `leann build --docs docs` names the index after the current directory. Running
  it again after adding a file crashed with `TypeError: unsupported operand
  type(s) for /: 'PosixPath' and 'NoneType'`, so the new file was not indexed
  unless the index was rebuilt with `--force` or the name was given.
- The second run now adds the new file to the same index.
