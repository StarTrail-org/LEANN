## 2026-12-22: `leann build --docs` indexes a directory inside `node_modules` or `venv`

- When the `--docs` directory has no `.gitignore`, `leann build` skips `.git`, `.DS_Store`,
  `__pycache__`, `node_modules`, `.venv` and `venv`. It looked for those names in the whole
  absolute path, so `leann build lib-docs --docs ./node_modules/some-lib` skipped every file,
  printed "Index up to date." and created no index.
- Only the part of the path below the `--docs` directory is checked now. A `node_modules`
  folder inside that directory is still skipped.
