## 2026-12-22: Index directories whose path only starts like a submodule's

- `leann build --docs src` skipped all of `src` as a "git submodule" when
  `.gitmodules` listed something below it, such as `src/vendor/zlib`. A `docs`
  directory was likewise skipped next to a `docs-theme` submodule.
- Only a directory whose path is exactly a submodule path is skipped now.
- An index that missed files because of this needs one rebuild with `--force`.
