## 2026-12-28: `--export-dir` is used when indexing WeChat exports

- `leann index-wechat --export-dir DIR` never read `DIR`. It always looked in
  `./wechat_export_test`, so it indexed nothing, or an old export left in that folder.
- `python -m apps.wechat_rag --export-dir DIR` had the same problem when `DIR` already held an
  export: it loaded whatever was in the default folders, or started a new export.
- Both now read the JSON files in `DIR`, and nothing else. Without `--export-dir`, or when `DIR`
  has no export yet, `apps.wechat_rag` still searches the default folders.
