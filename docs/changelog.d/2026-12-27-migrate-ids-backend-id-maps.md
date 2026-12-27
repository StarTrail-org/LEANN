## 2026-12-27: Keep IVF and FlashLib indexes searchable after `leann migrate-ids`

- `migrate-ids` renamed the passages but not the ID map that the IVF, `flashlib` and `flashlib_ivf` backends search by. Every hit then pointed at an ID that no longer existed, so searches returned nothing. IVF is the default backend of the MCP `leann_build` tool.
- The command now renames the IDs in those maps too.
- An index of these backends that was already migrated has to be rebuilt with `leann rebuild <name> --force`.
