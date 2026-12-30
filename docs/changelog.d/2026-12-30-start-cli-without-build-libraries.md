## 2026-12-30: Start `leann` commands without loading torch and llama-index

- Every `leann` command imported llama-index (with pandas) and torch before doing anything: `cli.py` imported llama-index at the top, and creating the argument parser imported torch to look for CUDA, only to fill in the default of `leann build --embedding-model`. Now only the commands that use them load them.
- With the embedding daemon already running, `leann search` on a small IVF index takes 0.32 s instead of 3.5 s on a 4-vCPU Linux machine, and its peak memory drops from 382 MB to 64 MB. Searches of other indexes save the same 3 seconds, and so does each search of an MCP client, which runs its own `leann search` process. The results do not change.
- `leann build` picks the same default embedding model as before. `leann build --help` now names both defaults instead of the one for the current machine.
