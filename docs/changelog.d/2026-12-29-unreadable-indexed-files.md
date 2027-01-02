## 2026-12-29: Keep indexed passages when a file temporarily cannot be read

- An incremental build could treat a file it found but could not read as deleted and remove its passages from an IVF index.
- The scan now keeps the last known fingerprint for that file and checks it again on the next scan. Files that are actually removed still leave the index.
