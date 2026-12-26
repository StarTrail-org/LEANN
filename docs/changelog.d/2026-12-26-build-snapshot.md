## 2026-12-26: Keep edits made during a full index build visible to the next sync

- A full build could record newer file contents than it indexed. Later builds and watchers then missed additions, edits and deletions made during embedding.
- Publish the snapshot taken before loading the documents alongside the successfully built index, including on forced and fallback rebuilds.
