## 2026-12-29: Remove deleted files from indexes built from a file and a directory

- With `leann build notes --docs MEMORY.md memory/`, deleting `MEMORY.md` left
  its passages searchable even after `leann watch notes --once` detected the deletion.
- Replaying the same inputs keeps the named file in the sync scope. Watch and
  rebuild remove its passages and pick it up again if it reappears.
