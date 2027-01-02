## 2026-12-27: Code chunks keep the rest of a line that is cut between chunks

- `leann build` drops the first line of a code chunk when it is a piece of a line that contains
  `|`, since the chunk overlap repeats that piece from the previous chunk. It also dropped the
  piece when it was not a repetition, because the line had been cut at the chunk size. The text was
  then in no chunk, and no search could find it: `while dscl . -search /Users UniqueID "$uid"
  2>/dev/null | grep -q .; do` was indexed as `while dscl .`.
- The piece is now dropped only when the previous chunk holds it. Rebuild an index with
  `leann rebuild <name> --force` to add the missing text.
