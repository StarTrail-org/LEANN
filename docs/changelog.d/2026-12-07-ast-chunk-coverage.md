## 2026-12-07: AST code chunks show the file's line numbers

- With `--use-ast-chunking`, each line of a code chunk is prefixed with its line number, counted
  since #245 from astchunk's `start_line_no`. That is a 0-based tree-sitter row, so every line
  showed the number of the line above it (`0|import os` for line 1), while code chunked without
  AST is numbered from 1. Lines are now numbered from `start_line_no + 1`.
- A chunk whose astchunk text starts with a line break (for example a docstring body that
  begins after its opening quotes) lost the line break to `.strip()`, which moved its lines up
  one more. Now only trailing whitespace and the spaces astchunk pads the first line with are
  stripped, so the line break stays.
- Indexes built before this change keep the old numbers until they are rebuilt with
  `leann build --force`.

## 2026-12-07: AST chunking indexes the text astchunk leaves out

- astchunk never places an AST node larger than `--ast-chunk-size` in a chunk; it places the
  node's children instead, so the node's own text outside its children is in no chunk. A long
  docstring, comment or string literal has no children, so none of its text was indexed, and
  the chunk around it showed blank space in its place.
- `create_ast_chunks` now adds every non-whitespace character that no chunk holds. astchunk
  places each node at its tree-sitter row and byte column, so the added text keeps its own rows
  and columns, with what other chunks hold blanked out. Consecutive rows of it form chunks of at
  most `--ast-chunk-size` non-whitespace characters, and a single row with more is cut into
  pieces of at most that size. Added chunks carry `start_line_no` and `end_line_no` like
  astchunk's, so they are numbered with the file's line numbers.
- Indexes built before this change get the text when rebuilt with `leann build --force`.
