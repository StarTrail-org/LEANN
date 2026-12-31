## 2026-12-11: Decode BOM-marked text files with their declared encoding

- `FallbackTextReader` tried UTF-8, then cp1252, then UTF-8 with replacement characters. A UTF-16
  or UTF-32 file is also valid cp1252, so the fallback accepted it and indexed the whole document
  as mojibake (`ÿþh\x00e\x00l\x00l\x00o\x00`) instead of its text. Files that start with a
  byte-order mark now decode with the encoding that mark declares, before the UTF-8/cp1252 chain
  runs; files without one keep the existing behaviour.
- A UTF-8 byte-order mark also leaked into the index: `utf-8` decoding succeeds but keeps the mark,
  so the first chunk of every such file began with U+FEFF. Decoding UTF-8 with a BOM as
  `utf-8-sig` drops it.
- A marked file that does not decode cleanly (a truncated export, one stray trailing byte) is still
  read with its declared encoding: only the bad bytes become U+FFFD, with a warning, instead of the
  whole document falling through to cp1252 as mojibake to save a single character.
- This matters for files other tools write by default: Windows Notepad's "Unicode" save, Excel's
  "Unicode Text" export and PowerShell `Out-File -Encoding Unicode` all produce UTF-16.
