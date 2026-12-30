## 2026-12-30: Give PDFs from a directory build their file name and dates

- `leann build` reads the PDFs of a `--docs` directory with PyMuPDF or pdfplumber and kept only
  their path. Their passages had an empty `file_name` and no dates, so
  `--metadata-filters '{"file_name": {"ends_with": ".pdf"}}'` found none of them and
  `--show-metadata` did not print these fields. With `--use-ast-chunking`, `file_path` was empty too.
- These passages now carry the same metadata as those of other files. An existing index needs one
  `leann build --force`.
