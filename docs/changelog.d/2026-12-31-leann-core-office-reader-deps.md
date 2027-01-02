## 2026-12-31: Declare default Office reader dependencies in leann-core

- A fresh install of `leann` could not index `.docx` or `.pptx` files even though `leann build` selects both by default; `load_documents()` aborted on `docx2txt`/`pptx` being missing and left the rest of the directory unindexed.
- Added `docx2txt` and `python-pptx` to `leann-core`'s required dependencies and updated `uv.lock`, so installing `leann-core` provides the readers used by default extensions.
