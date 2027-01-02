## 2026-12-31: Load explicit input files independently in load_documents

- Passing multiple files from the same directory on `--docs` grouped them into one `SimpleDirectoryReader` call, so a failure on one file (for example an `ImportError` for a missing `.docx` or `.pptx` reader dependency, or an unreadable file) aborted the batch and dropped valid sibling files.
- `LeannCLI.load_documents()` now loads each explicit file in its own `SimpleDirectoryReader` call, logs a warning naming the failing file, and continues loading the remaining files.
