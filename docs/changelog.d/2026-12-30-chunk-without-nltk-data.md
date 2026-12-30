## 2026-12-30: Chunk documents without nltk's data files

- On Linux, `leann build` could stop with "Security Violation [pathsec.open]: refusing multiply-linked file" right after `uv pip install leann`, at the first paragraph longer than a chunk. The sentence splitter of llama-index loads nltk's stopwords, which it does not use, and nltk 3.10.3 and later refuse to read files that uv or conda hard-linked from their cache. In a group-writable environment the build stopped with "Resource 'stopwords' not found" instead.
- The example apps chunk through `create_text_chunks()`, which catches the error: the first such document became a single chunk, and the embedding model reads only the start of it.
- Sentences are now split by the same nltk tokenizer without its data files. The chunks are the same as before, and neither `UV_LINK_MODE=copy` nor `NLTK_DATA` is needed.
