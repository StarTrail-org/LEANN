from __future__ import annotations

import io
from pathlib import Path
from typing import Any

MAX_FILES = 5
MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_TOTAL_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_UPLOAD_TEXT_CHARS = 180_000
MAX_UPLOAD_CHUNKS = 300
MAX_SAMPLE_TEXT_CHARS = 320_000
MAX_SAMPLE_CHUNKS = 1600
CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
AST_CHUNK_SIZE = 160
AST_CHUNK_OVERLAP = 16
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_NAME = "workspace-index"

SUPPORTED_TEXT_EXTENSIONS = {
    ".c",
    ".cpp",
    ".cs",
    ".go",
    ".html",
    ".java",
    ".js",
    ".jsx",
    ".json",
    ".md",
    ".py",
    ".rs",
    ".sql",
    ".toml",
    ".ts",
    ".tsx",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}

SAMPLE_FILES = (
    Path("README.md"),
    Path("docs/faq.md"),
    Path("docs/features.md"),
    Path("packages/leann-core/src/leann/api.py"),
    Path("packages/leann-core/src/leann/chunking_utils.py"),
    Path("packages/leann-core/src/leann/embedding_compute.py"),
    Path("packages/leann-core/src/leann/registry.py"),
    Path("packages/leann-backend-hnsw/leann_backend_hnsw/hnsw_backend.py"),
)

EVALUATION_CASES = (
    {
        "query": "How does LEANN save vector storage while keeping the HNSW search graph?",
        "relevant_sources": {
            "README.md",
            "packages/leann-backend-hnsw/leann_backend_hnsw/hnsw_backend.py",
        },
    },
    {
        "query": "How are source files split into AST-aware code chunks?",
        "relevant_sources": {"packages/leann-core/src/leann/chunking_utils.py"},
    },
    {
        "query": "Where does the builder write passage text and build embeddings?",
        "relevant_sources": {"packages/leann-core/src/leann/api.py"},
    },
    {
        "query": "How does LEANN compute sentence-transformer embeddings on CPU or GPU?",
        "relevant_sources": {"packages/leann-core/src/leann/embedding_compute.py"},
    },
    {
        "query": "How does LEANN discover and register search backends?",
        "relevant_sources": {"packages/leann-core/src/leann/registry.py"},
    },
)


def source_level_metrics(
    retrieved_sources: list[str], relevant_sources: set[str]
) -> dict[str, Any]:
    unique_sources = list(dict.fromkeys(retrieved_sources))
    relevant_rank = next(
        (rank for rank, source in enumerate(unique_sources, start=1) if source in relevant_sources),
        None,
    )
    hits = relevant_sources & set(unique_sources)
    return {
        "retrieved_sources": unique_sources,
        "recall": len(hits) / len(relevant_sources) if relevant_sources else 0.0,
        "precision": len(hits) / len(unique_sources) if unique_sources else 0.0,
        "reciprocal_rank": 1 / relevant_rank if relevant_rank else 0.0,
    }


def display_name(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def read_uploaded_file(filename: str, content: bytes) -> str:
    extension = Path(filename).suffix.lower()
    if extension == ".pdf":
        from PyPDF2 import PdfReader

        reader = PdfReader(io.BytesIO(content))
        if len(reader.pages) > 50:
            raise ValueError(f"{display_name(filename)} has more than 50 pages.")
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if extension not in SUPPORTED_TEXT_EXTENSIONS:
        raise ValueError(f"{display_name(filename)} has an unsupported file type.")
    return content.decode("utf-8-sig")


def load_sample_documents() -> list[tuple[str, str]]:
    repository_root = Path(__file__).resolve().parents[2]
    documents = []
    for relative_path in SAMPLE_FILES:
        path = repository_root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Guided sample source is missing: {relative_path}")
        documents.append((relative_path.as_posix(), path.read_text(encoding="utf-8")))
    return documents


def prepare_chunks(
    documents: list[tuple[str, str]],
    *,
    use_ast_chunking: bool,
    sample_mode: bool,
) -> list[dict[str, Any]]:
    total_chars = sum(len(text) for _, text in documents)
    max_chars = MAX_SAMPLE_TEXT_CHARS if sample_mode else MAX_UPLOAD_TEXT_CHARS
    max_chunks = MAX_SAMPLE_CHUNKS if sample_mode else MAX_UPLOAD_CHUNKS
    if total_chars > max_chars:
        raise ValueError(
            f"The selected content is {total_chars:,} characters. "
            f"This workspace limit is {max_chars:,} characters."
        )

    from leann.chunking_utils import create_text_chunks
    from llama_index.core import Document

    source_documents = [
        Document(
            text=text,
            metadata={
                "source": display_name(name) if not sample_mode else name,
                "file_name": display_name(name),
                "file_path": name,
            },
        )
        for name, text in documents
    ]
    chunks = create_text_chunks(
        source_documents,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        use_ast_chunking=use_ast_chunking,
        ast_chunk_size=AST_CHUNK_SIZE,
        ast_chunk_overlap=AST_CHUNK_OVERLAP,
        max_tokens_per_chunk=256,
    )
    if not chunks:
        raise ValueError("No readable text was found in the selected sources.")
    if len(chunks) > max_chunks:
        raise ValueError(
            f"The content creates {len(chunks):,} chunks; this workspace limit is "
            f"{max_chunks:,}. Select fewer or smaller files."
        )
    return chunks
