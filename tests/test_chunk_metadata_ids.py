"""Each chunk gets its own metadata dict, so per-chunk passage IDs stay distinct."""

from leann.chunking_utils import create_text_chunks
from leann.cli import LeannCLI
from llama_index.core import Document


def test_incremental_chunk_ids_are_unique_per_chunk():
    doc = Document(
        text=" ".join(f"word{i}" for i in range(400)),
        metadata={"file_path": "/tmp/notes.md"},
    )
    # --use-ast-chunking sends non-code files through create_traditional_chunks.
    chunks = create_text_chunks([doc], chunk_size=64, chunk_overlap=8, use_ast_chunking=True)
    assert len(chunks) > 1

    LeannCLI._assign_chunk_ids(chunks)

    # LeannBuilder.add_text takes the passage ID from metadata["id"].
    assert [c["metadata"]["id"] for c in chunks] == [c["id"] for c in chunks]
    assert len({c["metadata"]["id"] for c in chunks}) == len(chunks)
