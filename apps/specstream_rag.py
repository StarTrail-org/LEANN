"""
Web RAG example using the SpecStream search and extract API and the unified interface.

Searches the web through SpecStream (optionally extracting each result page to
Markdown), then chunks and indexes the text in LEANN. Needs SPECSTREAM_API_KEY.

Usage:
    python -m apps.specstream_rag --search-query "LEANN low storage vector index" \\
        --extract --query "How does LEANN save storage?"
"""

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from base_rag_example import BaseRAGExample
from chunking import create_text_chunks
from llama_index.core import Document

from .specstream_data.specstream_reader import SpecStreamReader


class SpecStreamWebRAG(BaseRAGExample):
    """RAG example for web documents from SpecStream search and extract."""

    def __init__(self):
        super().__init__(
            name="SpecStream Web",
            description="Search the web with SpecStream and run RAG over the results",
            default_index_name="specstream_web_index",
        )

    def _add_specific_arguments(self, parser: argparse.ArgumentParser):
        web_group = parser.add_argument_group("SpecStream Web Parameters")
        web_group.add_argument("--search-query", required=True, help="What to search the web for")
        web_group.add_argument("--max-results", type=int, default=5, help="Use 1-20 search results")
        web_group.add_argument(
            "--extract", action="store_true", help="Extract each result page to Markdown"
        )
        web_group.add_argument(
            "--speed", choices=["fast", "default"], default="fast", help="SpecStream search speed"
        )
        web_group.add_argument(
            "--timeout", type=float, default=90, help="Overall web timeout in seconds"
        )
        web_group.add_argument(
            "--chunk-size", type=int, default=256, help="Text chunk size (default: 256)"
        )
        web_group.add_argument(
            "--chunk-overlap", type=int, default=128, help="Text chunk overlap (default: 128)"
        )

    async def load_data(self, args) -> list[dict[str, Any]]:
        print(f"Searching the web via SpecStream: {args.search_query}")
        reader = SpecStreamReader(timeout=args.timeout, speed=args.speed)
        web_documents = await reader.read_web_data(
            args.search_query, args.max_results, args.extract
        )
        for document in web_documents:
            print(f"  - {document['metadata']['title']} ({document['metadata']['url']})")
        documents = [
            # Keep title and URL in the text so the LLM can cite its sources.
            Document(
                text=f"{doc['metadata']['title']}\nSource: {doc['metadata']['url']}\n\n{doc['text']}",
                metadata=doc["metadata"],
            )
            for doc in web_documents
        ]
        texts = create_text_chunks(
            documents, chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap
        )
        print(f"Created {len(texts)} text chunks from {len(documents)} web documents")
        return texts


if __name__ == "__main__":
    asyncio.run(SpecStreamWebRAG().run())
