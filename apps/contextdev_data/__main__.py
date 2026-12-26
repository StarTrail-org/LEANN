"""Export filtered Context.dev search summaries as Markdown for leann build."""

import argparse
import asyncio
import hashlib
import re
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .contextdev_reader import MAX_RESULTS, ContextDevReader


def document_filename(url: str) -> str:
    """Keep the readable host/path and URL digest used by the other web exporters."""
    parts = urlsplit(url)
    slug = re.sub(r"[^A-Za-z0-9]+", "-", f"{parts.netloc}{parts.path}").strip("-").lower()
    digest = hashlib.sha256(url.encode()).hexdigest()[:10]
    return f"{slug[:80].rstrip('-') or 'page'}-{digest}.md"


def write_documents(documents: list[dict[str, Any]], output_dir: Path) -> list[Path]:
    """Write one Markdown file per distinct source URL."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for doc in documents:
        meta = doc["metadata"]
        path = output_dir / document_filename(meta["url"])
        lines = [f"# {meta['title']}", "", f"Source: {meta['url']}"]
        if "published_at" in meta:
            lines.append(f"Published: {meta['published_at']}")
        lines.extend(["", doc["text"], ""])
        path.write_text("\n".join(lines), encoding="utf-8")
        paths.append(path)
    return paths


def main() -> None:
    """Run the Context.dev export command."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--search-query", required=True)
    parser.add_argument("--max-results", type=int, default=5, help=f"1-{MAX_RESULTS} (default: 5)")
    parser.add_argument("--timeout", type=float, default=30, help="Search timeout in seconds")
    parser.add_argument("--domain", action="append", help="Allowed domain; repeat for more")
    parser.add_argument("--language", action="append", help="Language code; repeat for more")
    parser.add_argument("--date-from", type=date.fromisoformat, metavar="YYYY-MM-DD")
    parser.add_argument("--date-to", type=date.fromisoformat, metavar="YYYY-MM-DD")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        documents = asyncio.run(
            ContextDevReader(timeout=args.timeout).read_web_data(
                args.search_query,
                args.max_results,
                domains=args.domain,
                languages=args.language,
                date_from=args.date_from,
                date_to=args.date_to,
            )
        )
    except (ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    if not documents:
        parser.exit(1, "No usable search results; nothing was written.\n")

    paths = write_documents(documents, args.output_dir)
    print(f"Exported {len(paths)} web documents to {args.output_dir}")


if __name__ == "__main__":
    main()
