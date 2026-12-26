"""Collect search summaries with their sources for local LEANN ingestion."""

import asyncio
import math
import os
import re
from datetime import date, datetime, timezone
from typing import Any
from urllib.parse import urlsplit

import httpx

SEARCH_URL = "https://api.context.dev/v1/search"
MAX_RESULTS = 100


class ContextDevReader:
    """Search once per call, without fetching result URLs or loading dotenv files."""

    def __init__(self, api_key: str | None = None, timeout: float = 30):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive and finite")
        self.timeout = timeout
        key = os.getenv("CONTEXT_DEV_API_KEY", "") if api_key is None else api_key
        self.api_key = key.strip()
        if not re.fullmatch(r"[!-~]+", self.api_key):
            raise ValueError("Set CONTEXT_DEV_API_KEY to a printable ASCII key without spaces")

    async def read_web_data(
        self,
        query: str,
        max_results: int = 5,
        *,
        domains: list[str] | None = None,
        languages: list[str] | None = None,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> list[dict[str, Any]]:
        """Return ranked text/metadata documents, optionally scoped before ranking."""
        if not query.strip() or len(query) > 500:
            raise ValueError("Provide a nonempty search query of at most 500 characters")
        if type(max_results) is not int or not 1 <= max_results <= MAX_RESULTS:
            raise ValueError(f"max_results must be an integer between 1 and {MAX_RESULTS}")
        if date_from and date_to and date_from > date_to:
            raise ValueError("date_from must not be after date_to")

        index: dict[str, Any] = {"id": "web"}
        if domains:
            if len(domains) > 100 or any(
                not re.fullmatch(r"(?:[a-zA-Z0-9-]+\.)+[a-zA-Z0-9-]+", host) for host in domains
            ):
                raise ValueError("Supply at most 100 domain names, without schemes or paths")
            index["includeDomains"] = [domain.lower() for domain in domains]
        if languages:
            index["languages"] = languages
        if date_from or date_to:
            index["date"] = {
                key: value.isoformat()
                for key, value in (("from", date_from), ("to", date_to))
                if value
            }

        # Do not forward credentials through an ambient proxy or trust a custom CA implicitly.
        try:
            async with httpx.AsyncClient(
                timeout=self.timeout, follow_redirects=False, trust_env=False
            ) as client:
                response = await asyncio.wait_for(
                    client.post(
                        SEARCH_URL,
                        headers={"Authorization": f"Bearer {self.api_key}"},
                        json={"query": query, "limit": max_results, "index": index},
                    ),
                    timeout=self.timeout,
                )
        except (asyncio.TimeoutError, httpx.TimeoutException):
            raise RuntimeError("Context.dev search timed out") from None
        except httpx.HTTPError:
            raise RuntimeError("Context.dev search request failed") from None
        if response.status_code != 200:
            raise RuntimeError(f"Context.dev search failed (HTTP {response.status_code})")
        try:
            data = response.json()
        except ValueError:
            raise RuntimeError("Invalid Context.dev search response") from None
        if not isinstance(data, dict) or not isinstance(data.get("results"), list):
            raise RuntimeError("Missing Context.dev results list")

        documents = []
        seen = set()
        for row in data["results"]:
            if not isinstance(row, dict):
                continue
            url = row.get("url")
            text = row.get("description")
            if not isinstance(url, str) or not isinstance(text, str) or not text.strip():
                continue
            try:
                parts = urlsplit(url)
                host = parts.hostname
            except ValueError:
                continue
            if parts.scheme not in ("https", "http") or not host or parts.username is not None:
                continue
            if domains and not any(
                host == domain or host.endswith("." + domain) for domain in index["includeDomains"]
            ):
                continue
            if url in seen or re.search(r"[\s\\]", url):
                continue
            title = row.get("title")
            title = " ".join(title.split()) if isinstance(title, str) and title.strip() else url
            metadata = {"source": "contextdev", "url": url, "title": title}
            published = row.get("published_at")
            if isinstance(published, str) and published:
                try:
                    stamp = datetime.fromisoformat(published.replace("Z", "+00:00"))
                    if stamp.tzinfo is None:
                        stamp = stamp.replace(tzinfo=timezone.utc)
                    day = stamp.astimezone(timezone.utc).date()
                except (ValueError, OverflowError):
                    continue
                if (date_from and day < date_from) or (date_to and day > date_to):
                    continue
                metadata["published_at"] = " ".join(published.split())
            elif date_from or date_to:
                continue
            if any(self.api_key in value for value in (text, *metadata.values())):
                raise RuntimeError("Unexpected credential in Context.dev results")
            documents.append({"text": text.strip(), "metadata": metadata})
            seen.add(url)
            if len(documents) == max_results:
                break
        return documents
