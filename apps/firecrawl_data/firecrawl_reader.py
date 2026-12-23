"""Read source-attributed web documents using the Firecrawl search and scrape API."""

import asyncio
import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)
API_URL = "https://api.firecrawl.dev/v2"
USER_AGENT = "LEANN-Firecrawl/0.1 (https://github.com/StarTrail-org/LEANN)"
ERRORS = {401: "invalid API key", 402: "out of credits", 429: "rate limited"}


def _error_message(payload: Any) -> str | None:
    """Extract a readable error message from a Firecrawl JSON payload, if present."""
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, str) and error.strip():
        return error.strip()
    if isinstance(error, dict):
        message = error.get("message")
        if isinstance(message, str) and message.strip():
            return message.strip()
    message = payload.get("message")
    if isinstance(message, str) and message.strip():
        return message.strip()
    return None


def _check(response: httpx.Response, what: str) -> dict[str, Any]:
    """Return the ``data`` object, raising with Firecrawl's message for a failed call."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if response.status_code != 200:
        reason = _error_message(payload) or ERRORS.get(response.status_code) or response.text[:200]
        raise RuntimeError(f"Firecrawl {what} failed (HTTP {response.status_code}): {reason}")
    if not isinstance(payload, dict):
        raise RuntimeError(f"Firecrawl {what} returned an invalid response")
    if payload.get("success") is False:
        reason = _error_message(payload) or "request failed"
        raise RuntimeError(f"Firecrawl {what} failed: {reason}")
    data = payload.get("data")
    if not isinstance(data, dict):
        raise RuntimeError(f"Firecrawl {what} returned an invalid response")
    return data


def _string(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


class FirecrawlReader:
    """Search the web and optionally scrape result pages for local LEANN ingestion.

    This reader sends the search query to Firecrawl using ``api_key`` or the
    ``FIRECRAWL_API_KEY`` environment variable. It does not load dotenv files.
    """

    def __init__(self, api_key: str | None = None, timeout: float = 90.0):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.api_key = (api_key or os.environ.get("FIRECRAWL_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("A Firecrawl API key is required (set FIRECRAWL_API_KEY)")
        self.timeout = timeout

    async def read_web_data(
        self, query: str, max_results: int = 5, scrape: bool = False
    ) -> list[dict[str, Any]]:
        """Return text/metadata documents for 1-20 search results.

        With scrape enabled, Firecrawl returns clean Markdown for each result
        via ``scrapeOptions`` in the same request. Any result missing Markdown
        keeps its search snippet and emits a warning. Search and transport
        failures propagate; the reader does not retry. The timeout bounds the
        entire operation.
        """
        if not query.strip():
            raise ValueError("A nonempty search query is required")
        if not 1 <= max_results <= 20:
            raise ValueError("max_results must be between 1 and 20")
        return await asyncio.wait_for(self._read(query, max_results, scrape), timeout=self.timeout)

    async def _read(self, query: str, max_results: int, scrape: bool) -> list[dict[str, Any]]:
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT}
        body: dict[str, Any] = {"query": query, "limit": max_results}
        if scrape:
            body["scrapeOptions"] = {"formats": ["markdown"], "onlyMainContent": True}
        async with httpx.AsyncClient(headers=headers, timeout=self.timeout) as client:
            search = _check(await client.post(f"{API_URL}/search", json=body), "search")
        results = search.get("web")
        if not isinstance(results, list):
            raise RuntimeError("Firecrawl search response is missing its web list")
        selected: dict[str, dict[str, Any]] = {}
        for item in results:
            if not isinstance(item, dict):
                continue
            meta = _mapping(item.get("metadata"))
            url = (
                _string(item.get("url"))
                or _string(meta.get("sourceURL"))
                or _string(meta.get("url"))
            )
            if url:
                selected.setdefault(url, item)
            if len(selected) >= max_results:
                break
        documents: list[dict[str, Any]] = []
        for url, item in selected.items():
            meta = _mapping(item.get("metadata"))
            snippet = _string(item.get("description")) or _string(meta.get("description"))
            markdown = _string(item.get("markdown")) if scrape else ""
            if scrape and not markdown:
                status_code = meta.get("statusCode")
                reason = _string(meta.get("error")) or (
                    f"HTTP {status_code}"
                    if isinstance(status_code, int) and status_code >= 400
                    else "no markdown returned"
                )
                logger.warning(
                    "Scrape returned no Markdown for %s (%s); keeping its snippet", url, reason
                )
            text = markdown or snippet
            if text:
                title = _string(meta.get("title")) or _string(item.get("title")) or url
                documents.append(
                    {"text": text, "metadata": {"url": url, "title": title, "source": "firecrawl"}}
                )
        return documents
