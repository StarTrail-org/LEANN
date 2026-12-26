"""Read source-attributed web documents using TinyFish's TinySearch and TinyFetch APIs."""

import asyncio
import logging
import os
import re
from typing import Any

import httpx

logger = logging.getLogger(__name__)
SEARCH_URL = "https://api.search.tinyfish.ai"
FETCH_URL = "https://api.fetch.tinyfish.ai"
USER_AGENT = "LEANN-TinyFish/0.1 (https://github.com/StarTrail-org/LEANN)"
# Optional TinyFish header; a fixed name with no user data.
CLIENT_NAME = "LEANN"
ERRORS = {
    401: "invalid API key",
    402: "no credits left on the account",
    403: "request forbidden by the upstream service",
    429: "rate limited",
}
MAX_QUERY_CHARS = 2000
MAX_RESULTS = 10  # TinyFetch takes at most 10 URLs per request.
# Below TinyFetch's 110 s per-URL ceiling, so a slow page fails alone.
PER_URL_TIMEOUT_MS = 45_000
# Fetch stops this long before the overall deadline, keeping the snippets.
FETCH_MARGIN = 1.0
# Seconds left for TinyFetch to answer after its per-URL limit runs out.
FETCH_HEADROOM = 2.0
_HEADER_SAFE = re.compile(r"[!-~]+")


def _check(response: httpx.Response, what: str, api_key: str) -> dict[str, Any]:
    """Return the JSON body, raising with TinyFish's message for a failed call."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if response.status_code != 200:
        error = payload.get("error") if isinstance(payload, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        reason = str(message or ERRORS.get(response.status_code) or response.text)
        reason = reason.replace(api_key, "[REDACTED]")[:200]
        raise RuntimeError(f"TinyFish {what} failed (HTTP {response.status_code}): {reason}")
    if not isinstance(payload, dict):
        raise RuntimeError(f"TinyFish {what} returned an invalid response")
    return payload


class TinyFishReader:
    """Search the web and optionally fetch result pages for local LEANN ingestion.

    This reader sends the search query and selected URLs to TinyFish, with the
    API key from ``api_key`` or the ``TINYFISH_API_KEY`` environment variable.
    It does not load dotenv files. No location or language is sent, so search
    results use TinySearch's US/English default.
    """

    def __init__(self, api_key: str | None = None, timeout: float = 150.0):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.api_key = (api_key or os.environ.get("TINYFISH_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("A TinyFish API key is required (set TINYFISH_API_KEY)")
        if not _HEADER_SAFE.fullmatch(self.api_key):
            # httpx would quote the bad header value, key included, in its error.
            raise ValueError("TINYFISH_API_KEY contains spaces or non-ASCII characters")
        self.timeout = timeout

    async def read_web_data(
        self, query: str, max_results: int = 5, fetch: bool = False
    ) -> list[dict[str, Any]]:
        """Return text/metadata documents for 1-10 search results.

        With fetch enabled, the selected URLs are fetched as Markdown in one
        TinyFetch request that ends before the overall timeout. A page that is
        not fetched, or a failed or timed-out fetch request, keeps its search
        snippet and emits a warning. Search errors propagate; the reader does
        not retry. The timeout bounds the entire operation, so a timeout of a
        few seconds leaves no time to fetch.
        """
        if not query.strip():
            raise ValueError("A nonempty search query is required")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"The search query must be at most {MAX_QUERY_CHARS} characters")
        if not 1 <= max_results <= MAX_RESULTS:
            raise ValueError(f"max_results must be between 1 and {MAX_RESULTS}")
        return await asyncio.wait_for(self._read(query, max_results, fetch), timeout=self.timeout)

    async def _read(self, query: str, max_results: int, fetch: bool) -> list[dict[str, Any]]:
        deadline = asyncio.get_running_loop().time() + self.timeout
        headers = {
            "X-API-Key": self.api_key,
            "X-TF-Client-Name": CLIENT_NAME,
            "User-Agent": USER_AGENT,
        }
        async with httpx.AsyncClient(headers=headers, timeout=self.timeout) as client:
            response = await client.get(SEARCH_URL, params={"query": query})
            search = _check(response, "search", self.api_key)
            rows = search.get("results")
            if not isinstance(rows, list):
                raise RuntimeError("TinyFish search response is missing its results list")
            # TinySearch has no count parameter; the list is cut here.
            selected: dict[str, dict[str, Any]] = {}
            for row in rows:
                url = row.get("url") if isinstance(row, dict) else None
                if isinstance(url, str) and url.startswith(("https://", "http://")):
                    selected.setdefault(url, row)
                if len(selected) >= max_results:
                    break
            pages: dict[str, dict[str, Any]] = {}
            if fetch and selected:
                budget = deadline - asyncio.get_running_loop().time() - FETCH_MARGIN
                pages = await self._fetch(client, list(selected), self.api_key, budget)
        documents = []
        for url, row in selected.items():
            page = pages.get(url, {})
            snippet = row.get("snippet")
            snippet = snippet.strip() if isinstance(snippet, str) else ""
            text = page.get("text")
            text = text.strip() if isinstance(text, str) else ""
            text = text or snippet
            if text:
                title = page.get("title") or row.get("title") or url
                documents.append(
                    {"text": text, "metadata": {"url": url, "title": title, "source": "tinyfish"}}
                )
        return documents

    @staticmethod
    async def _fetch(
        client: httpx.AsyncClient, urls: list[str], api_key: str, budget: float
    ) -> dict[str, dict[str, Any]]:
        """Fetch the URLs in one request; pages that fail are logged and left out."""
        pages: dict[str, dict[str, Any]] = {}
        per_url_ms = min(PER_URL_TIMEOUT_MS, int((budget - FETCH_HEADROOM) * 1000))
        if per_url_ms < 1000:
            logger.warning("No time left to fetch pages; keeping the search snippets")
            return pages
        body = {"urls": urls, "format": "markdown", "per_url_timeout_ms": per_url_ms}
        try:
            response = await asyncio.wait_for(
                client.post(FETCH_URL, json=body, timeout=budget), timeout=budget
            )
            results = _check(response, "fetch", api_key)
        except asyncio.TimeoutError:
            logger.warning("TinyFish fetch timed out; keeping the search snippets")
            return pages
        except (httpx.HTTPError, RuntimeError) as error:
            # httpx errors can quote the request; log the type, not the text.
            reason = str(error) if isinstance(error, RuntimeError) else type(error).__name__
            logger.warning("%s; keeping the search snippets", reason)
            return pages
        for result in results.get("results") or []:
            if not isinstance(result, dict) or result.get("url") not in urls:
                continue
            text = result.get("text")
            if isinstance(text, str) and text.strip():
                pages[result["url"]] = result
        reasons = {
            error.get("url"): error.get("error") or ""
            for error in results.get("errors") or []
            if isinstance(error, dict)
        }
        for url in urls:
            if url not in pages:
                reason = str(reasons.get(url) or "no result").replace(api_key, "[REDACTED]")
                logger.warning("Fetch failed for %s (%s); keeping its snippet", url, reason)
        return pages
