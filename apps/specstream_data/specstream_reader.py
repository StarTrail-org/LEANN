"""Read source-attributed web documents using the SpecStream search and extract API."""

import asyncio
import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)
API_URL = "https://api.specstream.ai/v1"
USER_AGENT = "LEANN-SpecStream/0.1 (https://github.com/StarTrail-org/LEANN)"
ERRORS = {401: "invalid API key", 402: "out of credits", 429: "rate limited"}
SPEEDS = ("fast", "default")


def _check(response: httpx.Response, what: str) -> dict[str, Any]:
    """Return the ``data`` envelope, raising with SpecStream's message for a failed call."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if response.status_code != 200:
        error = payload.get("error") if isinstance(payload, dict) else None
        message = error.get("message") if isinstance(error, dict) else None
        reason = message or ERRORS.get(response.status_code) or response.text[:200]
        raise RuntimeError(f"SpecStream {what} failed (HTTP {response.status_code}): {reason}")
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, dict):
        raise RuntimeError(f"SpecStream {what} returned an invalid response")
    return data


class SpecStreamReader:
    """Search the web and optionally extract result pages for local LEANN ingestion.

    This reader sends the search query and selected URLs to a remote service,
    with the API key from ``api_key`` or the ``SPECSTREAM_API_KEY`` environment
    variable. It does not load dotenv files.
    """

    def __init__(self, api_key: str | None = None, timeout: float = 90.0, speed: str = "fast"):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if speed not in SPEEDS:
            raise ValueError(f"speed must be one of {', '.join(SPEEDS)}")
        self.api_key = (api_key or os.environ.get("SPECSTREAM_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("A SpecStream API key is required (set SPECSTREAM_API_KEY)")
        self.timeout = timeout
        self.speed = speed

    async def read_web_data(
        self, query: str, max_results: int = 5, extract: bool = False
    ) -> list[dict[str, Any]]:
        """Return text/metadata documents for 1-20 search results.

        With extract enabled, the selected URLs are extracted to Markdown in one
        request. A page that is not extracted, or a failed extract request,
        keeps its search snippet and emits a warning. Search and transport
        failures of the search itself propagate; the reader does not retry. The timeout bounds the entire operation.
        """
        if not query.strip():
            raise ValueError("A nonempty search query is required")
        if not 1 <= max_results <= 20:
            raise ValueError("max_results must be between 1 and 20")
        return await asyncio.wait_for(self._read(query, max_results, extract), timeout=self.timeout)

    async def _read(self, query: str, max_results: int, extract: bool) -> list[dict[str, Any]]:
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT}
        async with httpx.AsyncClient(headers=headers, timeout=self.timeout) as client:
            body = {"q": query, "num": max_results, "speed": self.speed}
            search = _check(await client.post(f"{API_URL}/web-search", json=body), "search")
            sources = search.get("sources")
            if not isinstance(sources, list):
                raise RuntimeError("SpecStream search response is missing its sources list")
            selected: dict[str, dict[str, Any]] = {}
            for source in sources:
                if isinstance(source, dict) and source.get("url"):
                    selected.setdefault(source["url"], source)
                if len(selected) >= max_results:
                    break
            pages: dict[str, dict[str, Any]] = {}
            if extract and selected:
                pages = await self._extract(client, list(selected))
        documents = []
        for url, source in selected.items():
            page = pages.get(url, {})
            snippet = (source.get("snippet") or "").strip()
            snippet = snippet or " ".join(source.get("highlights") or []).strip()
            text = (page.get("text") or "").strip() or snippet
            if text:
                title = page.get("title") or source.get("title") or url
                documents.append(
                    {"text": text, "metadata": {"url": url, "title": title, "source": "specstream"}}
                )
        return documents

    @staticmethod
    async def _extract(client: httpx.AsyncClient, urls: list[str]) -> dict[str, dict[str, Any]]:
        """Extract the URLs in one request; pages that fail are logged and left out."""
        pages: dict[str, dict[str, Any]] = {}
        reasons: dict[str, str] = {}
        try:
            body = {"urls": urls, "format": "markdown"}
            results = _check(await client.post(f"{API_URL}/extract", json=body), "extract")
        except (httpx.HTTPError, RuntimeError) as error:
            logger.warning("%s; keeping the search snippets", error)
            return pages
        for result in results.get("results") or []:
            if not isinstance(result, dict) or result.get("url") not in urls:
                continue
            if result.get("status") == "ok" and (result.get("text") or "").strip():
                pages[result["url"]] = result
            else:
                reasons[result["url"]] = result.get("reason") or result.get("status") or ""
        for url in urls:
            if url not in pages:
                reason = reasons.get(url) or "no result"
                logger.warning("Extract failed for %s (%s); keeping its snippet", url, reason)
        return pages
