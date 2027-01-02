"""Read source-attributed web documents from Google results through SearchApi."""

import asyncio
import logging
import os
import re
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)
SEARCH_URL = "https://www.searchapi.io/api/v1/search"
USER_AGENT = "LEANN-SearchApi/0.1 (https://github.com/StarTrail-org/LEANN)"
ERRORS = {
    401: "invalid API key",
    402: "no credits left on the account",
    429: "rate limited",
}
# A Google page with no results is a 200 carrying exactly this text.
NO_RESULTS = "Google didn't return any results."
TIME_PERIODS = ("last_hour", "last_day", "last_week", "last_month", "last_year")
MAX_QUERY_CHARS = 2000
MAX_RESULTS = 10  # One Google page; SearchApi does not take a count.
# Google Resolve takes at most 25 redirect tokens per request.
RESOLVE_BATCH = 25
# Resolving redirects stops after this many seconds, or after this many
# rounds that resolved nothing new.
RESOLVE_BUDGET = 60.0
RESOLVE_IDLE_ROUNDS = 2
# Resolving stops this long before the overall deadline, keeping the rows.
RESOLVE_MARGIN = 1.0
_HEADER_SAFE = re.compile(r"[!-~]+")
_sleep = asyncio.sleep


def _redact(text: str, api_key: str) -> str:
    return text.replace(api_key, "[REDACTED]")[:200]


def _check(response: httpx.Response, what: str, api_key: str) -> dict[str, Any]:
    """Return the JSON body, raising with SearchApi's message for a failed call."""
    try:
        payload = response.json()
    except ValueError:
        payload = None
    if response.status_code != 200:
        error = payload.get("error") if isinstance(payload, dict) else None
        reason = str(error or ERRORS.get(response.status_code) or response.text)
        raise RuntimeError(
            f"SearchApi {what} failed (HTTP {response.status_code}): {_redact(reason, api_key)}"
        )
    if not isinstance(payload, dict):
        raise RuntimeError(f"SearchApi {what} returned an invalid response")
    return payload


def is_redirect(url: str) -> bool:
    """Tell whether Google served the result as an opaque google.com/goto redirect."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    return (host == "google.com" or host.endswith(".google.com")) and parts.path == "/goto"


class SearchApiReader:
    """Search Google through SearchApi for local LEANN ingestion.

    This reader sends the search query to SearchApi, with the API key from
    ``api_key`` or the ``SEARCHAPI_API_KEY`` environment variable. It does not
    load dotenv files. No location or language is sent, so results use
    SearchApi's US/English default. Each document holds one result's title,
    snippet, date and publisher; SearchApi does not fetch result pages.
    """

    def __init__(self, api_key: str | None = None, timeout: float = 150.0):
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        self.api_key = (api_key or os.environ.get("SEARCHAPI_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("A SearchApi API key is required (set SEARCHAPI_API_KEY)")
        if not _HEADER_SAFE.fullmatch(self.api_key):
            # httpx would quote the bad header value, key included, in its error.
            raise ValueError("SEARCHAPI_API_KEY contains spaces or non-ASCII characters")
        self.timeout = timeout

    async def read_web_data(
        self,
        query: str,
        max_results: int = 5,
        time_period: str | None = None,
        resolve_redirects: bool = True,
    ) -> list[dict[str, Any]]:
        """Return text/metadata documents for 1-10 Google results.

        Google serves part of its results as opaque ``google.com/goto`` links.
        With ``resolve_redirects`` on, those are swapped for the publisher URL
        through SearchApi's Google Resolve API, in batches, within the overall
        timeout and a 60 second cap. A link that is still unresolved keeps the
        redirect, with the publisher's host in ``metadata["domain"]``. A failed
        or timed-out resolve keeps every row. Search errors propagate; the
        reader does not retry. A page with no results returns an empty list.
        """
        if not query.strip():
            raise ValueError("A nonempty search query is required")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"The search query must be at most {MAX_QUERY_CHARS} characters")
        if not 1 <= max_results <= MAX_RESULTS:
            raise ValueError(f"max_results must be between 1 and {MAX_RESULTS}")
        if time_period is not None and time_period not in TIME_PERIODS:
            raise ValueError(f"time_period must be one of {', '.join(TIME_PERIODS)}")
        return await asyncio.wait_for(
            self._read(query, max_results, time_period, resolve_redirects), timeout=self.timeout
        )

    async def _read(
        self, query: str, max_results: int, time_period: str | None, resolve_redirects: bool
    ) -> list[dict[str, Any]]:
        deadline = asyncio.get_running_loop().time() + self.timeout
        headers = {"Authorization": f"Bearer {self.api_key}", "User-Agent": USER_AGENT}
        params = {"engine": "google", "q": query}
        if time_period:
            params["time_period"] = time_period
        async with httpx.AsyncClient(headers=headers, timeout=self.timeout) as client:
            response = await client.get(SEARCH_URL, params=params)
            search = _check(response, "search", self.api_key)
            error = search.get("error")
            if error == NO_RESULTS:
                return []
            if error:
                raise RuntimeError(f"SearchApi search failed: {_redact(str(error), self.api_key)}")
            rows = search.get("organic_results")
            if rows is None and search.get("search_metadata", {}).get("status") == "Success":
                return []  # A page with no organic results and no error text.
            if not isinstance(rows, list):
                raise RuntimeError("SearchApi search response is missing its organic results")
            selected: dict[str, dict[str, Any]] = {}
            for row in rows:
                link = row.get("link") if isinstance(row, dict) else None
                if isinstance(link, str) and link.startswith(("https://", "http://")):
                    selected.setdefault(link, row)
                if len(selected) >= max_results:
                    break
            resolved: dict[str, str] = {}
            pending = [
                (link, row["link_token"])
                for link, row in selected.items()
                if resolve_redirects
                and is_redirect(link)
                and isinstance(row.get("link_token"), str)
            ]
            if pending:
                budget = deadline - asyncio.get_running_loop().time() - RESOLVE_MARGIN
                resolved = await self._resolve(client, pending, self.api_key, budget)
        documents = []
        for link, row in selected.items():
            snippet = row.get("snippet")
            snippet = snippet.strip() if isinstance(snippet, str) else ""
            if not snippet:
                continue
            url = resolved.get(link, link)
            metadata: dict[str, Any] = {
                "url": url,
                "title": row.get("title") or url,
                "source": "searchapi",
            }
            for field in ("domain", "date"):
                value = row.get(field)
                if isinstance(value, str) and value.strip():
                    metadata[field] = value.strip()
            if is_redirect(url):
                metadata["url_is_redirect"] = True
            documents.append({"text": snippet, "metadata": metadata})
        return documents

    @staticmethod
    async def _resolve(
        client: httpx.AsyncClient, pending: list[tuple[str, str]], api_key: str, budget: float
    ) -> dict[str, str]:
        """Swap redirect tokens for publisher URLs; whatever stays unresolved keeps its link."""
        resolved: dict[str, str] = {}
        loop = asyncio.get_running_loop()
        stop_at = loop.time() + min(budget, RESOLVE_BUDGET)
        if stop_at - loop.time() < 1.0:
            logger.warning("No time left to resolve redirects; keeping the Google links")
            return resolved
        tokens = {str(index): item for index, item in enumerate(pending)}
        idle_rounds = 0
        while tokens and idle_rounds < RESOLVE_IDLE_ROUNDS:
            batch_ids = list(tokens)[:RESOLVE_BATCH]
            body = {"results": [{"link_token": tokens[i][1], "id": i} for i in batch_ids]}
            try:
                response = await asyncio.wait_for(
                    client.post(
                        SEARCH_URL,
                        params={"engine": "google_resolve"},
                        json=body,
                        timeout=stop_at - loop.time(),
                    ),
                    timeout=stop_at - loop.time(),
                )
                answer = _check(response, "resolve", api_key)
            except asyncio.TimeoutError:
                logger.warning("SearchApi resolve timed out; keeping the Google links")
                return resolved
            except (httpx.HTTPError, RuntimeError) as error:
                # httpx errors can quote the request; log the type, not the text.
                reason = str(error) if isinstance(error, RuntimeError) else type(error).__name__
                logger.warning("%s; keeping the Google links", reason)
                return resolved
            found = 0
            for result in answer.get("results") or []:
                if not isinstance(result, dict) or str(result.get("id")) not in tokens:
                    continue
                item_id = str(result["id"])
                link = result.get("link")
                if result.get("link_token") is None:
                    if isinstance(link, str) and link.startswith(("https://", "http://")):
                        resolved[tokens[item_id][0]] = link
                        found += 1
                    del tokens[item_id]
                elif result.get("error"):
                    del tokens[item_id]  # This redirect will never resolve.
            idle_rounds = 0 if found else idle_rounds + 1
            if not tokens or idle_rounds >= RESOLVE_IDLE_ROUNDS:
                break
            retry_after = answer.get("retry_after")
            wait = float(retry_after) if isinstance(retry_after, (int, float)) else 5.0
            if loop.time() + wait + 1.0 > stop_at:
                break
            await _sleep(wait)
        if tokens:
            logger.warning(
                "%d redirects stayed unresolved; keeping their Google links", len(tokens)
            )
        return resolved
