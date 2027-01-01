from __future__ import annotations

import json
import logging
import os
from typing import Any

import requests

logger = logging.getLogger(__name__)

SUPPORTED_WEB_SEARCH_PROVIDERS = ("serper", "keenable")
DEFAULT_WEB_SEARCH_PROVIDER = "serper"

_SERPER_SEARCH_URL = "https://google.serper.dev/search"
_KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"
_KEENABLE_MAX_RESULTS = 50
_PROVIDER_ENV_VARS = {
    "serper": "SERPER_API_KEY",
    "keenable": "KEENABLE_API_KEY",
}
_PROVIDER_DISPLAY_NAMES = {
    "serper": "Serper",
    "keenable": "Keenable",
}


def resolve_web_search_provider(provider: str | None = None) -> str:
    """Resolve and validate the web search provider name."""
    raw = provider if provider is not None else os.getenv("LEANN_WEB_SEARCH_PROVIDER")
    if raw is None or (provider is None and isinstance(raw, str) and not raw.strip()):
        return DEFAULT_WEB_SEARCH_PROVIDER
    if not isinstance(raw, str):
        supported = ", ".join(SUPPORTED_WEB_SEARCH_PROVIDERS)
        raise ValueError(
            f"Unsupported web search provider {raw!r}. Supported providers: {supported}"
        )
    normalized = raw.strip().lower()
    if normalized not in SUPPORTED_WEB_SEARCH_PROVIDERS:
        supported = ", ".join(SUPPORTED_WEB_SEARCH_PROVIDERS)
        raise ValueError(
            f"Unsupported web search provider {raw!r}. Supported providers: {supported}"
        )
    return normalized


class WebSearcher:
    """Helper class for performing web searches via Serper or Keenable API."""

    def __init__(
        self,
        api_key: str | None = None,
        jina_api_key: str | None = None,
        provider: str | None = None,
    ):
        self.provider = resolve_web_search_provider(provider)
        self.api_key_env_var = _PROVIDER_ENV_VARS[self.provider]
        self.provider_display_name = _PROVIDER_DISPLAY_NAMES[self.provider]
        self.api_key = (
            (api_key or "").strip() or (os.getenv(self.api_key_env_var) or "").strip()
        ) or None
        self.jina_api_key = (
            (jina_api_key or "").strip() or (os.getenv("JINA_API_KEY") or "").strip()
        ) or None
        if not self.api_key:
            logger.warning(f"No {self.api_key_env_var} found. Web search will not be available.")

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        if not self.api_key:
            return [
                {
                    "title": "Error",
                    "link": "",
                    "snippet": f"Missing {self.api_key_env_var} env var",
                }
            ]

        if top_k <= 0:
            return []

        if self.provider == "keenable":
            limit = min(top_k, _KEENABLE_MAX_RESULTS)
            url = _KEENABLE_SEARCH_URL
            payload = json.dumps({"query": query, "max_results": limit})
            headers = {"X-API-Key": self.api_key, "Content-Type": "application/json"}
        else:
            limit = top_k
            url = _SERPER_SEARCH_URL
            payload = json.dumps({"q": query, "num": limit})
            headers = {"X-API-KEY": self.api_key, "Content-Type": "application/json"}

        try:
            response = requests.request("POST", url, headers=headers, data=payload, timeout=8)
            response.raise_for_status()
            data = response.json()
            return self._parse_search_results(data, limit)
        except Exception as e:
            err_msg = str(e)
            if self.api_key:
                err_msg = err_msg.replace(self.api_key, "[REDACTED]")
            logger.error(f"Web search failed: {err_msg}")
            return [{"title": "Error", "link": "", "snippet": f"Web search failed: {err_msg}"}]

    def _parse_search_results(self, data: Any, limit: int) -> list[dict[str, Any]]:
        if not isinstance(data, dict) or limit == 0:
            return []

        if self.provider == "keenable":
            raw_items = data.get("results")
            link_key = "url"
        else:
            raw_items = data.get("organic")
            link_key = "link"

        if not isinstance(raw_items, list):
            return []

        results: list[dict[str, Any]] = []
        for item in raw_items[:limit]:
            if not isinstance(item, dict):
                continue
            results.append(
                {
                    "title": item.get("title") or "",
                    "link": item.get(link_key) or "",
                    "snippet": item.get("snippet") or "",
                }
            )
        return results

    def get_page_content(self, url: str) -> str:
        """Fetch page content using Jina AI Reader (https://jina.ai/reader)."""
        jina_url = f"https://r.jina.ai/{url}"

        headers = {"X-Return-Format": "markdown"}
        if self.jina_api_key:
            headers["Authorization"] = f"Bearer {self.jina_api_key}"

        try:
            logger.info(f"Fetching content from: {url}")
            response = requests.get(jina_url, headers=headers, timeout=(5, 30))
            response.raise_for_status()
            return response.text
        except Exception as e:
            err_msg = str(e)
            if self.jina_api_key:
                err_msg = err_msg.replace(self.jina_api_key, "[REDACTED]")
            logger.error(f"Failed to fetch content from {url}: {err_msg}")
            return f"Error fetching content: {err_msg}"
