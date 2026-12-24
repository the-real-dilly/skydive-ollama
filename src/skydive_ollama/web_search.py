"""Zero-key background web search via DuckDuckGo HTML for STRATOS."""

from __future__ import annotations

import html
import logging
import re
from urllib.parse import parse_qs, unquote, urlparse

import httpx

logger = logging.getLogger(__name__)

_RESULT_RE = re.compile(
    r'<a[^>]+class="result__a"[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
    re.DOTALL | re.IGNORECASE,
)
_SNIPPET_RE = re.compile(
    r'<a[^>]+class="result__snippet"[^>]*>(.*?)</a>|<div[^>]+class="result__snippet"[^>]*>(.*?)</div>',
    re.DOTALL | re.IGNORECASE,
)


def _strip_tags(raw: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", raw)).split()).strip()


def _unwrap_ddg_url(href: str) -> str:
    if "uddg=" in href:
        qs = parse_qs(urlparse(href).query)
        if qs.get("uddg"):
            return unquote(qs["uddg"][0])
    return href


def parse_ddg_html(body: str, max_results: int = 5) -> list[dict[str, str]]:
    """Extract clean (title, url, snippet) results from DuckDuckGo HTML."""
    titles = _RESULT_RE.findall(body)
    snippets = [_strip_tags(a or b) for a, b in _SNIPPET_RE.findall(body)]
    results: list[dict[str, str]] = []
    for i, (href, raw_title) in enumerate(titles[:max_results]):
        title = _strip_tags(raw_title)
        url = _unwrap_ddg_url(html.unescape(href))
        snippet = snippets[i] if i < len(snippets) else ""
        if title:
            results.append({"title": title, "url": url, "snippet": snippet})
    return results


def search_web(
    query: str,
    max_results: int = 5,
    timeout_s: float = 10.0,
    transport: httpx.BaseTransport | None = None,
) -> list[dict[str, str]]:
    """Search the web in the background without opening a browser."""
    cleaned = query.strip()
    if not cleaned:
        return []
    with httpx.Client(
        timeout=timeout_s,
        follow_redirects=True,
        transport=transport,
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) STRATOS/0.6"},
    ) as client:
        resp = client.post("https://html.duckduckgo.com/html/", data={"q": cleaned})
        resp.raise_for_status()
        return parse_ddg_html(resp.text, max_results=max_results)


def format_search_results(query: str, results: list[dict[str, str]]) -> str:
    if not results:
        return f'No web search results found for "{query}".'
    lines = [f'Web search results for "{query}":']
    for idx, r in enumerate(results, start=1):
        line = f"{idx}. {r['title']} — {r['url']}"
        if r.get("snippet"):
            line += f"\n   {r['snippet'][:220]}"
        lines.append(line)
    return "\n".join(lines)
