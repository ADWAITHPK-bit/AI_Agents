import os
from collections import Counter
from urllib.parse import urlsplit, urlunsplit

from ddgs import DDGS
from langchain_core.tools import tool

from utils.source_urls import public_source


@tool
def web_search(query: str) -> str:
    """Find relevant sources. Include distinctive names, phrases, dates or a target site."""
    try:
        query = query.strip()
        if not query:
            return "No web search results: query was empty."
        limit = min(10, max(1, int(os.getenv("WEB_SEARCH_MAX_RESULTS", "5"))))
        results = DDGS(timeout=10).text(query[:500], max_results=limit * 2)
        unique = []
        seen = set()
        hosts = Counter()
        for item in results:
            url = public_source(item.get("href"))
            if not url:
                continue
            parts = urlsplit(url)
            key = urlunsplit((parts.scheme, parts.netloc.lower(), parts.path.rstrip("/"), parts.query, ""))
            if key in seen:
                continue
            seen.add(key)
            host = parts.hostname.removeprefix("www.")
            priority = hosts[host]
            hosts[host] += 1
            unique.append((priority, url, item))
        blocks = []
        for _, url, item in sorted(unique, key=lambda entry: entry[0])[:limit]:
            blocks.append(f"Title: {str(item.get('title', ''))[:200]}\nURL: {url}\n"
                          f"Description: {str(item.get('body', ''))[:350]}")
        return "\n\n".join(blocks) or "No web search results found."
    except Exception as error:
        return f"Web search failed: {type(error).__name__}"
