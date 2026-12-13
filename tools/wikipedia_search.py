import requests
from langchain_core.tools import tool

from tools.webpage_reader import extract_html


API_URL = "https://en.wikipedia.org/w/api.php"


def _query(params):
    response = requests.get(API_URL, params={**params, "format": "json"},
                            headers={"User-Agent": "GAIA-LangGraph-Agent/1.0"}, timeout=15)
    response.raise_for_status()
    return response.json()


@tool
def wikipedia_search(query: str = "", article_title: str = "", section: str = "",
                     revision_id: int | None = None) -> str:
    """Search article titles, or read a named article/section. Use a known revision ID for a historical version."""
    try:
        if article_title or revision_id is not None:
            if revision_id is not None and revision_id < 1:
                return "Wikipedia search failed: Invalid revision ID."
            if revision_id is not None:
                target = {"oldid": revision_id}
            else:
                target = {"page": article_title}
            params = {"action": "parse", "prop": "text|sections|revid|displaytitle",
                      "redirects": 1, **target}
            data = _query(params)
            if "error" in data:
                return "Wikipedia search failed: Article or revision unavailable."
            article = data.get("parse", {})
            sections = article.get("sections", [])
            if section:
                match = None
                section_name = section.casefold()
                for item in sections:
                    if section_name in item["line"].casefold():
                        match = item
                        break
                if match is None:
                    available = ", ".join(extract_html(item["line"]) for item in sections)
                    return f"No Wikipedia results for that section. Available sections: {available[:1000]}"
                selected = _query({**params, "section": match["index"]})
                article = selected.get("parse", {})
                if not article:
                    return "Wikipedia search failed: Section unavailable."
            markup = article.get("text", {}).get("*", "")
            revision = article.get("revid", revision_id)
            if revision:
                source = f"https://en.wikipedia.org/w/index.php?oldid={revision}"
            elif "pageid" in article:
                source = f"https://en.wikipedia.org/?curid={article['pageid']}"
            else:
                source = "https://en.wikipedia.org/"
            available = ", ".join(extract_html(item["line"]) for item in sections)
            return (f"Title: {article.get('title', article_title)}\nURL: {source}\n"
                    f"Sections: {available[:850]}\nContent:\n{extract_html(markup)[:6000]}")

        if not query.strip():
            return "No Wikipedia results found."
        data = _query({"action": "query", "generator": "search", "gsrsearch": query[:500],
                       "gsrlimit": 3, "prop": "extracts|info", "inprop": "url",
                       "explaintext": 1, "exchars": 800, "exlimit": 3})
        if "error" in data:
            return "Wikipedia search failed: API error."
        pages = data.get("query", {}).get("pages", {})
        blocks = []
        for page in pages.values():
            url = page.get("fullurl") or f"https://en.wikipedia.org/?curid={page.get('pageid', '')}"
            blocks.append(f"Title: {page.get('title', '')}\nURL: {url}\nContent: {page.get('extract', '')}")
        return "\n\n".join(blocks) or "No Wikipedia results found."
    except Exception as error:
        return f"Wikipedia search failed: {type(error).__name__}"
