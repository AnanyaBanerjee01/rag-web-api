# -----------------------------
# web_ingestor.py
# -----------------------------
"""
Async helper for fetching web documents for RAG.
Uses DuckDuckGo for search and aiohttp for concurrent fetches.
"""

import asyncio
import aiohttp
from duckduckgo_search import DDGS
from bs4 import BeautifulSoup


async def fetch_page(session, url):
    try:
        async with session.get(url, timeout=8) as resp:
            if resp.status == 200:
                html = await resp.text()
                soup = BeautifulSoup(html, 'html.parser')
                text = ' '.join(p.get_text() for p in soup.find_all('p'))
                return ' '.join(text.split())[:3000]
    except Exception:
        return None


async def fetch_web_docs_async(query: str, max_results: int = 5):
    ddgs = DDGS()
    results = ddgs.text(query, max_results=max_results)

    urls = []
    docs = []
    for res in results:
        url = res.get('href') or res.get('link')
        title = res.get('title') or ''
        if url:
            urls.append((title, url))

    async with aiohttp.ClientSession() as session:
        tasks = [fetch_page(session, u) for _, u in urls]
        texts = await asyncio.gather(*tasks)

    for (title, url), text in zip(urls, texts):
        if text and len(text) > 200:
            docs.append({"id": url, "text": f"{title}\n{text}", "source": url})

    return docs