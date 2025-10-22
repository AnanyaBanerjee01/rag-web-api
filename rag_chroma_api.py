
# rag_chroma_api.py
# -----------------------------
"""
Retrieval-Augmented Generation (RAG) API with Chroma DB + Async Web Scrolling + FastAPI.

Components:
- rag_chroma_api.py : serves as an API interface for RAG
- web_ingestor.py : async helper for fetching and parsing web content

Endpoints:
  GET  /ask?query=...         → Returns generated answer
  POST /refresh_web           → Fetches and ingests latest web content for a given query

  How to access your running RAG API

Open your browser and go to
👉 http://127.0.0.1:8000/docs

That’s the interactive Swagger UI — you’ll see endpoints like:

GET / → health check

GET /ask?query=your_question_here → ask your RAG system

POST /crawl → add web content to the vector DB

Example queries:

To ask:

http://127.0.0.1:8000/ask?query=What is Retrieval-Augmented Generation?


To test in Swagger UI:

Go to /ask

Click Try it out

Enter your query and click Execute

You’ll get a response in JSON format with the model’s generated answer that’s grounded in your web/contextual data.

Dependencies:
  pip install chromadb sentence-transformers transformers torch tqdm duckduckgo-search beautifulsoup4 aiohttp fastapi uvicorn
"""

import os
import asyncio
from typing import List, Dict, Optional
import numpy as np
import chromadb
from sentence_transformers import SentenceTransformer
from transformers import pipeline
from fastapi import FastAPI, Query
from pydantic import BaseModel
import aiohttp
from bs4 import BeautifulSoup

# Import the async web doc fetcher from web_ingestor.py
from web_ingestor import fetch_web_docs_async


app = FastAPI(title="RAG with Web Scrolling API", description="Retrieval-Augmented Generation using Chroma DB + async web search.")


class RAGChroma:
    def __init__(self,
                 collection_name: str = "rag_api",
                 persist_directory: str = "./chromadb_api",
                 embedding_model_name: str = "all-MiniLM-L6-v2",
                 generation_model: str = "google/flan-t5-base",
                 device: Optional[int] = None):
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name,
                                                               metadata={"created_by": "RAGChromaAPI"})

        print(f"Loading embedding model: {embedding_model_name} ..")
        self.embedder = SentenceTransformer(embedding_model_name)

        print(f"Loading generation model: {generation_model} ..")
        self.generator = pipeline("text2text-generation", model=generation_model, device=device)

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        emb = self.embedder.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        return emb.astype(np.float32)

    def ingest(self, docs: List[Dict], ids_field: str = "id", text_field: str = "text") -> None:
        ids = [str(d[ids_field]) for d in docs]
        texts = [d[text_field] for d in docs]
        metadatas = [{k: v for k, v in d.items() if k not in (ids_field, text_field)} for d in docs]

        embeddings = self._embed_texts(texts)
        self.collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings.tolist())
        try:
            self.client.persist()
        except Exception:
            pass

    def retrieve(self, query: str, k: int = 4):
        q_emb = self._embed_texts([query])[0].tolist()
        results = self.collection.query(query_embeddings=[q_emb], n_results=k,
                                        include=['documents', 'metadatas', 'distances'])
        hits = []
        if len(results.get('documents', [])):
            ids = results.get('ids', [[]])[0] if 'ids' in results else []
            docs = results['documents'][0]
            metas = results['metadatas'][0]
            dists = results['distances'][0]
            for i in range(len(docs)):
                hit_id = ids[i] if i < len(ids) else f"doc_{i}"
                hits.append({"id": hit_id, "document": docs[i], "metadata": metas[i], "distance": dists[i]})
        return hits

    def generate_answer(self, query: str, k: int = 4, max_length: int = 256, temperature: float = 0.0) -> str:
        hits = self.retrieve(query, k=k)
        context = "\n\n---\n\n".join([f"[Source id={h['id']}] {h['document']}" for h in hits])
        prompt = (
            "You are an assistant that answers user questions using the provided context. "
            "If the answer is not contained in the context, say you don't know.\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\n\nAnswer:"
        )
        out = self.generator(prompt, max_length=max_length, do_sample=(temperature > 0.0), temperature=temperature)
        return out[0]['generated_text'].strip()

    async def web_scroll_and_ingest_async(self, query: str, max_results: int = 5):
        docs = await fetch_web_docs_async(query, max_results=max_results)
        if docs:
            self.ingest(docs)
            return {"status": "success", "count": len(docs)}
        return {"status": "no_docs"}


# Instantiate global RAG object
rag = RAGChroma(collection_name="rag_api", persist_directory="./chromadb_api")


class WebRefreshRequest(BaseModel):
    query: str
    max_results: Optional[int] = 5


class CrawlRequest(BaseModel):
    urls: List[str]
    descriptions: Optional[List[str]] = None


@app.post("/refresh_web")
async def refresh_web(request: WebRefreshRequest):
    try:
        result = await rag.web_scroll_and_ingest_async(request.query, request.max_results)
        return {"message": f"Ingested {result.get('count', 0)} docs.", "status": result['status']}
    except Exception as e:
        return {"error": str(e), "message": "Failed to refresh web content"}


@app.post("/crawl")
async def crawl_urls(request: CrawlRequest):
    """
    Crawl specific URLs and add their content to the vector database.
    Accepts a list of URLs to crawl directly.
    """
    try:
        docs = []
        headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        }
        
        async with aiohttp.ClientSession(headers=headers) as session:
            for i, url in enumerate(request.urls):
                try:
                    print(f"Crawling URL: {url}")
                    async with session.get(url, timeout=15) as resp:
                        print(f"Response status: {resp.status}")
                        if resp.status == 200:
                            html = await resp.text()
                            soup = BeautifulSoup(html, 'html.parser')
                            
                            # Extract title
                            title_tag = soup.find('title')
                            title = title_tag.get_text().strip() if title_tag else f"Document {i+1}"
                            print(f"Title: {title}")
                            
                            # Remove script and style elements
                            for script in soup(["script", "style", "nav", "footer", "header"]):
                                script.decompose()
                            
                            # Extract main content with multiple strategies
                            content_text = ""
                            
                            # Strategy 1: Wikipedia specific - look for mw-parser-output
                            if "wikipedia.org" in url.lower():
                                wiki_content = soup.find('div', {'class': 'mw-parser-output'})
                                if wiki_content:
                                    # Get first few paragraphs from Wikipedia
                                    paragraphs = wiki_content.find_all('p')[:10]  # First 10 paragraphs
                                    content_text = ' '.join([p.get_text().strip() for p in paragraphs if p.get_text().strip()])
                                    print(f"Wikipedia strategy found {len(paragraphs)} paragraphs")
                            
                            # Strategy 2: General content selectors
                            if not content_text:
                                content_selectors = ['main', 'article', '.content', '.post-content', '.entry-content', '#content']
                                for selector in content_selectors:
                                    content_elem = soup.select_one(selector)
                                    if content_elem:
                                        content_text = ' '.join(p.get_text().strip() for p in content_elem.find_all(['p', 'h1', 'h2', 'h3', 'li']) if p.get_text().strip())
                                        print(f"Found content using selector: {selector}")
                                        break
                            
                            # Strategy 3: Fallback to all paragraphs
                            if not content_text:
                                all_paragraphs = soup.find_all('p')
                                content_text = ' '.join([p.get_text().strip() for p in all_paragraphs[:15] if p.get_text().strip()])
                                print(f"Fallback strategy found {len(all_paragraphs)} total paragraphs")
                            
                            # Clean up text
                            content_text = ' '.join(content_text.split())[:5000]  # Increased limit
                            print(f"Content length: {len(content_text)} characters")
                            
                            if content_text and len(content_text) > 50:  # Lowered threshold
                                description = request.descriptions[i] if request.descriptions and i < len(request.descriptions) else ""
                                full_text = f"{title}\n{description}\n{content_text}" if description else f"{title}\n{content_text}"
                                
                                docs.append({
                                    "id": url,
                                    "text": full_text,
                                    "source": url,
                                    "title": title
                                })
                                print(f"Successfully extracted content from {url}")
                            else:
                                print(f"Content too short or empty for {url}: '{content_text[:100]}...'")
                        else:
                            print(f"HTTP {resp.status} for {url}")
                except Exception as e:
                    print(f"Failed to crawl {url}: {str(e)}")
                    continue
        
        if docs:
            rag.ingest(docs)
            return {"message": f"Successfully crawled and ingested {len(docs)} documents.", "urls_processed": len(request.urls), "docs_ingested": len(docs)}
        else:
            return {"message": "No content could be extracted from the provided URLs.", "urls_processed": len(request.urls), "docs_ingested": 0, "debug": "Check server logs for detailed extraction info"}
            
    except Exception as e:
        return {"error": str(e), "message": "Failed to crawl URLs"}


@app.get("/")
def health_check():
    return {"status": "healthy", "message": "RAG API is running"}


@app.get("/ask")
def ask(query: str = Query(..., description="Your question to ask the RAG system")):
    try:
        answer = rag.generate_answer(query, k=5)
        return {"query": query, "answer": answer}
    except Exception as e:
        return {"error": str(e), "message": "Failed to generate answer"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
