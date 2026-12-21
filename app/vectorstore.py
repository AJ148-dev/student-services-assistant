"""ChromaDB persisted to disk + sentence-transformers embeddings."""
from __future__ import annotations

import hashlib
import math
import re
from functools import lru_cache

import chromadb

from app import config

COLLECTION = "university_docs"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder. Only for MOCK_EMBED tests."""
    dim = 512

    def encode(self, texts, **_):
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in re.findall(r"[a-z0-9]+", t.lower()):
                v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


@lru_cache(maxsize=1)
def embedder():
    if config.MOCK_EMBED:
        return HashEmbedder()
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL)


def embed_docs(texts: list[str]) -> list[list[float]]:
    e = embedder()
    if isinstance(e, HashEmbedder):
        return e.encode(texts)
    return e.encode(texts, normalize_embeddings=True).tolist()


def embed_query(q: str) -> list[float]:
    e = embedder()
    if isinstance(e, HashEmbedder):
        return e.encode([q])[0]
    prefix = BGE_QUERY_PREFIX if "bge" in config.EMBED_MODEL.lower() else ""
    return e.encode([prefix + q], normalize_embeddings=True).tolist()[0]


@lru_cache(maxsize=1)
def collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    return client.get_or_create_collection(COLLECTION, metadata={"hnsw:space": "cosine"})


def upsert_chunks(doc_id: str, chunks: list[dict]) -> int:
    col = collection()
    col.delete(where={"doc_id": doc_id})
    if not chunks:
        return 0
    ids = [f"{doc_id}::{i}" for i in range(len(chunks))]
    metas = [{"doc_id": doc_id, "section": c.get("section") or "", "heading": c.get("heading") or "",
              "page": c.get("page") or 0, "chunk_index": i} for i, c in enumerate(chunks)]
    col.add(ids=ids, documents=[c["text"] for c in chunks], metadatas=metas,
            embeddings=embed_docs([c["embed_text"] for c in chunks]))
    return len(chunks)


def search(query: str, k: int) -> list[dict]:
    col = collection()
    n = col.count()
    if n == 0:
        return []
    r = col.query(query_embeddings=[embed_query(query)], n_results=min(k, n))
    out = []
    for cid, text, meta, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0]):
        out.append({"chunk_id": cid, "text": text, **meta, "score": round(1 - dist, 4)})
    return out
