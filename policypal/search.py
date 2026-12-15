"""Steps 2 and 3 of RAG: store the chunks, then find the right ones.

Indexing (done once):   chunk -> two kinds of embeddings -> Qdrant
Searching (every time): question -> hybrid search -> rerank -> top 5

* Dense embeddings find chunks with the same MEANING
  ("Can I go home for a festival?" matches "floating holidays").
* Sparse (BM25) embeddings find chunks with the same exact WORDS
  ("I-140", "Dhanasar", "P1 ticket").
* Qdrant merges both result lists (Reciprocal Rank Fusion).
* A reranker model then reads each question-chunk pair and re-sorts
  them, so the best chunk ends up first.

Everything here runs on your own laptop for free. Qdrant runs in
"local mode", which is just a folder (data/qdrant), so no Docker or
server is needed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

from qdrant_client import QdrantClient, models

from . import config
from .parsing import Chunk

DENSE = "dense"
SPARSE = "sparse"


# ---------------------------------------------------------------- models
class Embedder(Protocol):
    """Anything that can turn text into vectors. The real one uses
    fastembed; the tests use a tiny fake one."""

    dense_size: int

    def dense_docs(self, texts: list[str]) -> list[list[float]]: ...
    def dense_query(self, text: str) -> list[float]: ...
    def sparse_docs(self, texts: list[str]) -> list[models.SparseVector]: ...
    def sparse_query(self, text: str) -> models.SparseVector: ...
    def rerank(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedder:
    """Free local models from fastembed. They download once (about
    200 MB in total) into a cache folder the first time they are used."""

    def __init__(self) -> None:
        from fastembed import SparseTextEmbedding, TextEmbedding
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._dense = TextEmbedding(config.DENSE_MODEL)
        self._sparse = SparseTextEmbedding(config.SPARSE_MODEL)
        self._reranker = TextCrossEncoder(config.RERANK_MODEL)
        self.dense_size = len(next(iter(self._dense.embed(["size check"]))))

    def dense_docs(self, texts):
        return [v.tolist() for v in self._dense.embed(texts)]

    def dense_query(self, text):
        return next(iter(self._dense.query_embed(text))).tolist()

    @staticmethod
    def _to_sparse(emb) -> models.SparseVector:
        return models.SparseVector(indices=emb.indices.tolist(), values=emb.values.tolist())

    def sparse_docs(self, texts):
        return [self._to_sparse(e) for e in self._sparse.embed(texts)]

    def sparse_query(self, text):
        return self._to_sparse(next(iter(self._sparse.query_embed(text))))

    def rerank(self, query, texts):
        return [float(s) for s in self._reranker.rerank(query, texts)]


# ---------------------------------------------------------------- results
@dataclass
class Hit:
    chunk_id: str
    policy_id: str
    policy_title: str
    section: str
    section_title: str
    clauses: list[str]
    page: int
    file_name: str
    text: str
    fusion_score: float = 0.0
    rerank_score: float = 0.0

    @property
    def label(self) -> str:
        return f"{self.policy_id}, Section {self.section} ({self.section_title})"


@dataclass
class SearchResult:
    query: str
    hits: list[Hit]
    seconds: float


# ---------------------------------------------------------------- index
class PolicyIndex:
    def __init__(self, embedder: Embedder, client: QdrantClient | None = None,
                 collection: str = config.COLLECTION) -> None:
        self.embedder = embedder
        self.collection = collection
        if client is None:
            config.QDRANT_PATH.mkdir(parents=True, exist_ok=True)
            client = QdrantClient(path=str(config.QDRANT_PATH))
        self.client = client

    # -------- build
    def rebuild(self, chunks: list[Chunk]) -> int:
        """Delete the old index and build a fresh one from the chunks."""
        if not chunks:
            raise ValueError("No chunks to index.")
        if self.client.collection_exists(self.collection):
            self.client.delete_collection(self.collection)
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={DENSE: models.VectorParams(
                size=self.embedder.dense_size, distance=models.Distance.COSINE)},
            # IDF tells BM25 which words are rare (and so more important).
            sparse_vectors_config={SPARSE: models.SparseVectorParams(
                modifier=models.Modifier.IDF)},
        )
        texts = [c.text_for_search for c in chunks]
        dense = self.embedder.dense_docs(texts)
        sparse = self.embedder.sparse_docs(texts)
        points = []
        for i, (chunk, d, s) in enumerate(zip(chunks, dense, sparse)):
            points.append(models.PointStruct(
                id=i,
                vector={DENSE: d, SPARSE: s},
                payload={
                    "chunk_id": chunk.chunk_id,
                    "policy_id": chunk.policy_id,
                    "policy_title": chunk.policy_title,
                    "section": chunk.section,
                    "section_title": chunk.section_title,
                    "clauses": chunk.clauses,
                    "page": chunk.page,
                    "file_name": chunk.file_name,
                    "text": chunk.text,
                    "search_text": chunk.text_for_search,
                },
            ))
        self.client.upsert(collection_name=self.collection, points=points)
        return len(points)

    def is_ready(self) -> bool:
        return (self.client.collection_exists(self.collection)
                and self.client.count(self.collection).count > 0)

    def count(self) -> int:
        return self.client.count(self.collection).count if self.client.collection_exists(self.collection) else 0

    # -------- search
    def search(self, query: str, allowed_policies: list[str] | None = None,
               candidates: int = config.CANDIDATES, top_k: int = config.TOP_K) -> SearchResult:
        """Hybrid search + rerank. `allowed_policies` limits the search to
        the policies the user's role may see (None or ["*"] = all)."""
        start = time.perf_counter()
        query_filter = None
        if allowed_policies and "*" not in allowed_policies:
            query_filter = models.Filter(must=[models.FieldCondition(
                key="policy_id", match=models.MatchAny(any=list(allowed_policies)))])

        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(query=self.embedder.dense_query(query), using=DENSE,
                                limit=candidates, filter=query_filter),
                models.Prefetch(query=self.embedder.sparse_query(query), using=SPARSE,
                                limit=candidates, filter=query_filter),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=candidates,
            with_payload=True,
        )
        hits = []
        search_texts = []
        for point in response.points:
            p = point.payload
            search_texts.append(p["search_text"])
            hits.append(Hit(
                chunk_id=p["chunk_id"], policy_id=p["policy_id"],
                policy_title=p["policy_title"], section=p["section"],
                section_title=p["section_title"], clauses=p["clauses"],
                page=p["page"], file_name=p["file_name"], text=p["text"],
                fusion_score=float(point.score),
            ))
        if hits:
            scores = self.embedder.rerank(query, search_texts)
            for hit, score in zip(hits, scores):
                hit.rerank_score = score
            hits.sort(key=lambda h: h.rerank_score, reverse=True)
        return SearchResult(query=query, hits=hits[:top_k],
                            seconds=time.perf_counter() - start)

    def close(self) -> None:
        self.client.close()
