import os
import re
from time import monotonic

from qdrant_client import QdrantClient
from rank_bm25 import BM25Okapi

from src.retrieval.embeddings import embedding_model


def qdrant_client():
    return QdrantClient(
        url=os.getenv("QDRANT_URL") or "http://localhost:6333",
        api_key=os.getenv("QDRANT_API_KEY"),
        timeout=7,
    )


def collection_name():
    return os.getenv("QDRANT_COLLECTION") or "agentrag_docs"


def tokens(text):
    return re.findall(r"\w+", text.lower())


def point_document(point):
    payload = point.payload or {}
    return {
        "id": point.id,
        "text": payload["text"],
        "source": payload.get("source", ""),
        "page": payload.get("page", 0),
    }


class HybridRetriever:
    def __init__(self, top_k=10, *, client=None, embedder=None):
        self.client = client if client is not None else qdrant_client()
        self.collection = collection_name()
        self.embedder = embedder
        self.top_k = top_k
        self._sparse_snapshot = None

    def _build_bm25(self):
        snapshot = self._sparse_snapshot
        if snapshot and monotonic() - snapshot[0] < 60:
            return snapshot[1:]

        points, offset = self.client.scroll(
            collection_name=self.collection, limit=1000, with_payload=True, with_vectors=False,
        )
        while offset is not None and len(points) < 10_000:
            batch, offset = self.client.scroll(
                collection_name=self.collection, limit=min(1000, 10_000 - len(points)),
                offset=offset, with_payload=True, with_vectors=False,
            )
            points.extend(batch)
        docs = [point_document(point) for point in points if tokens((point.payload or {}).get("text", ""))]
        index = BM25Okapi([tokens(doc["text"]) for doc in docs]) if docs else None
        self._sparse_snapshot = (monotonic(), docs, index)
        return docs, index

    def dense_search(self, query: str) -> list[dict]:
        model = self.embedder if self.embedder is not None else embedding_model()
        vector = next(iter(model.embed([query]))).tolist()
        results = self.client.query_points(
            collection_name=self.collection, query=vector, using="dense",
            limit=self.top_k, with_payload=True,
        ).points
        return [
            {**point_document(point), "score": point.score}
            for point in results if (point.payload or {}).get("text")
        ]

    def sparse_search(self, query: str) -> list[dict]:
        docs, index = self._build_bm25()
        if index is None:
            return []
        scores = index.get_scores(tokens(query))
        ranked = sorted(range(len(docs)), key=lambda idx: scores[idx], reverse=True)
        return [
            {**docs[idx], "score": float(scores[idx])}
            for idx in ranked[:self.top_k] if scores[idx] > 0
        ]

    def hybrid_search(self, query: str, alpha=0.7) -> list[dict]:
        scores = {}
        documents = {}
        for weight, results in ((alpha, self.dense_search(query)), (1 - alpha, self.sparse_search(query))):
            for rank, result in enumerate(results, 1):
                identifier = result["id"]
                documents.setdefault(identifier, result)
                scores[identifier] = scores.get(identifier, 0) + weight / (60 + rank)
        ranked = sorted(scores, key=scores.get, reverse=True)
        return [documents[identifier] for identifier in ranked[:self.top_k]]
