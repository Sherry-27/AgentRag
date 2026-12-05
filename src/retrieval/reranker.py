import logging
import os

import httpx

logger = logging.getLogger(__name__)


class JinaReranker:
    def __init__(self, top_n=5):
        self.api_key = os.getenv("JINA_API_KEY")
        self.top_n = top_n
        self.url = "https://api.jina.ai/v1/rerank"

    def rerank(self, query: str, documents: list[dict]) -> list[dict]:
        if not documents or not self.api_key:
            return documents[:self.top_n]

        try:
            response = httpx.post(
                self.url, headers={"Authorization": f"Bearer {self.api_key}"},
                json={
                    "model": "jina-reranker-v2-base-multilingual",
                    "query": query,
                    "documents": [doc["text"][:2000] for doc in documents],
                    "top_n": min(self.top_n, len(documents)),
                },
                timeout=5,
            )
            response.raise_for_status()
            reranked = [
                {**documents[item["index"]], "rerank_score": item["relevance_score"]}
                for item in response.json()["results"]
                if type(item["index"]) is int and 0 <= item["index"] < len(documents)
            ]
            return reranked[:self.top_n] or documents[:self.top_n]
        except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Reranker unavailable (%s)", type(exc).__name__)
            return documents[:self.top_n]
