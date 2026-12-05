import json
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from qdrant_client.models import Distance, PointStruct, VectorParams
from qdrant_client.http.exceptions import UnexpectedResponse

from src.retrieval.embeddings import embedding_model
from src.retrieval.hybrid import collection_name, qdrant_client


class QdrantEmbedder:
    def __init__(self):
        self.client = qdrant_client()
        self.collection = collection_name()

    def create_collection(self):
        if self.client.collection_exists(self.collection):
            return
        try:
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={"dense": VectorParams(size=384, distance=Distance.COSINE)},
            )
        except UnexpectedResponse as exc:
            if exc.status_code != 409 or not self.client.collection_exists(self.collection):
                raise

    def embed_and_upload(self, chunks: list[Document]):
        if not chunks:
            return
        vectors = embedding_model().embed(chunk.page_content for chunk in chunks)
        points = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            payload = {
                "text": chunk.page_content,
                "source": chunk.metadata.get("source", ""),
                "page": chunk.metadata.get("page", 0),
                "chunk_id": chunk.metadata.get("chunk_id", index),
            }
            identifier = uuid5(NAMESPACE_URL, json.dumps(payload, sort_keys=True))
            points.append(PointStruct(id=str(identifier), vector={"dense": vector.tolist()}, payload=payload))

        for index in range(0, len(points), 100):
            self.client.upsert(collection_name=self.collection, points=points[index:index + 100], wait=True)
