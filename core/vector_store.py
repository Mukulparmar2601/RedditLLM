from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, PointStruct,
    Filter, FieldCondition, MatchValue, Range,
    PayloadSchemaType, OptimizersConfigDiff
)
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Optional
import uuid
from loguru import logger

class VectorStore:
    def __init__(
        self, qdrant_url=":memory:", api_key=None,
        collection_name="reddit_knowledge",
        embedding_model_name="all-MiniLM-L6-v2", vector_size=384
    ):
        if qdrant_url == ":memory:":
            self.client = QdrantClient(location=":memory:")
        else:
            self.client = QdrantClient(url=qdrant_url, api_key=api_key)

        self.collection_name = collection_name
        self.vector_size = vector_size
        self.embedding_model = SentenceTransformer(embedding_model_name)
        self._ensure_collection()
        logger.info("VectorStore ready (embedding dim={})", vector_size)

    def _ensure_collection(self):
        """Create collection with cosine distance + payload indexes."""
        collections = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
                optimizers_config=OptimizersConfigDiff(indexing_threshold=20000)
            )
            # Payload indexes 
            self.client.create_payload_index(
                self.collection_name, "subreddit", PayloadSchemaType.KEYWORD)
            self.client.create_payload_index(
                self.collection_name, "score", PayloadSchemaType.INTEGER)

    def add_documents(self, documents: List[Dict]) -> int:
        """Embed and store documents. Batch encoding = 10x faster."""
        if not documents:
            return 0

        texts = [doc['text'] for doc in documents]
        logger.info("Generating embeddings for {} documents...", len(texts))
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True, batch_size=64)

        points = [
            PointStruct(
                id=str(uuid.uuid4()),
                vector=emb.tolist(),
                payload={"text": doc['text'], **doc['metadata']}
            )
            for doc, emb in zip(documents, embeddings)
        ]

        # Upsert in batches of 200 
        for i in range(0, len(points), 200):
            self.client.upsert(self.collection_name, points[i:i+200])

        logger.info("Added {} documents to Qdrant", len(points))
        return len(points)

    def search(self, query: str, top_k: int = 50,
               min_score: Optional[int] = None,
               subreddit_filter: Optional[str] = None) -> List[Dict]:
        """Semantic search with optional metadata filters."""
        query_vector = self.embedding_model.encode(query).tolist()

        conditions = []
        if min_score:
            conditions.append(FieldCondition(key="score", range=Range(gte=min_score)))
        if subreddit_filter:
            conditions.append(FieldCondition(key="subreddit", match=MatchValue(value=subreddit_filter)))

        query_filter = Filter(must=conditions) if conditions else None

        results = self.client.search(
            self.collection_name, query_vector=query_vector,
            query_filter=query_filter, limit=top_k, with_payload=True
        )

        return [{
            "text": hit.payload.get("text", ""),
            "metadata": {
                "subreddit": hit.payload.get("subreddit", ""),
                "score": hit.payload.get("score", 0),
                "post_title": hit.payload.get("post_title", ""),
                "source_url": hit.payload.get("source_url", ""),
                "is_code": hit.payload.get("is_code", False),
            },
            "similarity_score": hit.score
        } for hit in results]

    def get_collection_stats(self) -> Dict:
        info = self.client.get_collection(self.collection_name)
        return {"total_documents": info.points_count, "status": info.status.name}