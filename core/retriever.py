from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from typing import List, Dict, Tuple
from loguru import logger
import numpy as np

class HybridRetriever:
    """
    Three-stage retrieval:
    Stage 1: Bi-encoder (fast, rough) — Dense + BM25
    Stage 2: Reciprocal Rank Fusion (merge rankings)
    Stage 3: Cross-encoder re-ranking (slow, precise) — top 30 → top 10
    """

    def __init__(self, vector_store,
                 reranker_model_name="cross-encoder/ms-marco-MiniLM-L-6-v2",
                 bm25_weight=0.3, dense_weight=0.7):
        self.vector_store = vector_store
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.reranker = CrossEncoder(reranker_model_name)
        self._bm25_corpus = []
        self._bm25_docs = []
        self._bm25_index = None
        logger.info("HybridRetriever ready (reranker loaded)")

    def _build_bm25_index(self, documents):
        """
        BM25 = evolved TF-IDF. Catches exact technical terms.
        "GIL" appears in 2% of docs → high IDF → BM25 weights it heavily.
        "Python" appears in 80% → low IDF → less useful for distinguishing.
        """
        self._bm25_corpus = [doc['text'].lower().split() for doc in documents]
        self._bm25_docs = documents
        self._bm25_index = BM25Okapi(self._bm25_corpus)

    def _bm25_search(self, query, top_k=50):
        if not self._bm25_index:
            return []
        scores = self._bm25_index.get_scores(query.lower().split())
        top_indices = np.argsort(scores)[::-1][:top_k]
        return [(self._bm25_docs[i], float(scores[i])) for i in top_indices if scores[i] > 0]

    def _reciprocal_rank_fusion(self, dense_results, bm25_results, k=60):
        """
        RRF merges rankings: score = Σ 1/(k + rank_i)
        Uses RANK position (not raw scores) → robust across different scales.
        k=60 is from the original paper.
        """
        doc_scores = {}
        for rank, doc in enumerate(dense_results):
            key = hash(doc['text'][:200])
            if key not in doc_scores:
                doc_scores[key] = {"doc": doc, "rrf_score": 0}
            doc_scores[key]["rrf_score"] += self.dense_weight * (1.0 / (k + rank + 1))

        for rank, (doc, _) in enumerate(bm25_results):
            key = hash(doc['text'][:200])
            if key not in doc_scores:
                doc_scores[key] = {"doc": doc, "rrf_score": 0}
            doc_scores[key]["rrf_score"] += self.bm25_weight * (1.0 / (k + rank + 1))

        merged = sorted(doc_scores.values(), key=lambda x: x['rrf_score'], reverse=True)
        for item in merged:
            item['doc']['rrf_score'] = item['rrf_score']
        return [item['doc'] for item in merged]

    def _rerank(self, query, documents, top_k=10):
        """
        Cross-encoder: sees (query, document) TOGETHER.
        Bi-encoder encodes separately → fast but misses interactions.
        Cross-encoder encodes as pair → slow but catches nuance.
        Example: "Is Python slow?" + "GIL limits threading" —
        cross-encoder sees the relevance, bi-encoder might miss it.
        Only process ~30 candidates (too slow for millions).
        """
        if not documents:
            return []
        pairs = [(query, doc['text']) for doc in documents]
        scores = self.reranker.predict(pairs)
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        return sorted(documents, key=lambda x: x['rerank_score'], reverse=True)[:top_k]

    def retrieve(self, query, top_k_initial=50, top_k_final=10, min_score=None):
        """Full pipeline: Dense + BM25 → Fusion → Re-rank → Top 10"""
        logger.info("Retrieving for: '{}'", query[:80])

        dense_results = self.vector_store.search(query, top_k=top_k_initial, min_score=min_score)
        bm25_results = self._bm25_search(query, top_k=top_k_initial)
        fused = self._reciprocal_rank_fusion(dense_results, bm25_results)
        final = self._rerank(query, fused[:30], top_k=top_k_final)

        logger.info("Retrieval: {} dense + {} bm25 → {} fused → {} final",
                    len(dense_results), len(bm25_results), len(fused), len(final))
        return final

    def update_bm25_index(self, documents):
        self._build_bm25_index(documents)