from __future__ import annotations
import time
import numpy as np
from rank_bm25 import BM25Okapi

from .config import Settings
from .db import ChromaManager
from .models import EmbeddingManager


def cosine(a: list[float], b: list[float]) -> float:
    va = np.array(a, dtype=np.float32)
    vb = np.array(b, dtype=np.float32)
    denominator = float(np.linalg.norm(va) * np.linalg.norm(vb))
    return float(np.dot(va, vb) / denominator) if denominator else 0.0


class RRFFusion:
    def __init__(self, constant: int = 60):
        self.constant = constant

    def fuse(self, ranked_lists: list[list[dict]]) -> list[dict]:
        scores = {}
        for ranked in ranked_lists:
            for rank, item in enumerate(ranked, start=1):
                chunk_id = item["chunk_id"]
                scores.setdefault(chunk_id, {"item": item, "score": 0.0})
                scores[chunk_id]["score"] += 1.0 / (self.constant + rank)
        return [
            {**value["item"], "_rrf_score": value["score"]}
            for value in sorted(scores.values(), key=lambda value: value["score"], reverse=True)
        ]


class MMRSelector:
    def __init__(self, lambda_value: float = 0.7):
        self.lambda_value = lambda_value

    def select(
        self,
        candidates: list[dict],
        query_embedding: list[float],
        limit: int,
    ) -> list[dict]:
        if not candidates:
            return []
        selected = []
        remaining = list(candidates)
        while remaining and len(selected) < limit:
            if not selected:
                best = max(
                    remaining,
                    key=lambda item: cosine(query_embedding, item.get("embedding", query_embedding)),
                )
            else:
                def mmr_score(item):
                    relevance = cosine(query_embedding, item.get("embedding", query_embedding))
                    diversity = max(
                        cosine(item.get("embedding", query_embedding), chosen.get("embedding", query_embedding))
                        for chosen in selected
                    )
                    return self.lambda_value * relevance - (1 - self.lambda_value) * diversity

                best = max(remaining, key=mmr_score)
            selected.append(best)
            remaining.remove(best)
        return selected


class BM25Retriever:
    STOPWORDS = {
        "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "could",
        "did", "do", "does", "for", "from", "had", "has", "have", "how", "i",
        "in", "into", "is", "it", "me", "of", "on", "or", "our", "please",
        "show", "tell", "that", "the", "their", "this", "to", "us", "was",
        "we", "were", "what", "when", "where", "which", "who", "why", "with",
        "would", "you", "your", "check", "content", "document", "documents",
        "evidence", "file", "files", "information", "indexed", "pdf",
    }

    def __init__(self, chunks: list[dict]):
        self.chunks = chunks
        tokenized = [self.tokenize(chunk["text"]) for chunk in chunks]
        self.bm25 = BM25Okapi(tokenized) if chunks else None

    @staticmethod
    def tokenize(text: str) -> list[str]:
        import re
        return [
            token for token in re.findall(r"\w+", text.lower())
            if token not in BM25Retriever.STOPWORDS
        ]

    def search(self, query: str, top_k: int) -> list[dict]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(self.tokenize(query))
        ranked = sorted(
            zip(self.chunks, scores),
            key=lambda pair: pair[1],
            reverse=True,
        )[:top_k]
        return [dict(chunk, _bm25_score=float(score)) for chunk, score in ranked if score > 0]


class CrossEncoderReranker:
    def __init__(self, model_name: str = ""):
        self.model_name = model_name
        self.model = None
        if model_name:
            try:
                from sentence_transformers import CrossEncoder
                self.model = CrossEncoder(model_name)
            except Exception:
                self.model = None

    def rerank(self, query: str, candidates: list[dict], top_k: int) -> list[dict]:
        if not self.model or not candidates:
            return candidates[:top_k]
        scores = self.model.predict([(query, item["text"]) for item in candidates])
        ranked = sorted(
            zip(candidates, scores),
            key=lambda pair: float(pair[1]),
            reverse=True,
        )
        return [dict(item, _rerank_score=float(score)) for item, score in ranked[:top_k]]


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        embeddings: EmbeddingManager,
        chroma: ChromaManager,
    ):
        self.settings = settings
        self.embeddings = embeddings
        self.chroma = chroma
        self.rrf = RRFFusion(settings.rrf_constant)
        self.mmr = MMRSelector(settings.mmr_lambda)
        self.reranker = CrossEncoderReranker(settings.reranking_model)
        self._bm25_revision = -1
        self._bm25_filter: tuple[str, ...] | None = None
        self._bm25_retriever = BM25Retriever([])
        self._bm25_chunks: list[dict] = []

    def retrieve(self, query: str, document_ids: list[str] | None = None) -> tuple[list[dict], dict]:
        started = time.perf_counter()
        if self.chroma.collection.count() == 0 or document_ids == []:
            return [], {
                "latency_ms": 0.0,
                "embedding_latency_ms": 0.0,
                "semantic_count": 0,
                "bm25_count": 0,
                "fused_count": 0,
                "final_count": 0,
                "document_filters": document_ids,
                "reranking_enabled": self.settings.reranking_enabled,
                "has_evidence": False,
            }

        embedding_started = time.perf_counter()
        query_embedding = self.embeddings.embed(query)
        embedding_latency_ms = (time.perf_counter() - embedding_started) * 1000

        semantic = self.chroma.semantic_search(
            query_embedding,
            self.settings.semantic_top_k,
            document_ids,
        )
        document_filter = tuple(sorted(document_ids)) if document_ids is not None else None
        if (
            self._bm25_revision != self.chroma.revision
            or self._bm25_filter != document_filter
        ):
            self._bm25_chunks = self.chroma.get_all_chunks(document_ids)
            self._bm25_retriever = BM25Retriever(self._bm25_chunks)
            self._bm25_revision = self.chroma.revision
            self._bm25_filter = document_filter
        bm25 = self._bm25_retriever.search(query, self.settings.bm25_top_k)

        fused = self.rrf.fuse([semantic, bm25])
        embeddings_by_id = self.chroma.get_embeddings([item["chunk_id"] for item in fused])
        for item in fused:
            item["embedding"] = embeddings_by_id.get(item["chunk_id"], query_embedding)
        candidates = self.mmr.select(
            fused,
            query_embedding,
            max(self.settings.final_context_count * 3, self.settings.reranking_top_k),
        )
        if self.settings.reranking_enabled:
            candidates = self.reranker.rerank(
                query,
                candidates,
                self.settings.reranking_top_k,
            )
        final = candidates[:self.settings.final_context_count]
        has_semantic_evidence = any(
            item.get("distance", 1.0) <= self.settings.semantic_distance_threshold
            for item in semantic
        )
        has_keyword_evidence = any(item.get("_bm25_score", 0) > 0 for item in bm25)
        has_evidence = has_semantic_evidence or has_keyword_evidence
        if not has_evidence:
            final = []
        elapsed_ms = (time.perf_counter() - started) * 1000
        metadata = {
            "latency_ms": round(elapsed_ms, 2),
            "embedding_latency_ms": round(embedding_latency_ms, 2),
            "semantic_count": len(semantic),
            "bm25_count": len(bm25),
            "fused_count": len(fused),
            "final_count": len(final),
            "document_filters": document_ids,
            "reranking_enabled": self.settings.reranking_enabled,
            "has_evidence": has_evidence,
        }
        return final, metadata
