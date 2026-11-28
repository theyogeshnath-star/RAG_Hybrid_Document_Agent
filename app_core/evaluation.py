from __future__ import annotations
import time
import uuid

from .config import Settings
from .db import MongoDBManager, utc_now
from .retrieval import HybridRetriever


class EvaluationEngine:
    def __init__(
        self,
        settings: Settings,
        retriever: HybridRetriever,
        mongo: MongoDBManager,
    ):
        self.settings = settings
        self.retriever = retriever
        self.mongo = mongo

    def run(self, dataset: list[dict]) -> dict:
        precision_values = []
        recall_values = []
        reciprocal_ranks = []
        latencies = []

        for case in dataset:
            started = time.perf_counter()
            retrieved, metadata = self.retriever.retrieve(
                case["question"],
                case.get("document_ids"),
            )
            latencies.append(metadata["latency_ms"])
            relevant_ids = set(case.get("relevant_chunk_ids", []))
            relevant_pages = set(case.get("relevant_pages", []))
            relevant_documents = set(case.get("relevant_documents", []))

            relevant = []
            for rank, item in enumerate(retrieved, start=1):
                chunk_id = item["chunk_id"]
                metadata_item = item["metadata"]
                is_relevant = (
                    chunk_id in relevant_ids
                    or (
                        metadata_item.get("document_id") in relevant_documents
                        and metadata_item.get("page_number") in relevant_pages
                    )
                    or metadata_item.get("document_id") in relevant_documents
                )
                relevant.append(is_relevant)

            relevant_retrieved = sum(relevant)
            precision_values.append(relevant_retrieved / len(retrieved) if retrieved else 0)
            recall_denominator = len(relevant_ids) or len(relevant_documents) or len(relevant_pages)
            recall_values.append(
                relevant_retrieved / recall_denominator if recall_denominator else 0
            )
            first_rank = next((rank for rank, flag in enumerate(relevant, start=1) if flag), 0)
            reciprocal_ranks.append(1 / first_rank if first_rank else 0)

        average_precision = sum(precision_values) / len(precision_values) if precision_values else 0
        average_recall = sum(recall_values) / len(recall_values) if recall_values else 0
        mrr = sum(reciprocal_ranks) / len(reciprocal_ranks) if reciprocal_ranks else 0
        evaluation = {
            "evaluation_id": str(uuid.uuid4()),
            "timestamp": utc_now(),
            "test_dataset": dataset,
            "metrics": {
                "precision_at_k": round(average_precision, 4),
                "recall_at_k": round(average_recall, 4),
                "mrr": round(mrr, 4),
                "retrieval_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0,
                "cases_run": len(dataset),
            },
            "configuration": {
                "semantic_top_k": self.settings.semantic_top_k,
                "bm25_top_k": self.settings.bm25_top_k,
                "rrf_constant": self.settings.rrf_constant,
                "mmr_lambda": self.settings.mmr_lambda,
                "final_context_count": self.settings.final_context_count,
                "reranking_enabled": self.settings.reranking_enabled,
            },
        }
        self.mongo.save_evaluation(evaluation)
        return evaluation
