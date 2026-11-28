import tempfile
import unittest
from pathlib import Path

from app_core.config import Settings
from app_core.db import MongoDBManager
from app_core.retrieval import BM25Retriever, RRFFusion, MMRSelector


class CoreTest(unittest.TestCase):
    def test_bm25_ignores_generic_pdf_query_terms(self):
        retriever = BM25Retriever([
            {"chunk_id": "guide", "text": "The student portal provides learning resources."},
            {"chunk_id": "other-a", "text": "Weather patterns and seasonal forecasts."},
            {"chunk_id": "other-b", "text": "Cooking recipes and kitchen techniques."},
        ])

        self.assertEqual(retriever.search("What information is in this PDF?", 3), [])
        self.assertEqual(
            [chunk["chunk_id"] for chunk in retriever.search("student portal learning", 3)],
            ["guide"],
        )

    def test_rrf_deduplicates_and_ranks_shared_items(self):
        fusion = RRFFusion(constant=60)
        result = fusion.fuse([
            [{"chunk_id": "a", "text": "A"}, {"chunk_id": "b", "text": "B"}],
            [{"chunk_id": "b", "text": "B"}, {"chunk_id": "a", "text": "A"}],
        ])
        self.assertEqual(len(result), 2)
        self.assertEqual(result[0]["chunk_id"], "a")

    def test_mmr_returns_requested_limit(self):
        selector = MMRSelector(0.7)
        candidates = [
            {"chunk_id": "a", "embedding": [1.0, 0.0]},
            {"chunk_id": "b", "embedding": [0.0, 1.0]},
            {"chunk_id": "c", "embedding": [0.8, 0.2]},
        ]
        selected = selector.select(candidates, [1.0, 0.0], 2)
        self.assertEqual(len(selected), 2)

    def test_mongo_fallback_persists_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = Settings(
                mongodb_uri="mongodb://127.0.0.1:1",
                data_directory=directory,
            )
            mongo = MongoDBManager(settings)
            mongo.upsert_document({
                "document_id": "test",
                "file_name": "test.pdf",
                "processing_status": "completed",
            })
            reloaded = MongoDBManager(settings)
            self.assertEqual(reloaded.get_document("test")["file_name"], "test.pdf")


if __name__ == "__main__":
    unittest.main()
