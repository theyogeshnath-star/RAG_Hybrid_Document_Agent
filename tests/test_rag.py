import unittest
from unittest.mock import Mock

from app_core.config import Settings
from app_core.rag import NO_EVIDENCE_ANSWER, RAGPipeline


class RAGPipelineTest(unittest.TestCase):
    def test_no_evidence_returns_without_calling_llm(self):
        retriever = Mock()
        retriever.retrieve.return_value = ([], {
            "has_evidence": False,
            "latency_ms": 1.0,
            "embedding_latency_ms": 0.0,
            "fused_count": 0,
        })
        llm = Mock()

        answer, sources, retrieved, metadata = RAGPipeline(
            Settings(), retriever, llm
        ).ask("Question")

        self.assertEqual(answer, NO_EVIDENCE_ANSWER)
        self.assertEqual(sources, [])
        self.assertEqual(retrieved, [])
        self.assertEqual(metadata["generation_latency_ms"], 0.0)
        llm.generate.assert_not_called()

    def test_prompt_deduplicates_chunks_and_respects_character_budget(self):
        settings = Settings(llm_num_ctx=2048, llm_max_tokens=256)
        pipeline = RAGPipeline(settings, Mock(), Mock())
        duplicate = {
            "text": "The policy provides twenty annual leave days.",
            "metadata": {"file_name": "policy.pdf", "page_number": 2},
        }

        prompt, included, budget = pipeline._build_prompt(
            "How much leave?",
            [duplicate, dict(duplicate)],
            [],
        )

        self.assertLessEqual(len(prompt), budget)
        self.assertEqual(len(included), 1)
        self.assertEqual(prompt.count("The policy provides"), 1)


if __name__ == "__main__":
    unittest.main()
