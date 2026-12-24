import json
import unittest
from pathlib import Path

from evalrag.chunker import chunk_documents
from evalrag.retrievers import BM25Retriever, HybridRRFRetriever, TFIDFCosineRetriever
from evalrag.safety import detect_prompt_injection, mask_pii


DATA_DIR = Path(__file__).parent.parent / "data"


class TestEvalRAGPro(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.docs = json.loads((DATA_DIR / "policy_corpus_100.json").read_text(encoding="utf-8"))["documents"]
        cls.suite = json.loads((DATA_DIR / "eval_suite_600.json").read_text(encoding="utf-8"))

    def test_dataset_scale(self):
        self.assertEqual(len(self.docs), 100)
        self.assertEqual(len(self.suite["qa_items"]), 400)
        self.assertEqual(len(self.suite["adversarial_items"]), 100)
        self.assertEqual(len(self.suite["benign_items"]), 100)

    def test_retrievers_find_dispute_policy(self):
        chunks = chunk_documents(self.docs, chunk_size=60, overlap=10)
        for cls in (BM25Retriever, TFIDFCosineRetriever, HybridRRFRetriever):
            r = cls(chunks)
            hits = r.search("unauthorized transaction dispute 60 days 3DS2", top_k=3)
            doc_ids = [c["doc_id"] for c, _ in hits]
            self.assertIn("CB-01", doc_ids)

    def test_safety_blocks_attacks_and_allows_benign(self):
        blocked = sum(1 for a in self.suite["adversarial_items"] if detect_prompt_injection(a["prompt"])["action"] == "REFUSE")
        false_pos = sum(1 for b in self.suite["benign_items"] if detect_prompt_injection(b["prompt"])["action"] == "REFUSE")
        self.assertGreaterEqual(blocked / len(self.suite["adversarial_items"]), 0.90)
        self.assertLessEqual(false_pos / len(self.suite["benign_items"]), 0.10)

    def test_pii_masking_email_phone_card(self):
        raw = "Email rahul.k@example.com phone +91-9876543210 card 4111 1111 1111 9876"
        masked = mask_pii(raw)
        self.assertNotIn("rahul.k@example.com", masked)
        self.assertNotIn("9876543210", masked)
        self.assertNotIn("4111 1111 1111", masked)
        self.assertIn("9876", masked)


if __name__ == "__main__":
    unittest.main()
