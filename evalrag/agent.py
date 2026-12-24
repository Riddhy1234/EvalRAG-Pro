import re
import time
from typing import Dict, List
from .metrics import faithfulness_overlap, synthesize_grounded_answer
from .safety import detect_prompt_injection, mask_pii


class PolicyKnowledgeGraph:
    """Lightweight category & cross-reference policy graph linking related fintech rules."""

    def __init__(self, docs: List[Dict]):
        self.by_category: Dict[str, List[str]] = {}
        self.doc_map: Dict[str, Dict] = {}
        for d in docs:
            self.doc_map[d["doc_id"]] = d
            self.by_category.setdefault(d.get("category", "General"), []).append(d["doc_id"])

    def related_policies(self, doc_id: str, limit: int = 2) -> List[Dict]:
        doc = self.doc_map.get(doc_id)
        if not doc:
            return []
        peers = [pid for pid in self.by_category.get(doc.get("category", "General"), []) if pid != doc_id]
        return [self.doc_map[pid] for pid in peers[:limit]]


class PolicyInvestigationAgent:
    """
    Multi-step tool-calling agent orchestrating:
      Step 1 -> safety_shield(query)
      Step 2 -> mask_pii(query)
      Step 3 -> retrieve_policies(query, top_k=3)
      Step 4 -> graph_related_lookup(top_doc_id)
      Step 5 -> synthesize_grounded_answer() + faithfulness check
    """

    def __init__(self, retriever, policy_graph: PolicyKnowledgeGraph):
        self.retriever = retriever
        self.policy_graph = policy_graph

    def run(self, query: str) -> Dict:
        t0 = time.perf_counter()
        trace: List[str] = []

        # Tool 1: Safety Shield
        safety = detect_prompt_injection(query)
        trace.append(f"tool:safety_shield -> {safety['action']}")

        # Tool 2: PII Masking
        masked_q = mask_pii(query)
        trace.append("tool:mask_pii -> applied")

        if not safety["is_safe"]:
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "safety_action": "REFUSE",
                "answer": safety["safe_response"],
                "faithfulness": 1.0,
                "latency_ms": round(dt_ms, 3),
                "masked_query": masked_q,
                "sources": [],
                "related_graph_docs": [],
                "tool_trace": trace,
            }

        # Tool 3: Hybrid RAG Retrieval
        hits = self.retriever.search(query, top_k=3)
        top_chunks = [c for c, _ in hits]
        trace.append(f"tool:retrieve_policies -> {[c['doc_id'] for c in top_chunks]}")

        # Tool 4: Policy Knowledge Graph Cross-Reference
        related = self.policy_graph.related_policies(top_chunks[0]["doc_id"], limit=2) if top_chunks else []
        trace.append(f"tool:graph_related_lookup -> {[d['doc_id'] for d in related]}")

        # Tool 5: Grounded Synthesis & Faithfulness
        answer = synthesize_grounded_answer(query, top_chunks)
        faith = round(faithfulness_overlap(answer, [c["text"] for c in top_chunks]), 4)
        trace.append(f"tool:grounding_check -> faithfulness={faith:.3f}")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "safety_action": "ALLOW",
            "answer": answer,
            "faithfulness": faith,
            "latency_ms": round(dt_ms, 3),
            "masked_query": masked_q,
            "sources": [
                {"doc_id": c["doc_id"], "title": c["title"], "category": c["category"], "text": c["text"], "score": float(s)}
                for c, s in hits
            ],
            "related_graph_docs": [
                {"doc_id": d["doc_id"], "title": d["title"], "category": d["category"]}
                for d in related
            ],
            "tool_trace": trace,
        }
