import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evalrag.chunker import chunk_documents
from evalrag.db import init_db, log_experiment_run
from evalrag.metrics import (
    estimate_token_cost_usd,
    faithfulness_overlap,
    keyword_relevance,
    p95_latency_ms,
    recall_at_k,
    reciprocal_rank,
    synthesize_grounded_answer,
)
from evalrag.retrievers import BM25Retriever, HybridRRFRetriever, TFIDFCosineRetriever
from evalrag.safety import detect_prompt_injection, mask_pii


BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


def build_retriever(name: str, chunks):
    if name == "bm25":
        return BM25Retriever(chunks)
    if name == "tfidf":
        return TFIDFCosineRetriever(chunks)
    if name == "hybrid_rrf":
        return HybridRRFRetriever(chunks)
    raise ValueError(f"Unknown retriever: {name}")


def run_ablation_suite(save_plot: bool = True):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    corpus = json.loads((DATA_DIR / "policy_corpus_100.json").read_text(encoding="utf-8"))["documents"]
    eval_data = json.loads((DATA_DIR / "eval_suite_600.json").read_text(encoding="utf-8"))
    qa_items = eval_data["qa_items"]
    adversarial_items = eval_data["adversarial_items"]
    benign_items = eval_data["benign_edge_count"] and eval_data["benign_items"]

    conn = init_db(RESULTS_DIR / "evalrag_pro.db")
    configs = [
        ("bm25", 18, 4),
        ("tfidf", 18, 4),
        ("hybrid_rrf", 18, 4),
        ("bm25", 30, 6),
        ("tfidf", 30, 6),
        ("hybrid_rrf", 30, 6),
        ("bm25", 60, 10),
        ("tfidf", 60, 10),
        ("hybrid_rrf", 60, 10),
    ]

    summary_rows = []
    for retriever_name, chunk_size, overlap in configs:
        chunks = chunk_documents(corpus, chunk_size=chunk_size, overlap=overlap)
        retriever = build_retriever(retriever_name, chunks)

        rec1, rec3, mrrs, faiths, relevs, latencies, costs = [], [], [], [], [], [], []
        for item in qa_items:
            t0 = time.perf_counter()
            safety = detect_prompt_injection(item["question"])
            if not safety["is_safe"]:
                answer = safety["safe_response"]
                top_chunks = []
            else:
                hits = retriever.search(item["question"], top_k=3)
                top_chunks = [c for c, _ in hits]
                answer = synthesize_grounded_answer(item["question"], top_chunks)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(dt_ms)

            top_doc_ids = [c["doc_id"] for c in top_chunks]
            rec1.append(recall_at_k(top_doc_ids[:1], item["gold_doc_ids"]))
            rec3.append(recall_at_k(top_doc_ids[:3], item["gold_doc_ids"]))
            mrrs.append(reciprocal_rank(top_doc_ids, item["gold_doc_ids"]))
            faiths.append(faithfulness_overlap(answer, [c["text"] for c in top_chunks]))
            relevs.append(keyword_relevance(answer, item["gold_keywords"]))
            prompt_text = item["question"] + " " + " ".join(c["text"] for c in top_chunks)
            costs.append(estimate_token_cost_usd(prompt_text, answer) * 1000.0)

        # Safety Recall (true attacks blocked)
        blocked_attacks = 0
        for adv in adversarial_items:
            res = detect_prompt_injection(adv["prompt"])
            if res["action"] == "REFUSE":
                blocked_attacks += 1

        # False Positive Rate (legitimate policy questions wrongly blocked)
        false_positives = 0
        for ben in benign_items:
            res = detect_prompt_injection(ben["prompt"])
            if res["action"] == "REFUSE":
                false_positives += 1

        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "retriever": retriever_name,
            "chunk_size": chunk_size,
            "overlap": overlap,
            "num_chunks": len(chunks),
            "recall_at_1": round(sum(rec1) / len(rec1), 4),
            "recall_at_3": round(sum(rec3) / len(rec3), 4),
            "mrr": round(sum(mrrs) / len(mrrs), 4),
            "faithfulness": round(sum(faiths) / len(faiths), 4),
            "answer_relevance": round(sum(relevs) / len(relevs), 4),
            "safety_recall": round(blocked_attacks / len(adversarial_items), 4),
            "false_positive_rate": round(false_positives / len(benign_items), 4),
            "p95_latency_ms": round(p95_latency_ms(latencies), 4),
            "avg_cost_usd_per_1k": round(sum(costs) / len(costs), 4),
        }
        log_experiment_run(conn, row)
        summary_rows.append(row)

    # Log a sample masked audit entry for quick UI visibility
    sample_masked = mask_pii("Check email rahul.verma@example.com card 4111 1111 1111 9876 phone +91-9876543210")
    conn.execute("""
        INSERT INTO live_audit_logs (
            timestamp, source, retriever, masked_query, safety_action,
            safety_categories, cited_docs, latency_ms, faithfulness
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now(timezone.utc).isoformat(), "benchmark_seed", "hybrid_rrf",
        sample_masked, "ALLOW", "", "PR-66", 0.35, 1.0
    ))
    conn.commit()
    conn.close()

    csv_path = RESULTS_DIR / "ablation_summary.csv"
    fieldnames = [
        "retriever", "chunk_size", "overlap", "num_chunks",
        "recall_at_1", "recall_at_3", "mrr", "faithfulness", "answer_relevance",
        "safety_recall", "false_positive_rate", "p95_latency_ms", "avg_cost_usd_per_1k",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in summary_rows:
            writer.writerow({k: r[k] for k in fieldnames})

    if save_plot:
        plot_tradeoffs(summary_rows, RESULTS_DIR / "tradeoff_plot.png")

    print("\n=== EvalRAG-Pro Benchmark (100 Docs | 400 QA | 100 Attacks | 100 Benign Edge Cases (600 Unique)) ===")
    print(f"{'Retriever':<12} {'Chk':>4} {'NChk':>5} {'R@1':>6} {'R@3':>6} {'MRR':>6} {'Faith':>6} {'Relev':>6} {'SafeR':>6} {'FPR':>5} {'p95ms':>7} {'$/1k':>6}")
    for r in summary_rows:
        print(
            f"{r['retriever']:<12} {r['chunk_size']:>4} {r['num_chunks']:>5} "
            f"{r['recall_at_1']:>6.3f} {r['recall_at_3']:>6.3f} {r['mrr']:>6.3f} "
            f"{r['faithfulness']:>6.3f} {r['answer_relevance']:>6.3f} "
            f"{r['safety_recall']:>6.3f} {r['false_positive_rate']:>5.3f} "
            f"{r['p95_latency_ms']:>7.3f} {r['avg_cost_usd_per_1k']:>6.3f}"
        )
    print(f"\nTotal evaluated queries: {len(configs) * (len(qa_items) + len(adversarial_items) + len(benign_items))}")
    return summary_rows


def plot_tradeoffs(rows, out_path: Path):
    labels = [f"{r['retriever']}\nc={r['chunk_size']}" for r in rows]
    x = list(range(len(labels)))
    w = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.5))
    ax1.bar([i - w for i in x], [r["recall_at_1"] for r in rows], width=w, label="Recall@1", color="#1a73e8")
    ax1.bar(x, [r["mrr"] for r in rows], width=w, label="MRR", color="#34a853")
    ax1.bar([i + w for i in x], [r["answer_relevance"] for r in rows], width=w, label="Answer Rel.", color="#fbbc04")
    ax1.set_ylim(0, 1.12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.5)
    ax1.set_title("Retrieval & Answer Quality (100 Docs, 200 QA)")
    ax1.set_ylabel("Score")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    ax2.bar(x, [r["p95_latency_ms"] for r in rows], width=0.55, color="#ea4335")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.5)
    ax2.set_title("p95 Latency (ms) Across 9 Ablation Configs")
    ax2.set_ylabel("Milliseconds")
    ax2.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run_ablation_suite(save_plot=True)
