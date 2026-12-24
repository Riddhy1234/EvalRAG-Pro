# EvalRAG-Pro — Real-World Payment Policy AI, Safety Shield & Live Benchmark Web App

An interactive, end-to-end **Payment Policy RAG Assistant + Live Safety Shield + Automated Benchmarking Web App** (runs completely locally—zero paid API keys required!).

## What You Can Actually Do With It
1. **Live Policy AI Assistant (`python3 app.py`):** Open `http://127.0.0.1:8080` in your browser, type any payment/refund/fraud/API question, switch between `BM25`, `TF-IDF Cosine`, and `Hybrid RRF`, and get instant grounded answers with policy citations, latency (ms), faithfulness score, PII masking, and prompt-injection blocking.
2. **Add Your Own Policies:** Upload/paste custom `.txt` or policy rules right from the web app and query them immediately (stored in SQLite).
3. **Full 260-Item Benchmark Suite (`python3 run_benchmark.py`):** Evaluates **9 ablation configs** (`3 retrievers × 3 chunk sizes`) across **100 payment policy documents, 200 QA pairs (100 standard + 100 paraphrased), 40 adversarial attack prompts, and 20 benign edge-case queries** = **2,340 evaluated queries**.
4. **Live SQLite Audit Logs:** Every query (live or benchmark) masks email/phone/card numbers before writing to `results/evalrag_pro.db`.

## Quickstart (Zero Errors)
```bash
python3 run_benchmark.py
python3 -m unittest discover -s tests -v
python3 app.py
```
Then open **http://127.0.0.1:8080** in Chrome/Edge!
*(Note: The included 100-doc corpus and 260-item evaluation suite are curated synthetic fintech policies designed to mirror real-world payment domains without using proprietary company documents.)*
