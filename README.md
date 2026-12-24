# EvalRAG-Pro — Live Payment Policy RAG, Safety Shield & Benchmark Suite

An interactive **Payment Policy RAG Assistant + Multi-Step Tool-Calling Agent + Prompt-Injection Safety Shield + Automated Benchmarking Web App** (runs 100% locally — zero paid API keys required).

## Key Features
1. **Live Policy AI Assistant (`python app.py`):** Open `http://127.0.0.1:8080` to query **100 curated fintech policy documents** using `BM25`, `TF-IDF Cosine`, or **Hybrid RRF** retrieval with grounded citations, latency (ms), faithfulness score, PII masking (email, phone, card PAN), and prompt-injection blocking.
2. **Multi-Step Agent & Policy Graph (`evalrag/agent.py`):** Runs a 5-step tool trace (`safety_shield` → `mask_pii` → `retrieve_policies` → `graph_related_lookup` → `grounding_check`).
3. **Add Your Own Policies:** Upload or paste custom policy rules right from the web dashboard (saved in SQLite).
4. **Full 600-Item Benchmark Suite (`python run_benchmark.py`):** Evaluates **9 ablation configs** (`3 retrievers × 3 chunk sizes`) across **100 policy docs, 400 QA pairs, 100 adversarial attacks, and 100 benign edge cases = 5,400 evaluated queries** (`0.995` Recall@1, `0.998` Recall@3, `0.980` attack recall, `0.000` false-positive rate).
5. **Interactive Dark Dashboard (`dashboard.html`):** Works instantly on double-click without starting a server.
6. **Optional Free Hugging Face Adapter:** Plug in `sentence-transformers/all-mpnet-base-v2` via `adapters/optional_hf_adapter.py`.

## Quickstart
python run_benchmark.py
python -m unittest discover -s tests -v
python app.py

*(Note: The included 100-doc corpus and 600-item evaluation suite are curated synthetic fintech policies designed to mirror real-world payment domains without using proprietary company documents.)*
