import sqlite3
from pathlib import Path
from typing import Dict, List


def init_db(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS experiment_runs (
            run_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            retriever TEXT NOT NULL,
            chunk_size INTEGER NOT NULL,
            overlap INTEGER NOT NULL,
            num_chunks INTEGER NOT NULL,
            recall_at_1 REAL NOT NULL,
            recall_at_3 REAL NOT NULL,
            mrr REAL NOT NULL,
            faithfulness REAL NOT NULL,
            answer_relevance REAL NOT NULL,
            safety_recall REAL NOT NULL,
            false_positive_rate REAL NOT NULL,
            p95_latency_ms REAL NOT NULL,
            avg_cost_usd_per_1k REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS live_audit_logs (
            log_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            source TEXT NOT NULL,
            retriever TEXT NOT NULL,
            masked_query TEXT NOT NULL,
            safety_action TEXT NOT NULL,
            safety_categories TEXT,
            cited_docs TEXT,
            latency_ms REAL NOT NULL,
            faithfulness REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS custom_docs (
            doc_id TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            title TEXT NOT NULL,
            text TEXT NOT NULL,
            added_at TEXT NOT NULL
        );
    """)
    conn.commit()
    return conn


def log_experiment_run(conn: sqlite3.Connection, row: Dict) -> int:
    cur = conn.execute("""
        INSERT INTO experiment_runs (
            timestamp, retriever, chunk_size, overlap, num_chunks,
            recall_at_1, recall_at_3, mrr, faithfulness, answer_relevance,
            safety_recall, false_positive_rate, p95_latency_ms, avg_cost_usd_per_1k
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        row["timestamp"], row["retriever"], row["chunk_size"], row["overlap"], row["num_chunks"],
        row["recall_at_1"], row["recall_at_3"], row["mrr"], row["faithfulness"], row["answer_relevance"],
        row["safety_recall"], row["false_positive_rate"], row["p95_latency_ms"], row["avg_cost_usd_per_1k"]
    ))
    conn.commit()
    return int(cur.lastrowid)


def fetch_recent_audit_logs(conn: sqlite3.Connection, limit: int = 30) -> List[Dict]:
    rows = conn.execute(
        "SELECT * FROM live_audit_logs ORDER BY log_id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]
