"""Local Chinese embeddings and SQLite vector retrieval for the Agent."""

from functools import lru_cache
from pathlib import Path
import os
import sqlite3

from course_agent.knowledge.database import DB_PATH

MODEL = "BAAI/bge-small-zh-v1.5"
QUERY_PREFIX = "为这个句子生成表示以用于检索相关文章："
CACHE_DIR = Path(__file__).resolve().parents[2] / "work" / "embedding_lab" / ".cache" / "hub"


@lru_cache(maxsize=1)
def load_model():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(MODEL, cache_folder=str(CACHE_DIR), device="cpu", local_files_only=True)


def build_index() -> int:
    if not DB_PATH.exists():
        raise ValueError("Run python import_docs.py first.")
    with sqlite3.connect(DB_PATH) as connection:
        docs = connection.execute("SELECT id, content FROM documents ORDER BY id").fetchall()
    if not docs:
        raise ValueError("No documents to embed. Run python import_docs.py first.")
    model = load_model()
    vectors = model.encode([content for _, content in docs], normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS document_embeddings (
            document_id INTEGER PRIMARY KEY,
            model TEXT NOT NULL,
            query_prefix TEXT NOT NULL,
            dimension INTEGER NOT NULL,
            vector BLOB NOT NULL
        )""")
        connection.execute("DELETE FROM document_embeddings")
        connection.executemany(
            "INSERT INTO document_embeddings VALUES (?, ?, ?, ?, ?)",
            [(doc_id, MODEL, QUERY_PREFIX, len(vector), vector.astype("<f4").tobytes())
             for (doc_id, _), vector in zip(docs, vectors)],
        )
    return len(docs)


def search_vectors(query: str, top_k: int = 4) -> list[tuple[str, str, float]]:
    if not DB_PATH.exists():
        raise ValueError("Run python import_docs.py and python build_embeddings.py first.")
    with sqlite3.connect(DB_PATH) as connection:
        try:
            rows = connection.execute("""SELECT d.source, d.content, e.model, e.query_prefix, e.dimension, e.vector
                FROM documents d JOIN document_embeddings e ON d.id = e.document_id
                ORDER BY d.id""").fetchall()
            count = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        except sqlite3.OperationalError as exc:
            raise ValueError("Run python import_docs.py and python build_embeddings.py first.") from exc
    if not rows or len(rows) != count:
        raise ValueError("Embedding index missing or incomplete. Run python build_embeddings.py.")
    if any(model != MODEL or prefix != QUERY_PREFIX for _, _, model, prefix, _, _ in rows):
        raise ValueError("Embedding model configuration changed. Rebuild the index.")

    import numpy as np

    query_vector = load_model().encode(QUERY_PREFIX + query, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
    results = []
    for source, content, _, _, dimension, blob in rows:
        vector = np.frombuffer(blob, dtype="<f4")
        if dimension != len(query_vector) or len(vector) != dimension:
            raise ValueError("Embedding dimensions changed. Rebuild the index.")
        results.append((source, content, float(np.dot(query_vector, vector))))
    return sorted(results, key=lambda item: item[2], reverse=True)[:top_k]
