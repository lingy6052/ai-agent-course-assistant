"""Read monthly order statistics from the local SQLite demo database."""

import json
import re
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parents[2] / "demo.db"


def get_paid_sales(month: str) -> str:
    if not isinstance(month, str) or not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
        raise ValueError("month must have YYYY-MM format")
    if not DB_PATH.exists():
        raise ValueError("Database not found. Run python init_db.py first.")
    with sqlite3.connect(DB_PATH) as connection:
        row = connection.execute(
            """SELECT COUNT(*), COALESCE(SUM(amount), 0)
               FROM orders
               WHERE status = ? AND substr(created_at, 1, 7) = ?""",
            ("paid", month),
        ).fetchone()
    return json.dumps({"month": month, "paid_orders": row[0], "total_yuan": round(row[1], 2)}, ensure_ascii=False)


def search_documents(terms: set[str], limit: int = 4) -> list[tuple[str, str]]:
    """Find matching document passages using SQLite keyword matching."""
    if not terms:
        return []
    if not DB_PATH.exists():
        raise ValueError("Database not found. Run python import_docs.py first.")
    # Count occurrences of each search term in the case-folded text.
    score_parts = ["(length(normalized) - length(replace(normalized, ?, ''))) / length(?)" for _ in terms]
    parameters = [term for term in sorted(terms) for _ in range(2)]
    sql = f"""SELECT source, content, ({' + '.join(score_parts)}) AS score
              FROM documents
              WHERE score > 0
              ORDER BY score DESC, source, paragraph_no
              LIMIT ?"""
    with sqlite3.connect(DB_PATH) as connection:
        try:
            rows = connection.execute(sql, (*parameters, limit)).fetchall()
        except sqlite3.OperationalError as exc:
            if "no such table: documents" in str(exc):
                raise ValueError("Documents not imported. Run python import_docs.py first.") from exc
            raise
    return [(source, content) for source, content, _ in rows]
