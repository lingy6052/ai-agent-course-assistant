"""Rebuild the document table from Markdown and TXT files in data/."""

import re
import sqlite3
from pathlib import Path

from course_agent.knowledge.database import DB_PATH

DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def main() -> None:
    rows = []
    for path in sorted(DATA_DIR.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".md", ".txt"}:
            continue
        text = path.read_text(encoding="utf-8-sig")
        for number, paragraph in enumerate(re.split(r"\n\s*\n", text), start=1):
            content = " ".join(paragraph.split())
            if content:
                rows.append((path.relative_to(DATA_DIR).as_posix(), number, content, content.casefold()))

    # Read all source files before replacing the table contents in one transaction.
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS documents (
            id INTEGER PRIMARY KEY,
            source TEXT NOT NULL,
            paragraph_no INTEGER NOT NULL,
            content TEXT NOT NULL,
            normalized TEXT NOT NULL,
            UNIQUE(source, paragraph_no)
        )""")
        connection.execute("DELETE FROM documents")
        if connection.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='document_embeddings'").fetchone():
            connection.execute("DELETE FROM document_embeddings")
        connection.executemany(
            "INSERT INTO documents (source, paragraph_no, content, normalized) VALUES (?, ?, ?, ?)", rows
        )
    print(f"Imported {len(rows)} passages into {DB_PATH}")


if __name__ == "__main__":
    main()
