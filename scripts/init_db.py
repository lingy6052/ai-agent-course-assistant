"""Create the local practice database and insert sample orders."""

import sqlite3

from course_agent.knowledge.database import DB_PATH


def main() -> None:
    with sqlite3.connect(DB_PATH) as connection:
        connection.execute("""CREATE TABLE IF NOT EXISTS orders (
            order_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL,
            created_at TEXT NOT NULL
        )""")
        connection.executemany(
            "INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?)",
            [
                (1001, 101, 200, "paid", "2026-11-01"),
                (1002, 102, 350, "paid", "2026-11-02"),
                (1003, 101, 100, "refunded", "2026-11-03"),
                (1004, 103, 500, "paid", "2026-11-04"),
            ],
        )
    print(f"SQLite demo database ready: {DB_PATH}")


if __name__ == "__main__":
    main()
