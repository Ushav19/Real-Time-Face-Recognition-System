"""
logger.py — SQLite-based recognition event logger.
Records every recognized face with name, confidence, and timestamp.
"""

import os
import sqlite3
import datetime


DEFAULT_DB = "data/recognition_log.db"


def init_db(db_path: str = DEFAULT_DB) -> None:
    """Create the events table if it doesn't exist."""
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS events (
            id         INTEGER PRIMARY KEY AUTOINCREMENT,
            name       TEXT    NOT NULL,
            confidence REAL    NOT NULL,
            timestamp  TEXT    NOT NULL
        )
    """)
    conn.commit()
    conn.close()
    print(f"[INFO] Database ready: {db_path}")


def log_event(name: str, confidence: float, db_path: str = DEFAULT_DB) -> None:
    """Insert one recognition event into the database."""
    ts   = datetime.datetime.now().isoformat(timespec="seconds")
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO events (name, confidence, timestamp) VALUES (?, ?, ?)",
        (name, confidence, ts),
    )
    conn.commit()
    conn.close()


def get_recent_events(limit: int = 20, db_path: str = DEFAULT_DB) -> list:
    """Fetch the most recent recognition events."""
    conn   = sqlite3.connect(db_path)
    cursor = conn.execute(
        "SELECT name, confidence, timestamp FROM events "
        "ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    rows = cursor.fetchall()
    conn.close()
    return [{"name": r[0], "confidence": r[1], "timestamp": r[2]} for r in rows]


def get_summary(db_path: str = DEFAULT_DB) -> list:
    """Return visit count and average confidence per person."""
    conn   = sqlite3.connect(db_path)
    cursor = conn.execute("""
        SELECT name,
               COUNT(*)          AS visits,
               ROUND(AVG(confidence), 1) AS avg_conf
        FROM events
        GROUP BY name
        ORDER BY visits DESC
    """)
    rows = cursor.fetchall()
    conn.close()
    return [{"name": r[0], "visits": r[1], "avg_conf": r[2]} for r in rows]
