"""Persistent Radiologist Review Queue (SQLite)."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "review_queue.db"))


def _conn(db_path: str = DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS queue (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            payload TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            decision TEXT,
            notes TEXT,
            ts REAL NOT NULL,
            resolved_ts REAL
        )
        """
    )
    # Migrate legacy table schema cleanly if columns are missing
    cols = {row[1] for row in conn.execute("PRAGMA table_info(queue)").fetchall()}
    if "status" not in cols:
        conn.execute("ALTER TABLE queue ADD COLUMN status TEXT NOT NULL DEFAULT 'pending'")
    if "decision" not in cols:
        conn.execute("ALTER TABLE queue ADD COLUMN decision TEXT")
    if "notes" not in cols:
        conn.execute("ALTER TABLE queue ADD COLUMN notes TEXT")
    if "resolved_ts" not in cols:
        conn.execute("ALTER TABLE queue ADD COLUMN resolved_ts REAL")
    return conn


def enqueue(payload: Dict[str, Any], db_path: str = DB_PATH) -> int:
    conn = _conn(db_path)
    cur = conn.execute(
        "INSERT INTO queue(payload, status, ts) VALUES(?, 'pending', ?)",
        (json.dumps(payload), time.time()),
    )
    item_id = int(cur.lastrowid or 0)
    conn.commit()
    conn.close()
    return item_id


def list_queue(status: Optional[str] = None, db_path: str = DB_PATH) -> List[Dict[str, Any]]:
    conn = _conn(db_path)
    if status:
        rows = conn.execute(
            "SELECT id, payload, status, decision, notes, ts, resolved_ts FROM queue WHERE status = ? ORDER BY id DESC",
            (status,),
        ).fetchall()
    else:
        rows = conn.execute(
            "SELECT id, payload, status, decision, notes, ts, resolved_ts FROM queue ORDER BY id DESC"
        ).fetchall()
    conn.close()
    return [
        {
            "id": r[0],
            "payload": json.loads(r[1]),
            "status": r[2],
            "decision": r[3],
            "notes": r[4],
            "ts": r[5],
            "resolved_ts": r[6],
        }
        for r in rows
    ]


def resolve_item(
    item_id: int,
    decision: str,
    notes: str = "",
    db_path: str = DB_PATH,
) -> Optional[Dict[str, Any]]:
    conn = _conn(db_path)
    resolved_ts = time.time()
    cur = conn.execute(
        "UPDATE queue SET status = 'reviewed', decision = ?, notes = ?, resolved_ts = ? WHERE id = ?",
        (decision, notes, resolved_ts, item_id),
    )
    conn.commit()
    if cur.rowcount == 0:
        conn.close()
        return None
    row = conn.execute(
        "SELECT id, payload, status, decision, notes, ts, resolved_ts FROM queue WHERE id = ?",
        (item_id,),
    ).fetchone()
    conn.close()
    if not row:
        return None
    return {
        "id": row[0],
        "payload": json.loads(row[1]),
        "status": row[2],
        "decision": row[3],
        "notes": row[4],
        "ts": row[5],
        "resolved_ts": row[6],
    }
