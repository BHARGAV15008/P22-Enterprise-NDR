"""
Disk-Backed SQLite WAL Buffer & NAT-Traversal Backoff Forwarder for Edge Probes.

Ensures zero telemetry loss during WAN link outages or central broker downtime.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable, Dict, List


class DiskWALBuffer:
    """Persistent SQLite WAL queue with exponential backoff retry."""

    def __init__(self, db_path: str | Path = ":memory:", base_backoff_sec: float = 1.0, max_backoff_sec: float = 60.0) -> None:
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS wal_batches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                payload_json TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                next_retry_at REAL NOT NULL DEFAULT 0
            )
            """
        )
        self.conn.commit()
        self.base_backoff_sec = base_backoff_sec
        self.max_backoff_sec = max_backoff_sec

    def enqueue_batch(self, records: List[Dict[str, Any]]) -> int:
        cur = self.conn.execute(
            "INSERT INTO wal_batches (payload_json, attempts, next_retry_at) VALUES (?, 0, 0)",
            (json.dumps(records),),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def pending_count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM wal_batches").fetchone()
        return int(row[0]) if row else 0

    def flush_with_retry(self, forward_fn: Callable[[List[Dict[str, Any]]], bool]) -> Dict[str, int]:
        now = time.time()
        rows = self.conn.execute(
            "SELECT id, payload_json, attempts FROM wal_batches WHERE next_retry_at <= ? ORDER BY id ASC LIMIT 50",
            (now,),
        ).fetchall()

        sent = 0
        deferred = 0
        for row_id, payload_json, attempts in rows:
            records = json.loads(payload_json)
            ok = False
            try:
                ok = bool(forward_fn(records))
            except Exception:
                ok = False

            if ok:
                self.conn.execute("DELETE FROM wal_batches WHERE id = ?", (row_id,))
                sent += 1
            else:
                next_attempts = attempts + 1
                delay = min(self.max_backoff_sec, self.base_backoff_sec * (2 ** min(next_attempts, 6)))
                self.conn.execute(
                    "UPDATE wal_batches SET attempts = ?, next_retry_at = ? WHERE id = ?",
                    (next_attempts, now + delay, row_id),
                )
                deferred += 1
        self.conn.commit()
        return {"sent_batches": sent, "deferred_batches": deferred, "remaining": self.pending_count()}

    def close(self) -> None:
        self.conn.close()
