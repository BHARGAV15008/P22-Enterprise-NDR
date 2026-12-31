"""
Batched Time-Series & Analytics Storage Writer (ClickHouse/OpenSearch/SQLite).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List


class TimeSeriesBatchWriter:
    """Buffers high-volume flow/device telemetry and flushes in batches."""

    def __init__(self, db_path: str | Path = ":memory:", batch_size: int = 100) -> None:
        self.batch_size = batch_size
        self._buffer: List[Dict[str, Any]] = []
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS ts_events (id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, payload_json TEXT)"
        )
        self._conn.commit()
        self.total_flushed: int = 0

    def write(self, kind: str, record: Dict[str, Any]) -> None:
        self._buffer.append({"kind": kind, "record": record})
        if len(self._buffer) >= self.batch_size:
            self.flush()

    def flush(self) -> int:
        if not self._buffer:
            return 0
        rows = [(item["kind"], json.dumps(item["record"])) for item in self._buffer]
        self._conn.executemany("INSERT INTO ts_events (kind, payload_json) VALUES (?, ?)", rows)
        self._conn.commit()
        count = len(rows)
        self.total_flushed += count
        self._buffer.clear()
        return count

    def close(self) -> None:
        self.flush()
        self._conn.close()
