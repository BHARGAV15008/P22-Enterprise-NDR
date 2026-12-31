"""
Delta Sync Engine & Embedded SQLite Store for Web + Desktop Offline-First Sync.

Tracks every record with:
- id
- user_id
- entity_type
- payload (JSON)
- updated_at (UTC ISO-8601)
- version (monotonic counter)
- is_deleted (soft-delete tombstone)

Resolves concurrent offline/online edits using server-authoritative
Last-Write-Wins (LWW) + field-level dict merge.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class SyncRecord:
    id: str
    user_id: str
    entity_type: str
    payload: Dict[str, Any]
    updated_at: str = field(default_factory=_utc_now_iso)
    version: int = 1
    is_deleted: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "user_id": self.user_id,
            "entity_type": self.entity_type,
            "payload": self.payload,
            "updated_at": self.updated_at,
            "version": self.version,
            "is_deleted": self.is_deleted,
        }


class SQLiteDeltaStore:
    """Embedded SQLite persistence for delta-synced records."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sync_records (
                id TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                entity_type TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                version INTEGER NOT NULL,
                is_deleted INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_sync_user_updated ON sync_records (user_id, updated_at)")
        self._conn.commit()

    def get(self, record_id: str) -> Optional[SyncRecord]:
        row = self._conn.execute("SELECT * FROM sync_records WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            return None
        return SyncRecord(
            id=row["id"],
            user_id=row["user_id"],
            entity_type=row["entity_type"],
            payload=json.loads(row["payload_json"]),
            updated_at=row["updated_at"],
            version=int(row["version"]),
            is_deleted=bool(row["is_deleted"]),
        )

    def upsert(self, rec: SyncRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO sync_records (id, user_id, entity_type, payload_json, updated_at, version, is_deleted)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                user_id = excluded.user_id,
                entity_type = excluded.entity_type,
                payload_json = excluded.payload_json,
                updated_at = excluded.updated_at,
                version = excluded.version,
                is_deleted = excluded.is_deleted
            """,
            (
                rec.id,
                rec.user_id,
                rec.entity_type,
                json.dumps(rec.payload),
                rec.updated_at,
                rec.version,
                1 if rec.is_deleted else 0,
            ),
        )
        self._conn.commit()

    def query_since(self, user_id: Optional[str] = None, since_iso: Optional[str] = None) -> List[SyncRecord]:
        sql = "SELECT * FROM sync_records WHERE 1=1"
        params: List[Any] = []
        if user_id:
            sql += " AND user_id = ?"
            params.append(user_id)
        if since_iso:
            sql += " AND updated_at > ?"
            params.append(since_iso)
        sql += " ORDER BY updated_at ASC"
        rows = self._conn.execute(sql, params).fetchall()
        return [
            SyncRecord(
                id=r["id"],
                user_id=r["user_id"],
                entity_type=r["entity_type"],
                payload=json.loads(r["payload_json"]),
                updated_at=r["updated_at"],
                version=int(r["version"]),
                is_deleted=bool(r["is_deleted"]),
            )
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()


class DeltaSyncService:
    """Bi-directional delta sync with LWW + field-level merge conflict resolution."""

    def __init__(self, store: Optional[SQLiteDeltaStore] = None) -> None:
        self.store = store or SQLiteDeltaStore(":memory:")

    def push_deltas(self, changes: List[Dict[str, Any]]) -> Dict[str, Any]:
        applied: List[Dict[str, Any]] = []
        conflicts: List[Dict[str, Any]] = []

        for item in changes:
            rec_id = str(item["id"])
            user_id = str(item.get("user_id", "default"))
            entity_type = str(item.get("entity_type", "analyst_note"))
            incoming_payload = dict(item.get("payload") or {})
            incoming_ts = str(item.get("updated_at") or _utc_now_iso())
            incoming_ver = int(item.get("version", 1))
            is_deleted = bool(item.get("is_deleted", False))

            existing = self.store.get(rec_id)
            if existing is None:
                rec = SyncRecord(
                    id=rec_id,
                    user_id=user_id,
                    entity_type=entity_type,
                    payload=incoming_payload,
                    updated_at=incoming_ts,
                    version=max(1, incoming_ver),
                    is_deleted=is_deleted,
                )
                self.store.upsert(rec)
                applied.append(rec.to_dict())
            else:
                # Conflict resolution: field-level merge + LWW on overlapping keys
                merged_payload = dict(existing.payload)
                inc_dt = datetime.fromisoformat(incoming_ts.replace("Z", "+00:00"))
                ex_dt = datetime.fromisoformat(existing.updated_at.replace("Z", "+00:00"))
                if inc_dt >= ex_dt:
                    merged_payload.update(incoming_payload)
                    resolution = "lww_client_wins_merged"
                else:
                    # Keep existing keys, only add new keys from older offline edit
                    for k, v in incoming_payload.items():
                        if k not in merged_payload:
                            merged_payload[k] = v
                    conflicts.append({"id": rec_id, "resolution": "lww_server_wins_merged"})
                    resolution = "lww_server_wins_merged"

                rec = SyncRecord(
                    id=rec_id,
                    user_id=user_id,
                    entity_type=entity_type,
                    payload=merged_payload,
                    updated_at=incoming_ts if inc_dt >= ex_dt else existing.updated_at,
                    version=max(existing.version, incoming_ver) + 1,
                    is_deleted=is_deleted if inc_dt >= ex_dt else existing.is_deleted,
                )
                self.store.upsert(rec)
                applied.append({**rec.to_dict(), "resolution": resolution})

        return {"applied": applied, "conflicts": conflicts, "server_time": _utc_now_iso()}

    def pull_deltas(self, user_id: Optional[str] = None, since: Optional[str] = None) -> Dict[str, Any]:
        deltas = [r.to_dict() for r in self.store.query_since(user_id=user_id, since_iso=since)]
        return {"deltas": deltas, "count": len(deltas), "server_time": _utc_now_iso()}
