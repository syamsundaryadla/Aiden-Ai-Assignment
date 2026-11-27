"""SQLite persistence for saved prediction results.

Only the symptoms and predictions are stored. No names, emails or other
personal data. Ids are random UUIDs, so saved links cannot be guessed.
"""
from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS saved_results (
    id          TEXT PRIMARY KEY,
    created_at  TEXT NOT NULL,
    model_name  TEXT NOT NULL,
    payload     TEXT NOT NULL
)
"""


class ResultStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def save(self, payload: dict, model_name: str) -> dict:
        record_id = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(self._connect()) as conn, conn:  # parameterised queries only
            conn.execute(
                "INSERT INTO saved_results (id, created_at, model_name, payload) VALUES (?, ?, ?, ?)",
                (record_id, created_at, model_name, json.dumps(payload)),
            )
        return {"id": record_id, "created_at": created_at, "model_name": model_name, **payload}

    def get(self, record_id: str) -> dict | None:
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT * FROM saved_results WHERE id = ?", (record_id,)).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "created_at": row["created_at"], "model_name": row["model_name"],
                **json.loads(row["payload"])}
