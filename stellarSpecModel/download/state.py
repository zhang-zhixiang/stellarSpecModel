"""SQLite-backed persistent task queue for resumable spectral grid downloads."""

from __future__ import annotations

import json
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class TaskRecord:
    """One row from the SQLite ``tasks`` table."""

    task_id: str
    source: str
    url: str
    filename: str
    resolution: str
    params: dict[str, float]
    extra: dict[str, str]
    expected_size: int | None
    status: str
    retries: int
    error: str | None
    raw_path: str | None
    processed_entries: list[dict[str, Any]]
    updated_at: str


_SCHEMA = """
CREATE TABLE IF NOT EXISTS tasks (
    task_id              TEXT PRIMARY KEY,
    source               TEXT NOT NULL,
    url                  TEXT NOT NULL,
    filename             TEXT NOT NULL,
    resolution           TEXT NOT NULL,
    params_json          TEXT NOT NULL,
    extra_json           TEXT NOT NULL DEFAULT '{}',
    expected_size        INTEGER,
    status               TEXT NOT NULL DEFAULT 'pending',
    retries              INTEGER NOT NULL DEFAULT 0,
    error                TEXT,
    raw_path             TEXT,
    processed_paths_json TEXT,
    updated_at           TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tasks_status ON tasks(status);

CREATE TABLE IF NOT EXISTS run_meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


class TaskQueue:
    """Thread-safe SQLite task queue stored inside ``save_dir``.

    Tracks every remote file's URL, physical parameters, status
    (``pending`` / ``downloading`` / ``done`` / ``failed``), retry count,
    error message, and output paths so interrupted runs resume cleanly.
    """

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=30000;")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def __enter__(self) -> "TaskQueue":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ------------------------------------------------------------------
    # run metadata
    # ------------------------------------------------------------------
    def set_meta(self, mapping: Mapping[str, Any]) -> None:
        with self._lock:
            self._conn.executemany(
                "INSERT INTO run_meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                [(str(k), json.dumps(v, ensure_ascii=False)) for k, v in mapping.items()],
            )
            self._conn.commit()

    def get_meta(self) -> dict[str, Any]:
        with self._lock:
            rows = self._conn.execute("SELECT key, value FROM run_meta").fetchall()
        out: dict[str, Any] = {}
        for row in rows:
            try:
                out[row["key"]] = json.loads(row["value"])
            except json.JSONDecodeError:
                out[row["key"]] = row["value"]
        return out

    # ------------------------------------------------------------------
    # task lifecycle
    # ------------------------------------------------------------------
    def upsert_tasks(self, items: Sequence[Any], source: str) -> int:
        """Insert newly discovered tasks while preserving existing ``done`` state."""
        now = _utc_now()
        inserted = 0
        with self._lock:
            for item in items:
                params_json = json.dumps(dict(item.params), sort_keys=True)
                extra_json = json.dumps(dict(getattr(item, "extra", {}) or {}), sort_keys=True)
                cur = self._conn.execute(
                    """
                    INSERT INTO tasks (
                        task_id, source, url, filename, resolution,
                        params_json, extra_json, expected_size,
                        status, retries, error, raw_path, processed_paths_json, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending', 0, NULL, NULL, NULL, ?)
                    ON CONFLICT(task_id) DO UPDATE SET
                        url = excluded.url,
                        filename = excluded.filename,
                        resolution = excluded.resolution,
                        params_json = excluded.params_json,
                        extra_json = excluded.extra_json,
                        expected_size = COALESCE(excluded.expected_size, tasks.expected_size),
                        updated_at = CASE WHEN tasks.status = 'done' THEN tasks.updated_at ELSE excluded.updated_at END
                    """,
                    (
                        item.task_id,
                        source,
                        item.url,
                        item.filename,
                        item.resolution,
                        params_json,
                        extra_json,
                        item.expected_size,
                        now,
                    ),
                )
                if cur.rowcount:
                    inserted += 1
            self._conn.commit()
        return inserted

    def reset_interrupted(self) -> int:
        """Move stale ``downloading`` rows (from a previous crash/Ctrl+C) back to ``pending``."""
        now = _utc_now()
        with self._lock:
            cur = self._conn.execute(
                "UPDATE tasks SET status = 'pending', updated_at = ? WHERE status = 'downloading'",
                (now,),
            )
            self._conn.commit()
            return cur.rowcount

    def mark_downloading(self, task_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE tasks SET status = 'downloading', updated_at = ? WHERE task_id = ?",
                (_utc_now(), task_id),
            )
            self._conn.commit()

    def mark_done(
        self,
        task_id: str,
        *,
        raw_path: str | None = None,
        processed_entries: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        processed_json = (
            json.dumps(list(processed_entries), ensure_ascii=False)
            if processed_entries is not None
            else None
        )
        with self._lock:
            self._conn.execute(
                """
                UPDATE tasks
                SET status = 'done',
                    error = NULL,
                    raw_path = ?,
                    processed_paths_json = ?,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (raw_path, processed_json, _utc_now(), task_id),
            )
            self._conn.commit()

    def mark_failed(self, task_id: str, error: str) -> None:
        with self._lock:
            self._conn.execute(
                """
                UPDATE tasks
                SET status = 'failed',
                    retries = retries + 1,
                    error = ?,
                    updated_at = ?
                WHERE task_id = ?
                """,
                (str(error)[:1000], _utc_now(), task_id),
            )
            self._conn.commit()

    def mark_pending(self, task_id: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE tasks SET status = 'pending', updated_at = ? WHERE task_id = ?",
                (_utc_now(), task_id),
            )
            self._conn.commit()

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    def _row_to_record(self, row: sqlite3.Row) -> TaskRecord:
        processed = []
        if row["processed_paths_json"]:
            try:
                processed = json.loads(row["processed_paths_json"])
            except json.JSONDecodeError:
                processed = []
        return TaskRecord(
            task_id=row["task_id"],
            source=row["source"],
            url=row["url"],
            filename=row["filename"],
            resolution=row["resolution"],
            params={k: float(v) for k, v in json.loads(row["params_json"]).items()},
            extra=dict(json.loads(row["extra_json"] or "{}")),
            expected_size=row["expected_size"],
            status=row["status"],
            retries=int(row["retries"]),
            error=row["error"],
            raw_path=row["raw_path"],
            processed_entries=processed,
            updated_at=row["updated_at"],
        )

    def get_runnable(
        self,
        *,
        task_ids: Sequence[str] | None = None,
        max_retries: int | None = None,
    ) -> list[TaskRecord]:
        """Return ``pending`` and retryable ``failed`` tasks."""
        sql = "SELECT * FROM tasks WHERE status IN ('pending', 'failed')"
        params: list[Any] = []
        if max_retries is not None:
            sql += " AND (status = 'pending' OR retries < ?)"
            params.append(int(max_retries))
        if task_ids is not None:
            id_set = set(task_ids)
        else:
            id_set = None
        sql += " ORDER BY task_id"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        records = [self._row_to_record(r) for r in rows]
        if id_set is not None:
            records = [r for r in records if r.task_id in id_set]
        return records

    def get_unfinished(
        self,
        *,
        include_failed: bool = True,
        resolution: str | None = None,
    ) -> list[TaskRecord]:
        statuses = ("pending", "downloading", "failed") if include_failed else ("pending", "downloading")
        placeholders = ",".join("?" for _ in statuses)
        sql = f"SELECT * FROM tasks WHERE status IN ({placeholders})"
        params: list[Any] = list(statuses)
        if resolution is not None:
            sql += " AND resolution = ?"
            params.append(resolution)
        sql += " ORDER BY task_id"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_done(self, *, resolution: str | None = None) -> list[TaskRecord]:
        sql = "SELECT * FROM tasks WHERE status = 'done'"
        params: list[Any] = []
        if resolution is not None:
            sql += " AND resolution = ?"
            params.append(resolution)
        sql += " ORDER BY task_id"
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_failed(self, limit: int = 20) -> list[TaskRecord]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM tasks WHERE status = 'failed' ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def summary(self, *, task_ids: Sequence[str] | None = None) -> dict[str, int]:
        counts = {"total": 0, "done": 0, "pending": 0, "downloading": 0, "failed": 0}
        if task_ids is None:
            with self._lock:
                rows = self._conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM tasks GROUP BY status"
                ).fetchall()
            for row in rows:
                status = row["status"]
                cnt = int(row["cnt"])
                counts["total"] += cnt
                if status in counts:
                    counts[status] = cnt
            return counts

        id_set = set(task_ids)
        with self._lock:
            rows = self._conn.execute("SELECT task_id, status FROM tasks").fetchall()
        for row in rows:
            if row["task_id"] not in id_set:
                continue
            status = row["status"]
            counts["total"] += 1
            if status in counts:
                counts[status] += 1
        return counts
