from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class ApplicationStorage:
    """SQLite persistence for tracking processed and applied vacancies."""

    def __init__(self, db_path: str | Path = "data/applications.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS applications (
                vacancy_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                company TEXT NOT NULL,
                url TEXT NOT NULL,
                salary TEXT,
                query TEXT,
                status TEXT NOT NULL,
                cover_letter TEXT,
                error_message TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ApplicationStorage:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def is_processed(self, vacancy_id: str) -> bool:
        """Return True if vacancy already has a terminal status (not retryable)."""
        row = self._conn.execute(
            "SELECT status FROM applications WHERE vacancy_id = ?",
            (str(vacancy_id),),
        ).fetchone()
        if row is None:
            return False
        status = str(row["status"])
        if status in ("error", "skipped_user") or status.startswith("filtered:"):
            return False
        return True

    def record(
        self,
        *,
        vacancy_id: str,
        title: str,
        company: str,
        url: str,
        salary: str,
        query: str,
        status: str,
        cover_letter: str | None = None,
        error_message: str | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        self._conn.execute(
            """
            INSERT INTO applications (
                vacancy_id, title, company, url, salary, query,
                status, cover_letter, error_message, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(vacancy_id) DO UPDATE SET
                status = excluded.status,
                cover_letter = COALESCE(excluded.cover_letter, applications.cover_letter),
                error_message = excluded.error_message,
                updated_at = excluded.updated_at
            """,
            (
                str(vacancy_id),
                title,
                company,
                url,
                salary,
                query,
                status,
                cover_letter,
                error_message,
                now,
                now,
            ),
        )
        self._conn.commit()

    def count_applied_today(self) -> int:
        today_prefix = datetime.now(timezone.utc).date().isoformat()
        row = self._conn.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM applications
            WHERE status = 'applied' AND updated_at LIKE ?
            """,
            (f"{today_prefix}%",),
        ).fetchone()
        return int(row["cnt"]) if row else 0

    def get_stats(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM applications GROUP BY status"
        ).fetchall()
        stats = {row["status"]: int(row["cnt"]) for row in rows}
        stats["total"] = sum(stats.values())
        stats["applied_today"] = self.count_applied_today()
        return stats

    def get_recent(self, limit: int = 50, status: str | None = None) -> list[dict[str, Any]]:
        if status:
            rows = self._conn.execute(
                """
                SELECT vacancy_id, title, company, url, salary, query, status,
                       cover_letter, updated_at, error_message
                FROM applications
                WHERE status = ?
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (status, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT vacancy_id, title, company, url, salary, query, status,
                       cover_letter, updated_at, error_message
                FROM applications
                ORDER BY updated_at DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    def reconcile_applied(self, real_applied_ids: set[str]) -> int:
        """Mark locally-recorded 'applied' vacancies missing on hh.ru as 'error'."""
        rows = self._conn.execute(
            "SELECT vacancy_id FROM applications WHERE status = 'applied'"
        ).fetchall()
        missing = [
            str(row["vacancy_id"])
            for row in rows
            if str(row["vacancy_id"]) not in real_applied_ids
        ]
        if not missing:
            return 0
        now = datetime.now(timezone.utc).isoformat()
        reason = "Не найден в откликах на hh.ru (вероятно, отклонен hhcaptcha)"
        for vid in missing:
            self._conn.execute(
                """
                UPDATE applications
                SET status = 'error',
                    error_message = ?,
                    updated_at = ?
                WHERE vacancy_id = ?
                """,
                (reason, now, vid),
            )
        self._conn.commit()
        return len(missing)
