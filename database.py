"""SQLite persistence layer for deduplication, 24-hour rate limiting, and CSV export."""

from __future__ import annotations

import csv
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator, Literal

ApplicationStatus = Literal["SKIPPED", "DRAFTED", "SUBMITTED"]
VALID_STATUSES: tuple[ApplicationStatus, ...] = ("SKIPPED", "DRAFTED", "SUBMITTED")


@dataclass(frozen=True)
class ApplicationRecord:
    """Represents a single tracked internship application row."""

    internship_id: str
    company: str
    role: str
    url: str
    match_score: int
    reasoning: str
    status: ApplicationStatus
    created_at: str
    updated_at: str
    payout: str = ""
    duration: str = ""
    opportunity_type: str = "Internship"


class ApplicationDatabase:
    """Manages SQLite storage for evaluated and submitted internship applications."""

    def __init__(self, db_path: Path | str, csv_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path)
        self.csv_path = Path(csv_path) if csv_path is not None else self.db_path.with_suffix(".csv")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def init_db(self) -> None:
        """Create tables and indexes if they do not already exist."""
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS applications (
                    internship_id    TEXT PRIMARY KEY,
                    company          TEXT NOT NULL,
                    role             TEXT NOT NULL,
                    url              TEXT NOT NULL,
                    match_score      INTEGER NOT NULL,
                    reasoning        TEXT NOT NULL DEFAULT '',
                    status           TEXT NOT NULL CHECK (status IN ('SKIPPED', 'DRAFTED', 'SUBMITTED')),
                    created_at       TEXT NOT NULL,
                    updated_at       TEXT NOT NULL,
                    payout           TEXT NOT NULL DEFAULT '',
                    duration         TEXT NOT NULL DEFAULT '',
                    opportunity_type TEXT NOT NULL DEFAULT 'Internship'
                )
                """
            )
            existing_cols = {
                str(row["name"])
                for row in conn.execute("PRAGMA table_info(applications)").fetchall()
            }
            for col_name, col_def in (
                ("payout", "TEXT NOT NULL DEFAULT ''"),
                ("duration", "TEXT NOT NULL DEFAULT ''"),
                ("opportunity_type", "TEXT NOT NULL DEFAULT 'Internship'"),
            ):
                if col_name not in existing_cols:
                    conn.execute(
                        f"ALTER TABLE applications ADD COLUMN {col_name} {col_def}"
                    )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_applications_status_created
                ON applications (status, created_at)
                """
            )

    @staticmethod
    def _utc_now_iso() -> str:
        return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    def is_already_processed(self, internship_id: str) -> bool:
        """Return True if this internship_id has already been evaluated."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM applications WHERE internship_id = ? LIMIT 1",
                (internship_id,),
            ).fetchone()
        return row is not None

    def record_application(
        self,
        internship_id: str,
        company: str,
        role: str,
        url: str,
        match_score: int,
        reasoning: str,
        status: ApplicationStatus,
        created_at: str | None = None,
        payout: str = "",
        duration: str = "",
        opportunity_type: str = "Internship",
    ) -> None:
        """Insert a new application record, or update if internship_id exists."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")

        timestamp = created_at or self._utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO applications (
                    internship_id, company, role, url, match_score,
                    reasoning, status, created_at, updated_at,
                    payout, duration, opportunity_type
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(internship_id) DO UPDATE SET
                    company = excluded.company,
                    role = excluded.role,
                    url = excluded.url,
                    match_score = excluded.match_score,
                    reasoning = excluded.reasoning,
                    status = excluded.status,
                    updated_at = excluded.updated_at,
                    payout = excluded.payout,
                    duration = excluded.duration,
                    opportunity_type = excluded.opportunity_type
                """,
                (
                    internship_id,
                    company,
                    role,
                    url,
                    match_score,
                    reasoning,
                    status,
                    timestamp,
                    timestamp,
                    payout,
                    duration,
                    opportunity_type,
                ),
            )
        self.export_csv()

    def update_status(self, internship_id: str, status: ApplicationStatus) -> None:
        """Update the status and updated_at timestamp for an existing record."""
        if status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {status}")

        now_iso = self._utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                UPDATE applications
                SET status = ?, updated_at = ?
                WHERE internship_id = ?
                """,
                (status, now_iso, internship_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"internship_id not found: {internship_id}")
        self.export_csv()

    def export_csv(self, csv_path: Path | str | None = None) -> Path:
        """Export all tracked applications to a CSV file for easy viewing."""
        target = Path(csv_path) if csv_path is not None else self.csv_path
        fieldnames = [
            "internship_id",
            "company",
            "role",
            "opportunity_type",
            "payout",
            "duration",
            "match_score",
            "sent",
            "status",
            "url",
            "updated_at",
        ]
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT internship_id, company, role, opportunity_type,
                       payout, duration, match_score, status, url, updated_at
                FROM applications
                ORDER BY updated_at DESC
                """
            ).fetchall()

        with target.open("w", newline="", encoding="utf-8-sig") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            for row in rows:
                status_val = str(row["status"])
                writer.writerow(
                    {
                        "internship_id": row["internship_id"],
                        "company": row["company"],
                        "role": row["role"],
                        "opportunity_type": row["opportunity_type"],
                        "payout": row["payout"],
                        "duration": row["duration"],
                        "match_score": row["match_score"],
                        "sent": "Yes" if status_val == "SUBMITTED" else "No",
                        "status": status_val,
                        "url": row["url"],
                        "updated_at": row["updated_at"],
                    }
                )
        return target

    def count_recent_applications(
        self,
        hours: int = 24,
        statuses: tuple[ApplicationStatus, ...] = ("SUBMITTED",),
    ) -> int:
        """Count applications matching `statuses` within the last `hours` hours."""
        if not statuses:
            return 0
        cutoff = (datetime.now(timezone.utc) - timedelta(hours=hours)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        placeholders = ", ".join("?" for _ in statuses)
        query = (
            f"SELECT COUNT(*) AS cnt FROM applications "
            f"WHERE status IN ({placeholders}) AND created_at >= ?"
        )
        with self._connect() as conn:
            row = conn.execute(query, (*statuses, cutoff)).fetchone()
        return int(row["cnt"]) if row is not None else 0

    def is_daily_cap_reached(self, cap: int = 50, hours: int = 24) -> bool:
        """Return True when the rolling 24-hour submitted count meets or exceeds `cap`."""
        return self.count_recent_applications(hours=hours, statuses=("SUBMITTED",)) >= cap

    def is_batch_cap_reached(
        self, batch_cap: int = 10, cooldown_hours: int = 2
    ) -> bool:
        """Return True when `batch_cap` applications were submitted within `cooldown_hours`."""
        return (
            self.count_recent_applications(hours=cooldown_hours, statuses=("SUBMITTED",))
            >= batch_cap
        )

    def get_summary_counts(self) -> dict[str, int]:
        """Return total counts grouped by status."""
        counts: dict[str, int] = {status: 0 for status in VALID_STATUSES}
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM applications GROUP BY status"
            ).fetchall()
        for row in rows:
            counts[str(row["status"])] = int(row["cnt"])
        counts["TOTAL"] = sum(counts.values())
        return counts
