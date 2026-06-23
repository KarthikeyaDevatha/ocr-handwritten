"""SQLite staging store.

Holds extracted records plus their status so the pipeline is resumable and the
review UI / export read from a single source of truth. Small enough for
SQLite at the 5k-50k scale in the blueprint; swap the DSN for Postgres later."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from typing import Iterator, Optional

from . import config
from .schema import PatientRecord, VerificationStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    record_id          TEXT PRIMARY KEY,
    patient_id         TEXT,
    status             TEXT,
    overall_confidence INTEGER,
    visit_year         INTEGER,
    source_file        TEXT,
    source_page        INTEGER,
    crop_path          TEXT,
    reviewed_by        TEXT,
    reviewed_at        TEXT,
    created_at         TEXT,
    record_json        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS processed_pages (
    page_id     TEXT PRIMARY KEY,
    source_file TEXT,
    source_page INTEGER,
    processed_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_records_status ON records(status);
CREATE INDEX IF NOT EXISTS idx_records_conf ON records(overall_confidence);
"""


@contextmanager
def connect(db_path=None) -> Iterator[sqlite3.Connection]:
    config.ensure_dirs()
    conn = sqlite3.connect(str(db_path or config.DB_PATH))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path=None) -> None:
    with connect(db_path) as conn:
        conn.executescript(_SCHEMA)


def _visit_year(rec: PatientRecord) -> Optional[int]:
    # Register rows carry no per-row date column; kept for schema stability.
    return None


def upsert_record(rec: PatientRecord, db_path=None) -> None:
    from .audit import now_iso

    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO records (record_id, patient_id, status, overall_confidence,
                visit_year, source_file, source_page, crop_path, reviewed_by,
                reviewed_at, created_at, record_json)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
            ON CONFLICT(record_id) DO UPDATE SET
                patient_id=excluded.patient_id,
                status=excluded.status,
                overall_confidence=excluded.overall_confidence,
                visit_year=excluded.visit_year,
                crop_path=excluded.crop_path,
                reviewed_by=excluded.reviewed_by,
                reviewed_at=excluded.reviewed_at,
                record_json=excluded.record_json
            """,
            (
                rec.record_id,
                rec.patient_id,
                rec.verification_status.value,
                rec.overall_confidence,
                _visit_year(rec),
                rec.source_file_name,
                rec.source_page_number,
                rec.crop_path,
                rec.reviewed_by,
                rec.reviewed_at,
                now_iso(),
                rec.model_dump_json(),
            ),
        )


def get_record(record_id: str, db_path=None) -> Optional[PatientRecord]:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT record_json FROM records WHERE record_id=?", (record_id,)
        ).fetchone()
    return PatientRecord.model_validate_json(row["record_json"]) if row else None


def list_records(
    statuses: Optional[list[str]] = None,
    worst_first: bool = True,
    db_path=None,
) -> list[PatientRecord]:
    """Return records, optionally filtered by status, worst-confidence first
    (and grouped by source file for reviewer context)."""
    q = "SELECT record_json FROM records"
    params: list = []
    if statuses:
        q += " WHERE status IN (%s)" % ",".join("?" * len(statuses))
        params = list(statuses)
    order = "ASC" if worst_first else "DESC"
    q += f" ORDER BY source_file, overall_confidence {order}"
    with connect(db_path) as conn:
        rows = conn.execute(q, params).fetchall()
    return [PatientRecord.model_validate_json(r["record_json"]) for r in rows]


def counts_by_status(db_path=None) -> dict[str, int]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT status, COUNT(*) n FROM records GROUP BY status"
        ).fetchall()
    return {r["status"]: r["n"] for r in rows}


def is_page_processed(page_id: str, db_path=None) -> bool:
    with connect(db_path) as conn:
        return (
            conn.execute(
                "SELECT 1 FROM processed_pages WHERE page_id=?", (page_id,)
            ).fetchone()
            is not None
        )


def mark_page_processed(page_id, source_file, source_page, db_path=None) -> None:
    from .audit import now_iso

    with connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO processed_pages VALUES (?,?,?,?)",
            (page_id, source_file, source_page, now_iso()),
        )
