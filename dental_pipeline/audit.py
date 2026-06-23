"""Append-only structured audit log (JSON Lines).

Every meaningful event (page processed, record extracted, record reviewed) is
written as one JSON object per line so the full lineage of any record can be
reconstructed -- source -> model/prompt -> raw output -> reviewer -> final.
This is the DPDP-grade traceability the blueprint calls for."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from . import config


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def log_event(event: str, **fields: Any) -> None:
    """Append one audit entry. Never raises into the caller's hot path."""
    config.ensure_dirs()
    entry = {"ts": now_iso(), "event": event, **fields}
    try:
        with open(config.AUDIT_LOG, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    except Exception as exc:  # pragma: no cover - logging must not crash runs
        print(f"[audit] failed to write event {event!r}: {exc}")
