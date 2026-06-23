"""Self-consistency consensus.

Run the extractor N times (slightly different temperature) and majority-vote
each field across samples. The agreement ratio is the *derived* trust signal --
disagreement on a field (classically: a phone digit) means low confidence and a
trip to human review, regardless of what the model claims about itself."""
from __future__ import annotations

from collections import Counter
from typing import Optional

from .extract import ExtractionBackend, RawRecord
from .schema import EXTRACTABLE_FIELDS

# Consensed field = {"value", "alternates", "agreement"}; record = field->cell
ConsensedRecord = dict[str, dict]


def run_self_consistency(
    backend: ExtractionBackend, image, n_samples: int
) -> list[list[RawRecord]]:
    return [backend.extract(image, sample_idx=i) for i in range(max(1, n_samples))]


def _norm(value) -> Optional[str]:
    if value is None:
        return None
    return str(value).strip()


def _vote_field(values: list, provided_alts: list[list[str]]) -> dict:
    norm = [_norm(v) for v in values]
    present = [v for v in norm if v not in (None, "")]
    if not present:
        return {"value": None, "alternates": [], "agreement": 0.0}
    counts = Counter(present)
    value, top = counts.most_common(1)[0]
    agreement = top / len(norm)  # fraction of ALL samples (incl. nulls) agreeing
    alts = {v for v in present if v != value}
    for lst in provided_alts:
        alts.update(a for a in lst if a and a != value)
    return {"value": value, "alternates": sorted(alts), "agreement": round(agreement, 3)}


def consense(samples: list[list[RawRecord]]) -> list[ConsensedRecord]:
    """Combine N samples into per-record consensed fields.

    Starter assumption: samples return records in the same order. If the record
    counts differ we fall back to the modal count and align by index, flagging
    nothing fancy -- segmentation disagreements are rare on single-patient pages
    and the human queue catches the rest."""
    if not samples:
        return []
    counts = Counter(len(s) for s in samples)
    n_records = counts.most_common(1)[0][0]
    n_samples = len(samples)

    out: list[ConsensedRecord] = []
    for idx in range(n_records):
        consensed: ConsensedRecord = {}
        for field in EXTRACTABLE_FIELDS:
            values, alts = [], []
            for sample in samples:
                cell = sample[idx][field] if idx < len(sample) else {"value": None}
                values.append(cell.get("value"))
                alts.append(cell.get("alternates", []) or [])
            # pad to n_samples so agreement denominator is consistent
            while len(values) < n_samples:
                values.append(None)
            consensed[field] = _vote_field(values, alts)
        out.append(consensed)
    return out
