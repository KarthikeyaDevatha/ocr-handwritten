"""Stage 7 - EXPORT. Write the staged register rows to an Excel workbook with:
  * a Master sheet (one row per register entry),
  * a Needs-Review sheet (everything not auto-accepted),
  * a Summary sheet (confidence bands + totals),
  * confidence-based colour coding on the overall-confidence column.

Columns follow the register spec -- Name | Age | Gender | Phone Number | Area |
Status | Confidence -- plus per-field confidence and lineage columns, and the
verification status so nobody trusts an unverified phone by accident."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd

from . import config, store
from .schema import EXTRACTABLE_FIELDS, PatientRecord, VerificationStatus


def record_to_row(rec: PatientRecord) -> dict:
    row: dict = {"patient_id": rec.patient_id}
    for f in EXTRACTABLE_FIELDS:
        fv = rec.field(f)
        row[f] = fv.value
        row[f"{f}_conf"] = fv.field_conf
    row.update(
        {
            "overall_confidence": rec.overall_confidence,
            "verification_status": rec.verification_status.value,
            "flags": "; ".join(rec.flags),
            "source_file": rec.source_file_name,
            "source_page": rec.source_page_number,
            "crop_path": rec.crop_path,
            "extraction_model": rec.extraction_model,
            "extracted_at": rec.extracted_at,
            "reviewed_by": rec.reviewed_by,
            "reviewed_at": rec.reviewed_at,
        }
    )
    return row


def _ordered_columns(df: pd.DataFrame) -> list[str]:
    lead = ["patient_id"]
    for f in EXTRACTABLE_FIELDS:
        lead += [f, f"{f}_conf"]
    tail = [c for c in df.columns if c not in lead]
    return [c for c in lead if c in df.columns] + tail


def _colour_confidence(worksheet, df: pd.DataFrame) -> None:
    """Red < 70, amber 70-89, green >= 90 on the overall_confidence column."""
    from openpyxl.styles import PatternFill

    if "overall_confidence" not in df.columns:
        return
    col_idx = list(df.columns).index("overall_confidence") + 1
    fills = {
        "red": PatternFill("solid", fgColor="F4CCCC"),
        "amber": PatternFill("solid", fgColor="FFF2CC"),
        "green": PatternFill("solid", fgColor="D9EAD3"),
    }
    for r, val in enumerate(df["overall_confidence"].tolist(), start=2):
        cell = worksheet.cell(row=r, column=col_idx)
        try:
            v = int(val)
        except (TypeError, ValueError):
            continue
        cell.fill = fills["green"] if v >= 90 else fills["amber"] if v >= 70 else fills["red"]


def _confidence_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Confidence bands per the register spec + verification-status totals."""
    bands = [
        ("98-100% (perfectly readable)", 98, 100),
        ("90-97% (minor ambiguity)", 90, 97),
        ("80-89% (one unclear char)", 80, 89),
        ("70-79% (multiple unclear)", 70, 79),
        ("below 70% (human review required)", 0, 69),
    ]
    rows = []
    conf = df["overall_confidence"] if "overall_confidence" in df.columns else pd.Series([], dtype=int)
    for label, lo, hi in bands:
        rows.append({"Band": label, "Records": int(((conf >= lo) & (conf <= hi)).sum())})
    rows.append({"Band": "— TOTAL EXTRACTED —", "Records": int(len(df))})
    if "verification_status" in df.columns:
        for status, n in df["verification_status"].value_counts().items():
            rows.append({"Band": f"status: {status}", "Records": int(n)})
    return pd.DataFrame(rows)


def export_excel(db_path=None, out_path: Optional[Path] = None) -> Path:
    out_path = Path(out_path or config.EXPORT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = store.list_records(worst_first=True, db_path=db_path)
    rows = [record_to_row(r) for r in records]
    master = pd.DataFrame(rows)
    master = master[_ordered_columns(master)] if not master.empty else master

    review_statuses = {
        VerificationStatus.REVIEW.value,
        VerificationStatus.MANUAL.value,
        VerificationStatus.PENDING.value,
    }

    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        master.to_excel(writer, sheet_name="Master", index=False)
        if not master.empty:
            _colour_confidence(writer.sheets["Master"], master)

        if not master.empty and "verification_status" in master.columns:
            needs = master[master["verification_status"].isin(review_statuses)]
        else:
            needs = master
        needs.to_excel(writer, sheet_name="Needs-Review", index=False)
        if not needs.empty:
            _colour_confidence(writer.sheets["Needs-Review"], needs)

        _confidence_summary(master).to_excel(writer, sheet_name="Summary", index=False)

    return out_path
