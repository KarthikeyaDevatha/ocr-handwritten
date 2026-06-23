"""Stage 5 - VALIDATION + per-field confidence/routing for register rows.

Turns a consensed row (values + agreement) into a typed :class:`PatientRecord`:
  * normalize/validate phone, age, gender, status against hard rules,
  * derive each field's confidence from (agreement x rule-pass),
  * route every field to auto / review / manual via field-specific gates,
  * roll fields up into an overall status + flags.

Validation checks enforced (per the register spec):
  - every row has a name,        - age is numeric,
  - gender is M or F,            - phone is a likely 10-digit Indian mobile,
  - area is separated from status,  - status is only Old or New,
  - nothing is hallucinated (null stays null)."""
from __future__ import annotations

import hashlib
import re

from . import config
from .audit import now_iso
from .consensus import ConsensedRecord
from .schema import (
    EXTRACTABLE_FIELDS,
    FieldVal,
    Gender,
    PatientRecord,
    PatientStatus,
    VerificationStatus,
)

PHONE_RE = re.compile(r"^[6-9]\d{9}$")          # Indian 10-digit mobile
_FIELDS_WITH_RULES = {"phone_number", "age", "gender", "status"}
# Fields that should never be left empty (drive a missing value to manual).
_REQUIRED_FIELDS = {"name", "phone_number"}


# --- field-level rules ------------------------------------------------------
def normalize_phone(raw) -> str | None:
    if raw is None:
        return None
    # keep digits and '?' placeholders for uncertain digits
    cleaned = re.sub(r"[^\d?]", "", str(raw))
    if cleaned.isdigit():
        if len(cleaned) == 12 and cleaned.startswith("91"):
            cleaned = cleaned[2:]
        elif len(cleaned) == 11 and cleaned.startswith("0"):
            cleaned = cleaned[1:]
    return cleaned or None


def validate_phone(raw) -> tuple[bool, str | None]:
    digits = normalize_phone(raw)
    if digits and PHONE_RE.match(digits):
        return True, digits
    return False, digits


def validate_age(raw) -> tuple[bool, int | None]:
    try:
        age = int(re.sub(r"\D", "", str(raw)))
    except (ValueError, TypeError):
        return False, None
    return (0 <= age <= 120), age


def validate_gender(raw) -> tuple[bool, str | None]:
    if raw is None:
        return False, None
    g = str(raw).strip().upper()[:1]
    if g == "M":
        return True, Gender.M.value
    if g == "F":
        return True, Gender.F.value
    return False, Gender.UNKNOWN.value


# Known area abbreviations -> full names. Extend as more are observed.
_AREA_ALIASES = {
    "knr": "Karimnagar",
    "kmr": "Karimnagar",
    "hyd": "Hyderabad",
}


def normalize_area(raw) -> tuple[str | None, str | None]:
    """Return (normalized_area, raw_if_changed). If the written area is a known
    abbreviation (e.g. "KNR", "K.N.R") expand it; otherwise return it unchanged
    with ``None`` as the second item."""
    if raw is None:
        return None, None
    text = str(raw).strip()
    key = re.sub(r"[\s.]+", "", text).lower()
    if key in _AREA_ALIASES:
        return _AREA_ALIASES[key], text
    return text, None


def validate_status(raw) -> tuple[bool, str | None]:
    if raw is None:
        return False, None
    s = str(raw).strip().lower()
    if s.startswith("o"):
        return True, PatientStatus.OLD.value
    if s.startswith("n"):
        return True, PatientStatus.NEW.value
    return False, None


def _apply_rule(field: str, value):
    """Return (normalized_value, rule_ok|None)."""
    if field == "phone_number":
        ok, norm = validate_phone(value)
        return (norm if norm is not None else value), ok
    if field == "age":
        ok, age = validate_age(value)
        return (age if age is not None else value), ok
    if field == "gender":
        ok, g = validate_gender(value)
        return g, ok
    if field == "status":
        ok, s = validate_status(value)
        return (s if s is not None else value), ok
    return value, None  # name, area: no hard rule


# --- confidence + routing ---------------------------------------------------
def _field_conf(agreement: float, rule_ok, has_value: bool) -> int:
    if not has_value:
        return 0
    base = int(round(agreement * 100))
    if rule_ok is True:
        base = min(100, base + 5)      # passing a hard rule corroborates
    elif rule_ok is False:
        base = min(base, 45)           # failing format caps trust hard
    return max(0, min(100, base))


def route_field(field: str, conf: int, rule_ok, agreement: float, has_value: bool) -> str:
    auto, review_floor = config.FIELD_GATES[field]

    # Phone: human-by-default. Auto only on perfect agreement + valid format.
    if field == "phone_number":
        if not has_value:
            return "manual"
        if rule_ok and agreement >= 0.999:
            return "auto"
        if rule_ok:
            return "review"
        return "manual"

    if not has_value:
        return "manual" if field in _REQUIRED_FIELDS else "review"
    if rule_ok is False:
        return "manual"
    if conf >= auto:
        return "auto"
    if conf >= review_floor:
        return "review"
    return "manual"


# --- assembly ---------------------------------------------------------------
def _patient_id(rec: PatientRecord) -> str:
    seed = f"{rec.name.value}|{rec.phone_number.value}|{rec.source_file_name}|{rec.source_page_number}|{rec.record_index}"
    return f"P-{hashlib.sha1(seed.encode()).hexdigest()[:8]}"


def build_record(
    consensed: ConsensedRecord,
    *,
    source_file: str,
    page_no: int,
    record_index: int,
    page_id: str,
    crop_path: str | None,
    model: str,
    extra_flags: list[str] | None = None,
) -> PatientRecord:
    rec = PatientRecord(
        record_id=f"{page_id}:{record_index}",
        source_file_name=source_file,
        source_page_number=page_no,
        record_index=record_index,
        crop_path=crop_path,
        extraction_model=model,
        extracted_at=now_iso(),
        flags=list(extra_flags or []),
    )

    statuses: list[str] = []
    confs: list[int] = []
    for field in EXTRACTABLE_FIELDS:
        cell = consensed.get(field, {"value": None, "alternates": [], "agreement": 0.0})
        value, rule_ok = _apply_rule(field, cell.get("value"))
        alternates = list(cell.get("alternates", []))

        # Expand known area abbreviations (KNR -> Karimnagar); preserve the raw
        # reading as an alternate and flag it for the audit trail.
        if field == "area" and value:
            norm, raw = normalize_area(value)
            if raw is not None:
                value = norm
                if raw not in alternates:
                    alternates.append(raw)
                rec.flags.append(f"area_normalized:{raw}->{norm}")

        has_value = value not in (None, "")
        agreement = float(cell.get("agreement", 0.0))
        conf = _field_conf(agreement, rule_ok, has_value)
        routed = route_field(field, conf, rule_ok, agreement, has_value)

        setattr(
            rec,
            field,
            FieldVal(
                value=value,
                alternates=alternates,
                field_conf=conf,
                agreement=agreement,
                rule_ok=rule_ok,
                routed_to=routed,
            ),
        )
        statuses.append(routed)
        confs.append(conf)

        # field-specific flags
        if field == "phone_number" and routed != "auto":
            rec.flags.append("phone_requires_human")
            if rule_ok is False:
                rec.flags.append("phone_format_invalid")
        if rule_ok is False and field in ("age", "gender", "status"):
            rec.flags.append(f"{field}_invalid")
        if not has_value and field in _REQUIRED_FIELDS:
            rec.flags.append(f"{field}_illegible")

    rec.overall_confidence = int(round(sum(confs) / len(confs))) if confs else 0

    # roll-up status
    if "manual" in statuses:
        rec.verification_status = VerificationStatus.MANUAL
    elif "review" in statuses:
        rec.verification_status = VerificationStatus.REVIEW
    else:
        rec.verification_status = VerificationStatus.AUTO

    rec.patient_id = _patient_id(rec)
    return rec
