"""Pydantic schema for one row of a handwritten dental daily-register page.

Strict 5-column register structure:

    Name | Age/Gender | Phone | Area | Status(Old/New)

Age/Gender is split into separate ``age`` and ``gender`` fields. Every
extractable field is wrapped in :class:`FieldVal` so it carries its own value,
alternates (e.g. an ambiguous phone digit) and a *derived* per-field
confidence. Lineage/metadata fields are plain."""
from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field

# Fields extracted per register row (Age/Gender already split). These get
# per-field confidence + routing.
EXTRACTABLE_FIELDS: list[str] = [
    "name",
    "age",
    "gender",
    "phone_number",
    "area",
    "status",
]


class VerificationStatus(str, Enum):
    PENDING = "Pending"           # extracted, not yet routed
    AUTO = "Auto"                # auto-accepted (all fields cleared gates)
    REVIEW = "Review"            # queued for human review
    REVIEWED = "Reviewed"        # a human confirmed/corrected it
    MANUAL = "Manual"            # needs manual transcription (low conf)
    UNVERIFIABLE = "Unverifiable"  # truly illegible; honestly marked


class Gender(str, Enum):
    M = "M"
    F = "F"
    UNKNOWN = "Unknown"


class PatientStatus(str, Enum):
    OLD = "Old"
    NEW = "New"
    UNKNOWN = "Unknown"


class FieldVal(BaseModel):
    value: Optional[Any] = None
    alternates: list[str] = Field(default_factory=list)
    field_conf: int = 0                 # 0-100, DERIVED (not self-reported)
    agreement: float = 0.0              # 0-1 across self-consistency samples
    rule_ok: Optional[bool] = None      # None = no rule applies to this field
    routed_to: Optional[str] = None     # auto | review | manual


def _fv() -> FieldVal:
    return FieldVal()


class PatientRecord(BaseModel):
    # Stable internal key, e.g. "P-a1b2c3d4"
    patient_id: Optional[str] = None

    name: FieldVal = Field(default_factory=_fv)
    age: FieldVal = Field(default_factory=_fv)
    gender: FieldVal = Field(default_factory=_fv)
    phone_number: FieldVal = Field(default_factory=_fv)
    area: FieldVal = Field(default_factory=_fv)
    status: FieldVal = Field(default_factory=_fv)

    # --- lineage / audit ---------------------------------------------------
    record_id: Optional[str] = None        # primary key: "<page_id>:<idx>"
    source_file_name: Optional[str] = None
    source_page_number: Optional[int] = None
    record_index: int = 0
    crop_path: Optional[str] = None

    overall_confidence: int = 0
    flags: list[str] = Field(default_factory=list)
    verification_status: VerificationStatus = VerificationStatus.PENDING

    extraction_model: Optional[str] = None
    extracted_at: Optional[str] = None
    reviewed_by: Optional[str] = None
    reviewed_at: Optional[str] = None

    def field(self, name: str) -> FieldVal:
        return getattr(self, name)
