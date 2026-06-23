"""Stage 3+4 - SEGMENT + AI EXTRACTION for handwritten dental registers.

A backend takes a (preprocessed) page image and returns an ARRAY of register
rows. The model does the row segmentation and respects the strict 5-column
layout: Name | Age/Gender | Phone | Area | Status(Old/New).

Each field is returned as ``{"value": ..., "alternates": [...]}``; the model
returns ``null`` for genuinely illegible fields instead of guessing, and lists
alternate readings for ambiguous phone digits.

Backends:
  * MockBackend   - deterministic synthetic output; no API key, no PDF needed.
  * GeminiBackend - real Google Gemini via ``google-genai`` (lazy imported).

Confidence is NOT taken from the model's self-report; it is derived downstream
in consensus.py from agreement across samples + validation rules."""
from __future__ import annotations

import io
import json
from abc import ABC, abstractmethod
from typing import Optional

import numpy as np

from . import config
from .schema import EXTRACTABLE_FIELDS

# Raw record = {field_name: {"value": Any|None, "alternates": [str, ...]}}
RawRecord = dict[str, dict]

EXTRACTION_PROMPT = """You are a senior medical-records digitization specialist
extracting rows from a HANDWRITTEN dental clinic daily patient register.

Each row follows a STRICT 5-column structure. Do NOT guess the structure:
  COLUMN 1 = Name              (e.g. "Padma", "A. Mallamma", "Nithin Reddy")
  COLUMN 2 = Age/Gender        (e.g. "30/F", "42/M") -> split into age + gender
  COLUMN 3 = Phone Number      (usually a 10-digit Indian mobile, digits only)
  COLUMN 4 = Area/Village/Locality (e.g. "Karimnagar", "Peddakurvapalli")
  COLUMN 5 = Status            (ONLY "Old" or "New")

Return a JSON ARRAY, one object per row, top-to-bottom. Each object has EXACTLY
these keys, each mapping to {"value": <string|number|null>, "alternates": [<string>...]}:
  name, age, gender, phone_number, area, status

Rules:
- Respect column boundaries. NEVER merge fields (e.g. "Old"/"New" belongs ONLY
  to status, never to area).
- Split Age/Gender: "30/F" -> age "30", gender "F". gender is "M", "F", or null.
- phone_number: digits only. If a digit is uncertain, put your best-guess full
  number in "value" and list alternate readings in "alternates". If a single
  digit is truly unreadable you may mark it with "?" inside "value".
- status: exactly "Old" or "New" (or null if unreadable).
- If a field is genuinely illegible, set "value" to null. NEVER invent data.

Return ONLY the JSON array, no prose, no markdown fences."""


def _blank_raw() -> RawRecord:
    return {f: {"value": None, "alternates": []} for f in EXTRACTABLE_FIELDS}


class ExtractionBackend(ABC):
    name: str = "base"

    @abstractmethod
    def extract(self, image: np.ndarray, sample_idx: int = 0) -> list[RawRecord]:
        """Return a list of raw register rows for one page image."""


# --------------------------------------------------------------------------- #
# Mock backend
# --------------------------------------------------------------------------- #
# Uses the examples from the register spec. One row's phone is jittered across
# self-consistency samples so the consensus layer derives a LOW confidence for
# it (driving that phone to human review) while stable rows auto-accept.
_MOCK_ROSTER = [
    {
        "name": "Padma",
        "age": "30",
        "gender": "F",
        "phone_options": ["9705641384", "9705641344", "9705641384"],  # jittered
        "area": "Peddakurvapalli",
        "status": "New",
    },
    {
        "name": "A. Mallamma",
        "age": "40",
        "gender": "F",
        "phone": "9848243084",
        "area": "Karimnagar",
        "status": "New",
    },
    {
        "name": "Nithin Reddy",
        "age": "28",
        "gender": "M",
        "phone": "7674931177",
        "area": "Medak",
        "status": "Old",
    },
]


class MockBackend(ExtractionBackend):
    """Deterministic synthetic register extractor (no API calls)."""

    name = "mock"

    def extract(self, image: np.ndarray, sample_idx: int = 0) -> list[RawRecord]:
        out: list[RawRecord] = []
        for person in _MOCK_ROSTER:
            rec = _blank_raw()
            for key in ("name", "age", "gender", "area", "status"):
                if key in person:
                    rec[key] = {"value": person[key], "alternates": []}
            if "phone_options" in person:
                opts = person["phone_options"]
                chosen = opts[sample_idx % len(opts)]
                rec["phone_number"] = {
                    "value": chosen,
                    "alternates": [o for o in dict.fromkeys(opts) if o != chosen],
                }
            else:
                rec["phone_number"] = {"value": person["phone"], "alternates": []}
            out.append(rec)
        return out


# --------------------------------------------------------------------------- #
# Gemini backend
# --------------------------------------------------------------------------- #
class GeminiBackend(ExtractionBackend):
    """Real Google Gemini backend. Requires ``pip install google-genai`` and a
    ``GEMINI_API_KEY``. Temperature is nudged per sample for self-consistency."""

    def __init__(self, model: Optional[str] = None):
        self.model = model or config.GEMINI_MODEL
        self.name = f"gemini:{self.model}"
        from google import genai  # lazy import

        if not config.GEMINI_API_KEY:
            raise RuntimeError("GEMINI_API_KEY is not set; cannot use GeminiBackend")
        self._client = genai.Client(api_key=config.GEMINI_API_KEY)

    def _encode_png(self, image: np.ndarray) -> bytes:
        from PIL import Image

        if image.ndim == 2:
            pil = Image.fromarray(image, mode="L")
        else:
            pil = Image.fromarray(image)
        buf = io.BytesIO()
        pil.save(buf, format="PNG")
        return buf.getvalue()

    def extract(self, image: np.ndarray, sample_idx: int = 0) -> list[RawRecord]:
        from google.genai import types

        png = self._encode_png(image)
        temperature = 0.0 if sample_idx == 0 else 0.4
        resp = self._client.models.generate_content(
            model=self.model,
            contents=[
                EXTRACTION_PROMPT,
                types.Part.from_bytes(data=png, mime_type="image/png"),
            ],
            config=types.GenerateContentConfig(
                temperature=temperature,
                response_mime_type="application/json",
            ),
        )
        return self._parse(resp.text)

    @staticmethod
    def _parse(text: str) -> list[RawRecord]:
        text = (text or "").strip()
        if text.startswith("```"):
            text = text.split("```", 2)[1].lstrip("json").strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            return []
        if isinstance(data, dict):
            data = [data]
        records: list[RawRecord] = []
        for item in data:
            rec = _blank_raw()
            for key in EXTRACTABLE_FIELDS:
                cell = item.get(key)
                if isinstance(cell, dict):
                    rec[key] = {
                        "value": cell.get("value"),
                        "alternates": [str(a) for a in cell.get("alternates", []) if a],
                    }
                elif cell is not None:
                    rec[key] = {"value": cell, "alternates": []}
            records.append(rec)
        return records


def get_backend(name: Optional[str] = None, model: Optional[str] = None) -> ExtractionBackend:
    name = (name or config.EXTRACTION_BACKEND).lower()
    if name == "mock":
        return MockBackend()
    if name == "gemini":
        return GeminiBackend(model=model)
    raise ValueError(f"unknown extraction backend: {name!r}")
