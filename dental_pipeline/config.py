"""Central configuration. Values are env-overridable so nothing is hard-coded
into the modules. See ``.env.example`` for the supported variables."""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = PACKAGE_ROOT.parent

try:  # optional, only needed to read a local .env file
    from dotenv import load_dotenv

    # Prefer dental_pipeline/.env, then fall back to a repo-root .env. This works
    # no matter which directory the CLI is launched from.
    load_dotenv(PACKAGE_ROOT / ".env")
    load_dotenv(PROJECT_ROOT / ".env")
    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional
    pass

# --- Paths -----------------------------------------------------------------
DATA_DIR = Path(os.getenv("DENTAL_DATA_DIR", PROJECT_ROOT / "dental_data"))
CROPS_DIR = DATA_DIR / "crops"
DB_PATH = Path(os.getenv("DENTAL_DB_PATH", DATA_DIR / "records.db"))
AUDIT_LOG = Path(os.getenv("DENTAL_AUDIT_LOG", DATA_DIR / "audit.jsonl"))
EXPORT_PATH = Path(os.getenv("DENTAL_EXPORT_PATH", DATA_DIR / "dental_records.xlsx"))

# --- Imaging ---------------------------------------------------------------
RASTER_DPI = int(os.getenv("DENTAL_DPI", "400"))        # 300 min; 400-600 for faded
MAX_LONG_EDGE = int(os.getenv("DENTAL_MAX_EDGE", "2000"))  # downscale before VLM
BLUR_MIN = float(os.getenv("DENTAL_BLUR_MIN", "40.0"))    # Laplacian variance gate

# --- Extraction ------------------------------------------------------------
EXTRACTION_BACKEND = os.getenv("DENTAL_BACKEND", "mock")  # mock | gemini
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_PRO_MODEL = os.getenv("GEMINI_PRO_MODEL", "gemini-2.5-pro")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", os.getenv("GOOGLE_API_KEY", ""))
SELF_CONSISTENCY_SAMPLES = int(os.getenv("DENTAL_SAMPLES", "3"))

# --- Validation ------------------------------------------------------------
# Clinic operating window for date sanity checks (a ~20-year span).
CLINIC_MIN_YEAR = int(os.getenv("DENTAL_MIN_YEAR", "2004"))
CLINIC_MAX_YEAR = int(os.getenv("DENTAL_MAX_YEAR", "2026"))

# Field-specific confidence gates: (auto_accept_threshold, review_floor).
# Anything below the review floor routes to manual transcription. Phone gets an
# extra hard rule in validate.py (human-by-default) beyond these numeric gates.
FIELD_GATES: dict[str, tuple[int, int]] = {
    "name":         (97, 85),
    "age":          (90, 75),
    "gender":       (90, 75),
    "phone_number": (98, 1),   # effectively human-by-default (see validate)
    "area":         (90, 75),
    "status":       (90, 75),
}


def ensure_dirs() -> None:
    """Create the data/crops directories if they do not exist yet."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
