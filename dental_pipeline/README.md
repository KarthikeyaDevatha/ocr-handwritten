# Dental Records → Excel (starter pipeline)

A hybrid **VLM + human-in-the-loop** pipeline that turns folders of scanned
handwritten dental records into a verified Excel workbook. It implements the
blueprint's architecture: gentle preprocessing, VLM extraction with
**self-consistency** sampling, **derived** per-field confidence (not the model's
self-report), **field-specific routing** to auto/review/manual, a Streamlit
review UI, and an audited Excel export.

> This folder is **isolated** from the repo's math-OCR "Adaptive OCR Agent v2.1".
> It shares nothing with it.

## Pipeline

```
ingest (PDF→images)  →  preprocess (deskew/CLAHE/quality-gate)
   →  extract (VLM, N self-consistency samples)  →  consensus (per-field vote)
   →  validate (phone/date/age rules + routing)  →  SQLite staging
   →  Streamlit review UI  →  Excel (Master + per-year + Needs-Review)
```

| Module | Role |
|--------|------|
| `ingest.py` | Walk PDF folders, rasterize pages (PyMuPDF), stable `page_id`. |
| `preprocess.py` | Deskew, CLAHE, light denoise; blur/blank/faint quality gate. |
| `extract.py` | `MockBackend` (default) / `GeminiBackend`; returns an array of records. |
| `consensus.py` | Majority-vote each field across samples → agreement ratio. |
| `validate.py` | Phone/date/age/gender rules, derived confidence, auto/review/manual routing. |
| `store.py` | SQLite staging + idempotent `processed_pages`. |
| `review_app.py` | Streamlit crop-beside-fields verification UI. |
| `export.py` | Excel master + per-year + needs-review, confidence colour-coding. |
| `pipeline.py` | Orchestrator + CLI (`run` / `demo` / `export` / `stats`). |
| `audit.py` | Append-only JSONL lineage log. |

## Quickstart (no API key, no PDFs)

```bash
# from the repo root, using the project venv
./.venv/bin/pip install -r dental_pipeline/requirements.txt   # first time

# 1) seed mock records
./.venv/bin/python -m dental_pipeline.pipeline demo

# 2) launch the review UI (crop ◄► editable fields)
./.venv/bin/streamlit run dental_pipeline/review_app.py

# 3) export the workbook
./.venv/bin/python -m dental_pipeline.pipeline export
```

The mock backend deliberately jitters the phone number across samples, so you
will see phones routed to **human review** while stable fields auto-accept —
exactly the blueprint's behavior.

## Real extraction (Gemini)

```bash
cp dental_pipeline/.env.example dental_pipeline/.env   # then set GEMINI_API_KEY
# in .env: DENTAL_BACKEND=gemini

./.venv/bin/python -m dental_pipeline.pipeline run /path/to/pdf/folder
```

`run` is idempotent — already-processed pages are skipped, so a crashed batch
resumes cleanly.

## Confidence & routing (what gets human eyes)

Confidence is **derived** from (agreement across samples × validation-rule pass),
never from a model's self-reported score. Routing is **per field**:

- **Phone / Alternate** — human-by-default. Auto-accept only on *perfect*
  sample agreement **and** valid Indian-mobile format; otherwise review; illegible → manual.
- **Name** — auto ≥ 97, review 85–97, else manual.
- **Dates** — auto ≥ 92 and within the clinic year window, else review/manual.
- **Notes/Treatment** — lenient.

Gates live in `config.py:FIELD_GATES` and the phone/name special-cases in
`validate.py:route_field`.

## Compliance note (don't skip)

Under India's **DPDP Act 2023**, repurposing old patient numbers for *marketing*
generally needs a lawful basis/consent. Digitizing for clinical recall/records is
far safer. Use an API tier with **data retention / training disabled** for patient
data, restrict DB access, and keep the audit log (`dental_data/audit.jsonl`).

## What's intentionally left as extension points

- **Cross-model consensus** (Claude/GPT as a 2nd opinion) — `extract.py` has the
  backend interface; wire a second backend into `consensus.py`.
- **True per-record crops** — the starter saves the whole page as the crop;
  swap in the VLM's per-record bounding boxes.
- **Postgres + Prefect/Dagster** — `store.py` is SQLite; the DSN is the only thing
  to change for ≥10k scale.
```
