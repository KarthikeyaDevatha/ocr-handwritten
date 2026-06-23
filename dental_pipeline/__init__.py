"""Handwritten dental-records -> Excel digitization pipeline (starter).

A hybrid VLM + human-in-the-loop pipeline:

    ingest (PDF -> page images)
      -> preprocess (deskew / CLAHE / quality gate)
      -> extract (VLM, self-consistency sampling)
      -> consensus (per-field majority vote)
      -> validate (phone/date/age rules, field-specific routing)
      -> store (SQLite staging)
      -> human review UI (Streamlit)
      -> export (Excel master + per-year + needs-review sheets)

The default extraction backend is a deterministic MOCK so the whole pipeline
runs end-to-end with no API key and no PDFs (see ``pipeline.py demo``). Set
``DENTAL_BACKEND=gemini`` plus a ``GEMINI_API_KEY`` to use real Gemini.
"""

__version__ = "0.1.0"
