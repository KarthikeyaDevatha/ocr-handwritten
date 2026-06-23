"""Orchestrator + CLI.

Subcommands:
  run    <input>   ingest PDFs -> preprocess -> extract -> validate -> store
  demo             seed mock records (no PDFs / no API key) to try the UI
  export           write the Excel workbook
  stats            print counts by verification status

The run is idempotent: pages already in ``processed_pages`` are skipped, so a
crashed batch resumes cleanly.

Usage:
  python -m dental_pipeline.pipeline demo
  python -m dental_pipeline.pipeline run /path/to/pdfs --backend gemini
  python -m dental_pipeline.pipeline export
  python -m dental_pipeline.pipeline stats
"""
from __future__ import annotations

import argparse
from pathlib import Path

from . import config, store
from .audit import log_event
from .consensus import consense, run_self_consistency
from .extract import get_backend
from .validate import build_record


# --------------------------------------------------------------------------- #
# crop helpers
# --------------------------------------------------------------------------- #
def _save_page_crop(gray, page_id: str, idx: int) -> str:
    """Persist the (preprocessed) page as the record crop for the review UI.
    A production build would crop to the VLM-returned per-record bounding box;
    the starter saves the whole page."""
    from PIL import Image

    config.ensure_dirs()
    path = config.CROPS_DIR / f"{page_id}_{idx}.png"
    Image.fromarray(gray).save(path)
    return str(path)


def _render_demo_crop(raw_text: str, page_id: str, idx: int) -> str:
    """Render a synthetic 'handwritten' crop so the demo UI has something to
    show beside the editable fields."""
    from PIL import Image, ImageDraw

    config.ensure_dirs()
    img = Image.new("L", (560, 150), color=245)
    draw = ImageDraw.Draw(img)
    y = 12
    for line in raw_text.splitlines():
        draw.text((12, y), line, fill=40)
        y += 22
    path = config.CROPS_DIR / f"{page_id}_{idx}.png"
    img.save(path)
    return str(path)


# --------------------------------------------------------------------------- #
# core per-page processing (shared by run + uploads)
# --------------------------------------------------------------------------- #
def process_page(rgb, source_file, page_no, page_id, backend, db_path=None, samples_n=None):
    """Preprocess one page image, extract with self-consistency, validate and
    store every record found. Returns ``(records, quality_ok, reason)``."""
    from .preprocess import enhance, quality_gate

    samples_n = samples_n or config.SELF_CONSISTENCY_SAMPLES
    gray = enhance(rgb)
    ok, reason, metrics = quality_gate(gray)
    extra_flags = [] if ok else [f"image_quality:{reason}"]
    if not ok:
        log_event(
            "page_quality_flag",
            page_id=page_id,
            source_file=source_file,
            page=page_no,
            reason=reason,
            metrics=metrics,
        )

    samples = run_self_consistency(backend, gray, samples_n)
    consensed = consense(samples)

    records = []
    for idx, cons in enumerate(consensed):
        crop = _save_page_crop(gray, page_id, idx)
        rec = build_record(
            cons,
            source_file=source_file,
            page_no=page_no,
            record_index=idx,
            page_id=page_id,
            crop_path=crop,
            model=backend.name,
            extra_flags=extra_flags,
        )
        store.upsert_record(rec, db_path)
        log_event(
            "record_extracted",
            record_id=rec.record_id,
            patient_id=rec.patient_id,
            status=rec.verification_status.value,
            overall_confidence=rec.overall_confidence,
            flags=rec.flags,
            model=backend.name,
        )
        records.append(rec)

    store.mark_page_processed(page_id, source_file, page_no, db_path)
    return records, ok, reason


# --------------------------------------------------------------------------- #
# run (folder of PDFs)
# --------------------------------------------------------------------------- #
def run(input_path: str, backend_name: str | None = None, db_path=None) -> dict:
    from .ingest import iter_pdfs, rasterize_pdf

    store.init_db(db_path)
    backend = get_backend(backend_name)

    pdfs = iter_pdfs(input_path)
    stats = {"pdfs": len(pdfs), "pages": 0, "skipped": 0, "records": 0, "flagged_pages": 0}
    log_event("run_start", input=str(input_path), backend=backend.name, pdfs=len(pdfs))

    for pdf in pdfs:
        for page in rasterize_pdf(pdf):
            if store.is_page_processed(page.page_id, db_path):
                stats["skipped"] += 1
                continue
            stats["pages"] += 1
            records, ok, _ = process_page(
                page.image, page.source_file, page.page_no, page.page_id, backend, db_path
            )
            stats["records"] += len(records)
            if not ok:
                stats["flagged_pages"] += 1

    log_event("run_end", **stats)
    return stats


# --------------------------------------------------------------------------- #
# run_uploads (in-memory files from the review UI)
# --------------------------------------------------------------------------- #
def run_uploads(files, backend_name=None, db_path=None) -> dict:
    """Ingest uploaded files -- a list of ``(filename, bytes)``. PDFs are
    rasterized page-by-page; images are treated as a single page each."""
    from .ingest import image_bytes_to_page, rasterize_pdf_bytes

    store.init_db(db_path)
    backend = get_backend(backend_name)
    stats = {"files": len(files), "pages": 0, "skipped": 0, "records": 0,
             "flagged_pages": 0, "errors": []}
    log_event("upload_start", backend=backend.name, files=[f for f, _ in files])

    for filename, data in files:
        ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
        try:
            if ext == "pdf":
                pages = list(rasterize_pdf_bytes(data, filename))
            else:
                pages = [image_bytes_to_page(data, filename)]
        except Exception as exc:
            stats["errors"].append(f"{filename}: {exc}")
            log_event("upload_error", file=filename, error=str(exc))
            continue

        for page in pages:
            if store.is_page_processed(page.page_id, db_path):
                stats["skipped"] += 1
                continue
            stats["pages"] += 1
            records, ok, _ = process_page(
                page.image, page.source_file, page.page_no, page.page_id, backend, db_path
            )
            stats["records"] += len(records)
            if not ok:
                stats["flagged_pages"] += 1

    log_event("upload_end", **{k: v for k, v in stats.items() if k != "errors"})
    return stats


# --------------------------------------------------------------------------- #
# demo (no PDFs, no API key)
# --------------------------------------------------------------------------- #
def demo(db_path=None) -> dict:
    """Seed a couple of mock pages so the review UI + export have data instantly."""
    store.init_db(db_path)
    backend = get_backend("mock")
    samples_n = config.SELF_CONSISTENCY_SAMPLES

    page_id = "demoPage000001"
    source_file = "demo_scans.pdf"
    page_no = 1

    samples = run_self_consistency(backend, image=None, n_samples=samples_n)  # mock ignores image
    consensed = consense(samples)

    stats = {"records": 0}
    for idx, cons in enumerate(consensed):
        text = "\n".join(
            f"{f}: {cons[f]['value']}"
            for f in ("name", "age", "gender", "phone_number", "area", "status")
            if cons[f]["value"] is not None
        )
        crop = _render_demo_crop(text, page_id, idx)
        rec = build_record(
            cons,
            source_file=source_file,
            page_no=page_no,
            record_index=idx,
            page_id=page_id,
            crop_path=crop,
            model=backend.name,
        )
        store.upsert_record(rec, db_path)
        store.mark_page_processed(page_id, source_file, page_no, db_path)
        stats["records"] += 1
        log_event(
            "demo_record",
            record_id=rec.record_id,
            status=rec.verification_status.value,
            overall_confidence=rec.overall_confidence,
            flags=rec.flags,
        )
    return stats


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _main() -> None:
    p = argparse.ArgumentParser(prog="dental_pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run", help="process a folder/file of PDFs")
    pr.add_argument("input", help="path to a PDF or a folder of PDFs")
    pr.add_argument("--backend", default=None, help="mock | gemini")

    sub.add_parser("demo", help="seed mock records (no PDFs / no API key)")
    sub.add_parser("export", help="write the Excel workbook")
    sub.add_parser("stats", help="print counts by status")

    args = p.parse_args()
    if args.cmd == "run":
        print(run(args.input, backend_name=args.backend))
    elif args.cmd == "demo":
        print(demo())
        print(f"Seeded. Launch the review UI:  streamlit run dental_pipeline/review_app.py")
    elif args.cmd == "export":
        from .export import export_excel

        out = export_excel()
        print(f"Wrote {out}")
    elif args.cmd == "stats":
        print(store.counts_by_status())


if __name__ == "__main__":
    _main()
