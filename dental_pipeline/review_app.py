"""Stage 6 - HUMAN REVIEW UI (Streamlit).

Side-by-side: the record crop on the left, pre-filled editable fields on the
right. The verifier confirms/corrects, picks among model alternates for the
phone, or marks the record Unverifiable. Every save stamps reviewer + time and
writes an audit event.

Run from the repo root:
    streamlit run dental_pipeline/review_app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

# Allow `streamlit run dental_pipeline/review_app.py` to import the package.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from dental_pipeline import config, store  # noqa: E402
from dental_pipeline.audit import log_event, now_iso  # noqa: E402
from dental_pipeline.schema import (  # noqa: E402
    EXTRACTABLE_FIELDS,
    Gender,
    PatientStatus,
    VerificationStatus,
)

st.set_page_config(page_title="Dental Records Review", layout="wide")

QUEUES = {
    "Review queue": [VerificationStatus.REVIEW.value, VerificationStatus.PENDING.value],
    "Manual transcription": [VerificationStatus.MANUAL.value],
    "Reviewed / done": [VerificationStatus.REVIEWED.value, VerificationStatus.AUTO.value],
    "Unverifiable": [VerificationStatus.UNVERIFIABLE.value],
    "All": None,
}


def _conf_badge(conf: int) -> str:
    colour = "#38761d" if conf >= 90 else "#bf9000" if conf >= 70 else "#cc0000"
    return f"<span style='color:{colour};font-weight:600'>{conf}</span>"


def main() -> None:
    st.title("🦷 Dental Records — Human Verification")

    with st.sidebar:
        st.header("Reviewer")
        reviewer = st.text_input("Your name", value=st.session_state.get("reviewer", ""))
        st.session_state["reviewer"] = reviewer

        st.divider()
        with st.expander("➕ Upload scans & extract", expanded=False):
            backends = ["gemini", "mock"]
            default_idx = (
                backends.index(config.EXTRACTION_BACKEND)
                if config.EXTRACTION_BACKEND in backends
                else 1
            )
            up_backend = st.selectbox(
                "Extraction backend",
                backends,
                index=default_idx,
                help="gemini = real extraction via your API key. "
                "mock = offline sample data for trying the UI.",
            )
            uploads = st.file_uploader(
                "PDF or image files",
                type=["pdf", "png", "jpg", "jpeg", "tif", "tiff"],
                accept_multiple_files=True,
            )
            if st.button("Extract & add to queue", disabled=not uploads, width="stretch"):
                from dental_pipeline.pipeline import run_uploads

                files = [(u.name, u.getvalue()) for u in uploads]
                try:
                    with st.spinner(f"Extracting {len(files)} file(s) with {up_backend}…"):
                        stats = run_uploads(files, backend_name=up_backend)
                except Exception as exc:
                    st.error(f"Extraction failed: {exc}")
                else:
                    msg = (
                        f"Extracted {stats['records']} record(s) "
                        f"from {stats['pages']} page(s)"
                    )
                    if stats["skipped"]:
                        msg += f" · {stats['skipped']} already processed"
                    st.success(msg + ".")
                    for e in stats.get("errors", []):
                        st.error(e)
                    st.rerun()

        st.divider()
        queue_name = st.radio("Queue", list(QUEUES.keys()))
        if st.button("🔄 Refresh"):
            st.rerun()
        st.caption(f"Counts: {store.counts_by_status()}")

    records = store.list_records(statuses=QUEUES[queue_name], worst_first=True)
    if not records:
        st.success("Nothing in this queue. 🎉")
        return

    labels = [
        f"[{r.overall_confidence:>3}] {r.name.value or '—'}  ·  {r.source_file_name} p{r.source_page_number}"
        for r in records
    ]
    pick = st.selectbox(f"{len(records)} record(s) — worst confidence first", range(len(records)), format_func=lambda i: labels[i])
    rec = records[pick]

    left, right = st.columns([1, 1.3])

    with left:
        st.subheader("Source crop")
        if rec.crop_path and Path(rec.crop_path).exists():
            st.image(rec.crop_path, width="stretch")
        else:
            st.info("No crop image on file.")
        st.markdown(
            f"**Patient ID:** `{rec.patient_id}`  \n"
            f"**Status:** {rec.verification_status.value}  \n"
            f"**Overall conf:** {_conf_badge(rec.overall_confidence)}  \n"
            f"**Flags:** {', '.join(rec.flags) or '—'}",
            unsafe_allow_html=True,
        )

    with right:
        st.subheader("Fields")
        with st.form("review"):
            edited: dict = {}
            for f in EXTRACTABLE_FIELDS:
                fv = rec.field(f)
                conf_lbl = f"{f}  ·  conf {fv.field_conf}" + (
                    f"  ·  routed:{fv.routed_to}" if fv.routed_to else ""
                )
                if f == "gender":
                    opts = [g.value for g in Gender]
                    cur = fv.value if fv.value in opts else Gender.UNKNOWN.value
                    edited[f] = st.selectbox(conf_lbl, opts, index=opts.index(cur))
                elif f == "status":
                    opts = [s.value for s in PatientStatus]
                    cur = fv.value if fv.value in opts else PatientStatus.UNKNOWN.value
                    edited[f] = st.selectbox(conf_lbl, opts, index=opts.index(cur))
                elif f == "phone_number" and fv.alternates:
                    # offer model alternates plus free text
                    choices = [fv.value or ""] + [a for a in fv.alternates if a != fv.value]
                    sel = st.selectbox(conf_lbl + "  (pick or edit below)", choices)
                    edited[f] = st.text_input(f"{f} (final)", value=sel, key=f"{f}_final")
                else:
                    edited[f] = st.text_input(conf_lbl, value="" if fv.value is None else str(fv.value))

            c1, c2, c3 = st.columns(3)
            confirm = c1.form_submit_button("✅ Confirm / Save", width="stretch")
            manual = c2.form_submit_button("📝 Needs manual", width="stretch")
            unverifiable = c3.form_submit_button("🚫 Unverifiable", width="stretch")

        if confirm or manual or unverifiable:
            if not reviewer.strip():
                st.error("Enter your name in the sidebar before saving.")
                st.stop()
            for f in EXTRACTABLE_FIELDS:
                fv = rec.field(f)
                new_val = edited[f]
                fv.value = None if (new_val is None or str(new_val).strip() == "") else new_val
            rec.reviewed_by = reviewer.strip()
            rec.reviewed_at = now_iso()
            if confirm:
                rec.verification_status = VerificationStatus.REVIEWED
            elif manual:
                rec.verification_status = VerificationStatus.MANUAL
            else:
                rec.verification_status = VerificationStatus.UNVERIFIABLE

            store.upsert_record(rec)
            log_event(
                "record_reviewed",
                record_id=rec.record_id,
                reviewer=rec.reviewed_by,
                status=rec.verification_status.value,
            )
            st.success(f"Saved as {rec.verification_status.value}.")
            st.rerun()


if __name__ == "__main__":
    main()
