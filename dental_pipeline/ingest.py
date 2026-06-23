"""Stage 1 - INGEST. Walk folders of PDFs and rasterize each page to an image,
capturing ``source_file`` + ``page_no`` and a stable ``page_id`` for idempotent
re-runs. PyMuPDF (fitz) is imported lazily so the demo/mock path works without
it installed."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np

from . import config


@dataclass
class PageImage:
    image: np.ndarray          # H x W x 3 (RGB) uint8
    source_file: str
    page_no: int               # 1-based
    page_id: str               # stable hash for idempotency


def iter_pdfs(root) -> list[Path]:
    """Recursively find PDFs under ``root`` (sorted for deterministic order)."""
    root = Path(root)
    if root.is_file() and root.suffix.lower() == ".pdf":
        return [root]
    return sorted(p for p in root.rglob("*.pdf") if p.is_file())


def _page_id(pdf_path: Path, page_no: int) -> str:
    h = hashlib.sha1(f"{pdf_path.resolve()}::{page_no}".encode()).hexdigest()
    return h[:16]


def _page_id_from_bytes(data: bytes, page_no: int) -> str:
    """Content-based id so re-uploading the same file stays idempotent."""
    return hashlib.sha1(data + f"::{page_no}".encode()).hexdigest()[:16]


def _pixmap_to_rgb(pix) -> np.ndarray:
    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )
    if pix.n == 1:        # grayscale -> RGB
        arr = np.repeat(arr, 3, axis=2)
    elif pix.n == 4:      # RGBA -> RGB
        arr = arr[:, :, :3]
    return np.ascontiguousarray(arr)


def rasterize_pdf(pdf_path, dpi: int | None = None) -> Iterator[PageImage]:
    """Yield one :class:`PageImage` per page."""
    import fitz  # PyMuPDF, lazy import

    pdf_path = Path(pdf_path)
    dpi = dpi or config.RASTER_DPI
    doc = fitz.open(pdf_path)
    try:
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            yield PageImage(
                image=_pixmap_to_rgb(pix),
                source_file=pdf_path.name,
                page_no=i + 1,
                page_id=_page_id(pdf_path, i + 1),
            )
    finally:
        doc.close()


def rasterize_pdf_bytes(
    data: bytes, source_name: str, dpi: int | None = None
) -> Iterator[PageImage]:
    """Rasterize a PDF held in memory (e.g. a Streamlit upload)."""
    import fitz  # PyMuPDF, lazy import

    dpi = dpi or config.RASTER_DPI
    doc = fitz.open(stream=data, filetype="pdf")
    try:
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            yield PageImage(
                image=_pixmap_to_rgb(pix),
                source_file=source_name,
                page_no=i + 1,
                page_id=_page_id_from_bytes(data, i + 1),
            )
    finally:
        doc.close()


def image_bytes_to_page(data: bytes, source_name: str) -> PageImage:
    """Decode an uploaded image (png/jpg/tiff) into a single-page PageImage."""
    import cv2  # lazy import

    arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if arr is None:
        raise ValueError(f"could not decode image: {source_name}")
    rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    return PageImage(
        image=np.ascontiguousarray(rgb),
        source_file=source_name,
        page_no=1,
        page_id=_page_id_from_bytes(data, 1),
    )
