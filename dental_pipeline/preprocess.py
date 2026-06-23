"""Stage 2 - IMAGE CLEANUP (gentle, VLM-friendly).

Deskew -> CLAHE -> light denoise, keeping a *grayscale* image. We deliberately
avoid harsh binarization: it helps classical OCR but erases the faint pen
strokes VLMs need. Also exposes a quality gate (blur / blank / faint) that
flags pages before they ever hit the model."""
from __future__ import annotations

import cv2
import numpy as np

from . import config


def to_grayscale(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    return img


def deskew(gray: np.ndarray) -> np.ndarray:
    """Estimate and correct small skew angles only (clamped to +/-15 deg to
    avoid catastrophic rotations on noisy pages)."""
    thr = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thr > 0))
    if coords.shape[0] < 50:
        return gray
    angle = cv2.minAreaRect(coords.astype(np.float32))[-1]
    if angle < -45:
        angle = 90 + angle
    if abs(angle) < 0.3 or abs(angle) > 15:
        return gray
    h, w = gray.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        gray, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def downscale(gray: np.ndarray, max_edge: int | None = None) -> np.ndarray:
    max_edge = max_edge or config.MAX_LONG_EDGE
    h, w = gray.shape[:2]
    long_edge = max(h, w)
    if long_edge <= max_edge:
        return gray
    scale = max_edge / long_edge
    return cv2.resize(
        gray, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA
    )


def enhance(img: np.ndarray) -> np.ndarray:
    """Full gentle cleanup pipeline -> grayscale image ready for the VLM."""
    gray = to_grayscale(img)
    gray = deskew(gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    gray = cv2.fastNlMeansDenoising(gray, h=7)  # light touch
    return downscale(gray)


def quality_metrics(gray: np.ndarray) -> dict:
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    std = float(gray.std())
    foreground = float((gray < (mean - std)).mean())  # dark-ink ratio
    return {"blur": blur, "mean": mean, "std": std, "foreground": foreground}


def quality_gate(gray: np.ndarray) -> tuple[bool, str | None, dict]:
    """Return (ok, reason, metrics). A failing page is flagged for human eyes
    rather than silently extracted from garbage."""
    m = quality_metrics(gray)
    if m["std"] < 12:
        return False, "too_faint", m
    if m["foreground"] < 0.002:
        return False, "blank_page", m
    if m["blur"] < config.BLUR_MIN:
        return False, "blurry", m
    return True, None, m
