"""Spot figure crops that are mostly printed page text (bad extraction: "Fig. 10.14 A
magnifying glass" stored as a wide crop of the paragraph around a small photo).

Rows of printed text are near-grey and switch dark/light many times; photos, diagrams and
maps do not. Calibrated on CBSE Class 8 figures (2026-11-30): text-heavy crops 0.29–0.42,
real figures (photos, ray diagrams, maps) ≤ 0.07. Only run on the handful of figures that
are about to be shown; results are cached per file.
"""
from __future__ import annotations

import io
import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

THRESHOLD = float(os.environ.get("FIGURE_TEXT_HEAVY_THRESHOLD", "0.22"))
ENABLED = os.environ.get("FIGURE_TEXT_HEAVY_FILTER", "true").lower() not in ("0", "false", "no")

_cache: dict[str, float] = {}
_lock = threading.Lock()


def text_row_fraction(data: bytes) -> float:
    import numpy as np
    from PIL import Image

    im = Image.open(io.BytesIO(data)).convert("RGB")
    im.thumbnail((700, 700))
    a = np.asarray(im).astype(np.float32)
    gray = a.mean(axis=2)
    sat = a.max(axis=2) - a.min(axis=2)
    dark = gray < 110
    switches = np.abs(np.diff(dark.astype(np.int8), axis=1)).sum(axis=1)
    width = gray.shape[1]
    row_dark = dark.mean(axis=1)
    text_rows = (switches > width / 14) & (row_dark > 0.02) & (row_dark < 0.35) & (sat.mean(axis=1) < 40)
    return float(text_rows.mean())


def _score(upload_id: int, file_name: str) -> float | None:
    key = f"{upload_id}/{file_name}"
    with _lock:
        if key in _cache:
            return _cache[key]
    try:
        from app.core.database import SessionLocal
        from app.modules.catalog.models import TextbookUpload
        from app.services.image_service.storage_backend import get_storage_backend
        from app.services.image_service.textbook_image_extraction import image_storage_key

        with SessionLocal() as db:
            up = db.get(TextbookUpload, int(upload_id))
            if up is None:
                return None
            data = get_storage_backend().get_bytes(image_storage_key(up, file_name))
        if not data:
            return None
        score = text_row_fraction(data)
    except Exception as exc:
        logger.debug("text-heavy check skipped for %s: %s", key, exc)
        return None
    with _lock:
        _cache[key] = score
        if len(_cache) > 20_000:
            _cache.clear()
    return score


def drop_text_heavy(rows: list[dict], *, keep_figures: set[str] | None = None) -> list[dict]:
    """Remove figures whose crop is mostly page text. Figures named in *keep_figures*
    (the student asked for that number) always stay."""
    if not ENABLED or not rows:
        return rows
    keep_figures = {str(k).strip() for k in (keep_figures or set())}

    def check(row: dict) -> float | None:
        uid, fname = row.get("textbook_upload_id"), row.get("file_name")
        if not uid or not fname or str(row.get("figure_number") or "").strip() in keep_figures:
            return None
        return _score(int(uid), str(fname))

    with ThreadPoolExecutor(max_workers=min(4, len(rows))) as pool:
        scores = list(pool.map(check, rows))
    out = [r for r, s in zip(rows, scores) if s is None or s < THRESHOLD]
    dropped = [r.get("figure_number") or r.get("file_name") for r, s in zip(rows, scores) if s is not None and s >= THRESHOLD]
    if dropped:
        logger.info("[IMG] dropped text-heavy crops: %s", dropped)
    return out
