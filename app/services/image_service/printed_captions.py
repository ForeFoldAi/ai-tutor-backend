"""Figure captions as printed in the chapter text ("Fig. 5.7: Force between two ring magnets").

The caption stored with an extracted image is often missing words ("Force between",
"Friction acts between motion of the object") because the PDF splits it across lines or
columns. The chapter's own text keeps the whole caption, so it repairs the shortened one.
"""

from __future__ import annotations

import logging
import re
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

# "Fig. 5.7: Caption" / "Fig. 1.12. Caption" — a reference like "(Fig. 5.5). Does it" has ")" first.
_CAPTION_RE = re.compile(r"\bFig(?:ure)?\.?\s*(\d+(?:\.\d+)*)\s*[:.]\s+([A-Z(][^\n]{2,180})")
# Where a printed caption ends: a run of spaces before the body text, or the end of its sentence.
_CAPTION_END_RE = re.compile(r"\s{2,}|(?<=[a-z0-9)])\.\s+(?=[A-Za-z])|\.$")

_TTL_SEC = 1800.0
_cache: dict[int, tuple[float, dict[str, str]]] = {}
_lock = threading.Lock()


def captions_from_text(texts: list[str]) -> dict[str, str]:
    """figure number → printed caption (only captions whose end is clear)."""
    out: dict[str, str] = {}
    for text in texts:
        for m in _CAPTION_RE.finditer(text or ""):
            num, rest = m.group(1), m.group(2)
            end = _CAPTION_END_RE.search(rest)
            if not end:
                continue
            cap = rest[: end.start()].strip(" .;:-–—")
            if 2 <= len(cap.split()) <= 24 and num not in out:
                out[num] = cap
    return out


def _words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", (s or "").lower())


def is_shortened(stored: str, printed: str) -> bool:
    """True when *stored* keeps the printed caption's words in order but drops some of them."""
    a, b = _words(stored), _words(printed)
    if not a or len(b) <= len(a):
        return False
    it = iter(b)
    return all(w in it for w in a)


def chapter_printed_captions(upload: Any) -> dict[str, str]:
    """Cached per upload (chapter). Fail-open: {}."""
    uid = int(getattr(upload, "id", 0) or 0)
    if not uid:
        return {}
    now = time.monotonic()
    with _lock:
        hit = _cache.get(uid)
        if hit and now - hit[0] < _TTL_SEC:
            return hit[1]
    try:
        from app.modules.student_learning.topic_progress import _load_chapter_chunks

        chunks = _load_chapter_chunks(
            chapter_id=uid,
            board=str(getattr(upload, "board", "") or ""),
            class_level=str(getattr(upload, "class_level", "") or ""),
            subject_name=str(getattr(upload, "subject_name", "") or ""),
            chapter_name=str(getattr(upload, "chapter", "") or ""),
        )
        caps = captions_from_text([getattr(d, "page_content", "") or "" for d in chunks])
    except Exception:
        logger.debug("printed captions unavailable for upload %s", uid, exc_info=True)
        caps = {}
    with _lock:
        _cache[uid] = (now, caps)
    return caps


def repair_caption(caption: str, upload: Any, figure_number: str | None) -> str:
    """The printed caption when *caption* is a shortened copy of it; otherwise *caption*."""
    if not figure_number or upload is None:
        return caption
    printed = chapter_printed_captions(upload).get(str(figure_number).strip())
    if printed and is_shortened(caption, printed):
        return printed
    return caption
