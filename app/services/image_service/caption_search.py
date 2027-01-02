"""Semantic search over every figure of the selected chapter(s), by caption meaning.

The main figure pipeline starts from the pages the text search hit, so a figure whose
page was not retrieved can never be shown — "show me the map of the Maratha empire"
returned only a fort photo while Fig. 3.9 "Chhatrapati Shivaji's Kingdom" (the map)
was never a candidate. This module ranks *all* non-decorative figures of the chapter by
BGE similarity between the student's topic and the figure's caption / title / vision
description / surrounding text, with a bonus when the student asked for a kind of
picture (map, diagram, photo …). Its hits are merged into the normal candidate pool and
the existing answer-aware selector still makes the final pick.
"""
from __future__ import annotations

import logging
import os
import hashlib
import re
from pathlib import Path
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("IMAGE_CAPTION_SEARCH", "true").lower() not in ("0", "false", "no")
# Cosine on BGE: on-topic caption matches land ~0.62–0.8; unrelated figures ~0.4–0.55.
MIN_SIM_EXPLICIT = float(os.environ.get("IMAGE_CAPTION_MIN_SIM_EXPLICIT", "0.55"))
MIN_SIM_IMPLICIT = float(os.environ.get("IMAGE_CAPTION_MIN_SIM_IMPLICIT", "0.68"))

_KIND_WORDS: dict[str, tuple[str, ...]] = {
    "map": ("map", "maps", "route", "routes", "territory", "kingdom", "empire", "border", "region", "location"),
    "diagram": ("diagram", "diagrams", "labelled", "labeled", "structure", "parts", "ray", "circuit", "flowchart", "cycle"),
    "graph": ("graph", "graphs", "chart", "charts", "table", "plot", "bar"),
    "photo": ("photo", "photograph", "picture", "portrait", "painting", "image", "look like", "looked like"),
}
_TYPE_FOR_KIND = {
    "map": ("map",),
    "diagram": ("diagram", "labeled_diagram", "flowchart", "cycle_diagram", "circuit"),
    "graph": ("graph", "chart", "table"),
    "photo": ("historical_photo", "photo", "portrait", "landscape", "painting", "artwork"),
}
_REQUEST_FILLER_RE = re.compile(
    r"\b(can|could|would|you|please|pls|show|me|see|display|give|get|find|open|bring|"
    r"the|a|an|of|from|in|this|that|chapter|lesson|book|textbook|figure|fig|image|images|"
    r"picture|pictures|photo|photos|map|maps|diagram|diagrams|illustration|i|want|to|is|there|any)\b",
    re.I,
)

_cache: dict[tuple, tuple[float, list[Any], np.ndarray]] = {}
_lock = threading.Lock()
_TTL = 900.0


def requested_kind(question: str) -> str | None:
    q = (question or "").lower()
    if re.search(r"\bmaps?\b", q):
        return "map"
    if re.search(r"\b(graphs?|charts?|tables?)\b", q):
        return "graph"
    if re.search(r"\b(diagrams?|labell?ed)\b", q):
        return "diagram"
    if re.search(r"\b(photo\w*|portrait|painting|what did .{1,40} look like)\b", q):
        return "photo"
    return None


def _topic(question: str) -> str:
    t = _REQUEST_FILLER_RE.sub(" ", question or "")
    t = re.sub(r"[^\w\s'-]", " ", t)
    return re.sub(r"\s+", " ", t).strip() or (question or "")


def _figure_text(im: Any) -> str:
    parts = [
        getattr(im, "title", None),
        getattr(im, "caption", None),
        getattr(im, "generated_caption", None),
        getattr(im, "visual_summary", None),
        getattr(im, "concept_tags", None),
        (getattr(im, "figure_context", None) or "")[:240],
    ]
    text = " . ".join(str(p).replace("|", ", ") for p in parts if p)
    return re.sub(r"\s+", " ", text)[:700]


_VECTOR_DIR = Path(__file__).resolve().parents[3] / "data" / "caption_vectors"


class NotReady(Exception):
    """The chapter's captions are not worked out yet; the student must not wait for that."""


_one_chapter = threading.Lock()  # thirty new chapters at once held the processor for 80 s and every answer with it
_warming: set[int] = set()


def _caption_vectors(model: Any, texts: list[str], *, wait: bool = True) -> np.ndarray:
    """One vector per caption. Kept in a local file named after the exact captions: a chapter takes
    4 to 15 s of processor time, and a restart made the next student's first question wait for it."""
    path = _VECTOR_DIR / f"{hashlib.sha1(chr(10).join(['bge-base-en-v1.5', *texts]).encode()).hexdigest()}.npy"
    try:
        saved = np.load(path, allow_pickle=False)
        if saved.shape[0] == len(texts):
            return saved
    except (OSError, ValueError):
        pass
    if not wait:
        raise NotReady
    with _one_chapter:
        if path.exists():
            return _caption_vectors(model, texts, wait=False)
        mat = np.asarray(model.embed_documents(texts), dtype=np.float32)
        _save_vectors(path, mat)
    return mat


def _save_vectors(path: Path, mat: np.ndarray) -> None:
    try:
        _VECTOR_DIR.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(f".{os.getpid()}-{threading.get_ident()}.part")
        with open(part, "wb") as f:
            np.save(f, mat)
        os.replace(part, path)
    except OSError:
        logger.debug("caption vectors not saved", exc_info=True)


def _chapter_index(upload_ids: list[int], *, wait: bool = True):
    from sqlalchemy import select

    from app.core.database import SessionLocal
    from app.modules.catalog.models import TextbookImage
    from app.services.vector_service import _get_embedding_model

    key = tuple(sorted(upload_ids))
    now = time.monotonic()
    with _lock:
        hit = _cache.get(key)
        if hit and now - hit[0] < _TTL:
            return hit[1], hit[2]
    model = _get_embedding_model()
    if model is None:
        return [], np.zeros((0, 1))
    from sqlalchemy.orm.attributes import set_committed_value

    from app.modules.catalog.models import TextbookUpload

    with SessionLocal() as db:
        images = list(
            db.scalars(
                select(TextbookImage).where(
                    TextbookImage.textbook_upload_id.in_(list(key)),
                    TextbookImage.is_decorative.is_(False),
                )
            ).all()
        )
        from app.services.image_service.junk_figure_filter import is_page_chrome_textbook_image

        images = [im for im in images if not is_page_chrome_textbook_image(im)]
        uploads = {u.id: u for u in db.scalars(select(TextbookUpload).where(TextbookUpload.id.in_(list(key))))}
        for im in images:
            # Caption cleanup reads the PDF through im.upload; keep it after the session closes.
            up = uploads.get(im.textbook_upload_id)
            db.expunge(im)
            if up is not None:
                set_committed_value(im, "upload", up)  # no backref load of up.images
        for up in uploads.values():
            db.expunge(up)
    texts = [_figure_text(im) for im in images]
    keep = [i for i, t in enumerate(texts) if len(t) >= 6]
    images = [images[i] for i in keep]
    texts = [texts[i] for i in keep]
    if not images:
        return [], np.zeros((0, 1))
    mat = _caption_vectors(model, texts, wait=wait)
    mat = mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)
    with _lock:
        _cache[key] = (now, images, mat)
        if len(_cache) > 128:
            _cache.pop(next(iter(_cache)))
    return images, mat


def warm_chapter(chapter_id: int) -> None:
    """Student opened the chapter: get its captions ready, or the first question misses its pictures."""
    if not ENABLED:
        return
    try:
        _chapter_index([int(chapter_id)])
    except Exception as exc:
        logger.warning("figure captions not prepared: %s", type(exc).__name__)
    finally:
        _warming.discard(int(chapter_id))


def search_chapter_figures(
    question: str,
    chapter_ids: list[str] | None,
    *,
    explicit: bool,
    limit: int = 6,
) -> list[dict]:
    """Payload rows (same shape as the main pipeline) for the best caption matches."""
    if not ENABLED or not chapter_ids:
        return []
    ids = [int(c) for c in chapter_ids if str(c).strip().isdigit()]
    if not ids:
        return []
    try:
        try:
            images, mat = _chapter_index(ids, wait=explicit)
        except NotReady:
            todo = [i for i in ids if i not in _warming]
            _warming.update(todo)
            if todo:
                threading.Thread(target=lambda: [warm_chapter(i) for i in todo], daemon=True).start()
            return []
        if not images:
            return []
        from app.services.vector_service import _get_embedding_model

        model = _get_embedding_model()
        qv = np.asarray(model.embed_query(_topic(question)), dtype=np.float32)
        qv /= np.linalg.norm(qv) + 1e-9
        sims = mat @ qv
        kind = requested_kind(question)
        wanted_types = _TYPE_FOR_KIND.get(kind or "", ())
        scored: list[tuple[float, float, Any]] = []
        for sim, im in zip(sims.tolist(), images):
            score = sim
            itype = (getattr(im, "image_type", "") or "").lower()
            text = _figure_text(im).lower()
            if kind and (itype in wanted_types or any(w in text for w in _KIND_WORDS[kind][:3])):
                score += 0.08
            elif kind == "map" and itype != "map":
                score -= 0.05
            scored.append((score, sim, im))
        scored.sort(key=lambda x: -x[0])
        floor = MIN_SIM_EXPLICIT if explicit else MIN_SIM_IMPLICIT
        picked = [(s, im) for s, sim, im in scored if sim >= floor][: (limit if explicit else 2)]
        if not picked:
            return []
        from app.services.image_service.textbook_image_retrieval import _payload_row

        rows = []
        for s, im in picked:
            try:
                row = _payload_row(im, round(float(s) * 100, 2))
            except Exception:
                continue
            row["caption_match"] = round(float(s), 3)
            rows.append(row)
        logger.info(
            "[IMG-CAPTION] q=%r kind=%s picked=%s",
            (question or "")[:60],
            kind,
            [(r.get("figure_number"), r.get("caption_match")) for r in rows],
        )
        return rows
    except Exception as exc:
        logger.warning("[IMG-CAPTION] search failed: %s", exc)
        return []


def merge_candidates(primary: list[dict], extra: list[dict], *, explicit: bool) -> list[dict]:
    """Union by image URL. On an explicit ask, strong caption matches go first."""
    seen: set[str] = set()
    ordered = (extra + primary) if explicit else (primary + extra)
    out: list[dict] = []
    for row in ordered:
        key = str(row.get("url") or row.get("file_name") or id(row))
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


_FIG_LABEL_RE = re.compile(r"\bFig(?:ure)?\.?\s*(\d+(?:\.\d+)*)\s*[.:\-–—]?\s*", re.I)
# Map / diagram callouts OCR'd into the caption: "R. Narmada", "N ↑", scale bars.
_CALLOUT_TAIL_RE = re.compile(r"\s+(?:R\.\s+[A-Z]\w+|N\s*[↑^]|\d+\s*km\b).*$")


def caption_after_figure_label(raw: str | None, figure_number: str | None) -> str:
    """The printed caption for *this* figure from an OCR caption that carries neighbouring
    page text ("(present-day Daulatabad … Fig. 3.4. Postal stamp showing Sant Tukaram")."""
    text = re.sub(r"\s+", " ", raw or "").strip()
    if not text:
        return ""
    best = ""
    for m in _FIG_LABEL_RE.finditer(text):
        if figure_number and m.group(1) != str(figure_number).strip():
            continue
        rest = text[m.end():]
        nxt = _FIG_LABEL_RE.search(rest)
        if nxt:
            rest = rest[: nxt.start()]
        rest = _CALLOUT_TAIL_RE.sub("", rest).strip(" .;:-–—")
        if len(rest) > len(best):
            best = rest
    if len(best.split()) > 24:
        best = " ".join(best.split()[:24]).rstrip(",;:") + "…"
    return best


def better_caption(current: str, raw: str | None, figure_number: str | None) -> str:
    """Keep *current* unless it is a fragment and the printed label is clearly better."""
    own = caption_after_figure_label(raw, figure_number)
    cur = (current or "").strip()
    if not own:
        return cur
    # The short title field is often the caption cut mid-phrase ("An object as lens placed at
    # small"): when the printed caption starts the same way and says more, show it.
    norm = lambda x: re.sub(r"[^a-z0-9]+", " ", x.lower()).strip()  # noqa: E731
    if norm(cur) and norm(own).startswith(norm(cur).rstrip("… ")) and len(own) > len(cur) + 3:
        return own
    if len(cur.split()) < 3 or cur.endswith("…") and own and not own.endswith("…") and len(own) > len(cur) * 0.6:
        return own if len(own.split()) >= len(cur.split()) else cur
    return cur


_TRAILING_FILLER = {
    "the", "a", "an", "of", "on", "upon", "in", "at", "to", "and", "or", "with", "by", "for",
    "from", "as", "is", "are", "its", "their", "into", "onto",
}


def tidy_caption(text: str) -> str:
    """Remove OCR cut-offs from a display caption without inventing words:
    "(a) A convex lens;" -> "A convex lens"; "…distance; (b) Convex len" -> "…distance";
    "Converging sunlight on" -> "Converging sunlight"."""
    t = re.sub(r"\s+", " ", text or "").strip(" ;,:-–—")
    if not t:
        return ""
    # A phrase printed twice by the PDF layer: "visible along the visible along the bent".
    t = re.sub(r"\b((?:[A-Za-z]+ ){2,5})\1", r"\1", t + " ").strip()
    if not re.search(r"\([b-d]\)", t):
        t = re.sub(r"^\(?[a-d]\)\s*", "", t)  # lone leading panel label
    words = t.split()
    while len(words) > 2 and words[-1].lower().strip(",.;:") in _TRAILING_FILLER:
        words.pop()
    t = " ".join(words).strip(" ;,:-–—")
    return t[:1].upper() + t[1:] if t else t


_LABEL_PREFIX_RE = re.compile(r"^(?:diagram|illustration|figure|image|picture)\s*(?:—|-|:|of|showing)\s*", re.I)
_DANGLING_END_RE = re.compile(
    r"\b(?:we|the|a|an|of|to|and|or|your|our|is|are|was|were|with|using|in|on|for|that|since|by|as|at|from|this|these|its)\s*$",
    re.I,
)
_FRAGMENT_START_RE = re.compile(r"^(?:that|which|and|but|so|then|if|because|or|where|when)\b", re.I)


# Page text that landed in a figure's caption: an activity / table heading, an exercise
# question ("2. shows three different situations…"), or the running page header.
_NOT_A_CAPTION_RE = re.compile(
    r"^(?:activity|table|exercise|let\s+us|keep\s+the\s+curiosity|chapter)\b\s*[\d.:—–-]*"
    r"|^\d{1,2}[.)]\s+(?:[a-z]|\w+\s+[a-z])",
    re.I,
)


def caption_is_page_text(text: str | None, chapter_title: str | None = None) -> bool:
    """True when a figure's caption is really page text (see _NOT_A_CAPTION_RE) or junk."""
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return False
    if _NOT_A_CAPTION_RE.search(t):
        return True
    return caption_looks_broken(t, chapter_title)


def caption_looks_broken(text: str | None, chapter_title: str | None = None) -> bool:
    """OCR / layout junk used as a caption: starts mid-word or mid-sentence, a stray "?",
    cut off with "…", or only the chapter title ("Illustration showing 2. The … Theorem")."""
    t = re.sub(r"\s+", " ", text or "").strip()
    if not t:
        return False
    body = _LABEL_PREFIX_RE.sub("", t).strip()
    if not body:
        return True
    if chapter_title:
        # "Illustration of 2. The Baudhayana-Pythagoras Theorem: are on the hypotenuse…"
        ch = re.escape(re.sub(r"\s+", " ", chapter_title).strip())
        body = re.sub(rf"^(?:{ch})\s*[:—–-]\s*", "", body, flags=re.I).strip() or body
    if body[0].islower() or _FRAGMENT_START_RE.match(body) or body.endswith("…"):
        return True
    if _DANGLING_END_RE.search(body):
        return True  # cut off mid-sentence: "Since AB ‖ CD, we"
    if "?" in body.rstrip("?"):
        return True
    if chapter_title:
        norm = lambda x: re.sub(r"[^a-z]+", " ", x.lower()).strip()  # noqa: E731
        topic = norm(re.sub(r"(?i)^chapter\s*\d+\s*[-–—:.]\s*|^\d+[.:]\s*", "", chapter_title))
        b = norm(body)
        # Only the chapter title, or a scrap of it ("Some Glimpses" for "World Geography: Some Glimpses").
        if topic and ((b.endswith(topic) and len(b) <= len(topic) + 12) or (len(b) >= 4 and topic.endswith(b))):
            return True
    return False
