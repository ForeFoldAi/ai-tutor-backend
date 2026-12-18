"""
Layout-first figure/table/formula asset extraction from raster pages.

Adapted for NCERT/CBSE tutoring: pairs Fig. labels with layout bboxes,
with fallbacks for unnumbered figures.
"""

from __future__ import annotations

import io
import re
from typing import Any

import fitz
from PIL import Image

from app.services.image_service.figure_filters import (
    boxes_overlap_ratio,
    is_near_duplicate_box,
    is_prose_figure_region,
)
from app.services.image_service.math_extraction import (
    extract_formula_text_from_pdf,
    merge_formula_structured_text,
    section_heading_above_figure,
)
from app.services.image_service.formula_bbox import expand_formula_bbox
from app.services.pdf_extract_pipeline.embedded_figure_refinement import (
    refine_figure_box,
    try_extract_embedded_jpeg_bytes,
)
from app.services.pdf_extract_pipeline.raster import image_box_to_pdf_rect, pdf_rect_to_image_box
from app.services.pdf_extract_pipeline.types import ExtractedAsset, LayoutElement, PageExtraction

FIGURE_LABEL_RE = re.compile(r"(?i)\bfig(?:ure)?\.?\s*(\d+(?:\.\d+)*)\b")
TABLE_NUMBER_RE = re.compile(r"(?i)\b(?:table|tbl\.?)\s*(\d+(?:\.\d+)*)")


def _box_area(box: tuple[int, int, int, int]) -> int:
    sane = _sanitize_box(box)
    if sane is None:
        return 0
    xmin, ymin, xmax, ymax = sane
    return (xmax - xmin) * (ymax - ymin)


def _sanitize_box(
    box: tuple[int, int, int, int],
    *,
    width: int | None = None,
    height: int | None = None,
) -> tuple[int, int, int, int] | None:
    """Normalize inverted/zero layout boxes before crop/render."""
    xmin, ymin, xmax, ymax = box
    if xmin > xmax:
        xmin, xmax = xmax, xmin
    if ymin > ymax:
        ymin, ymax = ymax, ymin
    if width is not None:
        xmin = max(0, min(int(xmin), width))
        xmax = max(0, min(int(xmax), width))
    if height is not None:
        ymin = max(0, min(int(ymin), height))
        ymax = max(0, min(int(ymax), height))
    if xmax <= xmin or ymax <= ymin:
        return None
    return (xmin, ymin, xmax, ymax)


def _box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    sane = _sanitize_box(box) or box
    xmin, ymin, xmax, ymax = sane
    return (xmin + xmax) / 2, (ymin + ymax) / 2


def _horizontal_gap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    return max(0, max(a[0], b[0]) - min(a[2], b[2]))


def _horizontal_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    return max(0, min(a[2], b[2]) - max(a[0], b[0]))


def _crop_formula_box(image: Image.Image, box: tuple[int, int, int, int]) -> bytes:
    expanded = expand_formula_bbox(box, image.size)
    return _crop_box(image, expanded, padding=0)


def _crop_box(image: Image.Image, box: tuple[int, int, int, int], padding: int = 5) -> bytes:
    sane = _sanitize_box(box, width=image.width, height=image.height)
    if sane is None:
        raise ValueError("invalid crop box")
    xmin, ymin, xmax, ymax = sane
    xmin = max(0, xmin - padding)
    ymin = max(0, ymin - padding)
    xmax = min(image.width, xmax + padding)
    ymax = min(image.height, ymax + padding)
    if xmax <= xmin or ymax <= ymin:
        raise ValueError("invalid crop box")
    cropped = image.crop((xmin, ymin, xmax, ymax))
    buf = io.BytesIO()
    cropped.save(buf, format="PNG")
    return buf.getvalue()


def _render_figure_bytes(
    page: fitz.Page,
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    dpi: int,
    *,
    padding: int = 2,
) -> bytes:
    """
    Render figure pixels from the PDF vector page (not a pre-rasterized PIL crop).

    NCERT diagrams keep correct colours/masks when rendered via PyMuPDF clip;
    cropping the layout raster at pipeline DPI often disturbs Fig 3.3 / 3.4 quality.
    """
    rect = image_box_to_pdf_rect(box, page.rect, image_size, dpi)
    pad = padding * (72.0 / max(dpi, 72))
    clip = fitz.Rect(
        max(0, rect.x0 - pad),
        max(0, rect.y0 - pad),
        min(page.rect.width, rect.x1 + pad),
        min(page.rect.height, rect.y1 + pad),
    )
    scale = max(2.0, dpi / 72.0)
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), clip=clip, alpha=False)
    return pix.tobytes("png")


def _figure_image_bytes(
    page: fitz.Page,
    image: Image.Image,
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    dpi: int,
    *,
    fig_number: str | None = None,
    vector: Any | None = None,
    label_rect: fitz.Rect | None = None,
) -> bytes:
    if vector is not None:
        from app.services.pdf_extract_pipeline.vector_figure import render_region

        try:
            return render_region(page, vector.rect, zoom=max(2.5, dpi / 72.0), mask=getattr(vector, "mask", None))
        except Exception:
            pass
    sane = _sanitize_box(box, width=image.size[0], height=image.size[1])
    if sane is None:
        return b""
    box = sane
    if fig_number:
        layout_rect = image_box_to_pdf_rect(box, page.rect, image_size, dpi)
        raw = try_extract_embedded_jpeg_bytes(page, fig_number, layout_rect, label_rect=label_rect)
        if raw:
            return raw
    try:
        return _render_figure_bytes(page, box, image_size, dpi)
    except Exception:
        try:
            return _crop_box(image, box)
        except Exception:
            return b""


def _text_from_region(page: fitz.Page, box: tuple[int, int, int, int], image_size: tuple[int, int], dpi: int) -> str:
    rect = image_box_to_pdf_rect(box, page.rect, image_size, dpi)
    if rect.is_empty:
        return ""
    return (page.get_text("text", clip=rect) or "").strip()


def _expand_label_box(page: fitz.Page, rect: fitz.Rect, dpi: int) -> tuple[int, int, int, int]:
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            line_rect = fitz.Rect(line["bbox"])
            if line_rect.intersects(rect) or (
                abs(line_rect.y0 - rect.y0) < 4 and line_rect.x0 <= rect.x0 <= line_rect.x1
            ):
                return pdf_rect_to_image_box(line_rect, dpi)
    return pdf_rect_to_image_box(rect, dpi)


def _score_label_candidate(
    page: fitz.Page,
    rect: fitz.Rect,
    fig_number: str,
    figures: list[dict[str, Any]],
    figure_captions: list[dict[str, Any]],
    dpi: int,
) -> tuple[int, tuple[int, int, int, int], str]:
    label_box = _expand_label_box(page, rect, dpi)
    context_rect = fitz.Rect(
        max(0, rect.x0 - 80),
        max(0, rect.y0 - 8),
        rect.x1 + 260,
        rect.y1 + 40,
    )
    context = page.get_text("text", clip=context_rect)
    score = 0
    if re.search(rf"(?i)fig\.\s*{re.escape(fig_number)}\s*\.\s+\w", context):
        score += 120
    if re.search(rf"(?i)\(fig\.\s*{re.escape(fig_number)}\)", context):
        score -= 150
    for caption in figure_captions:
        if _horizontal_gap(label_box, caption["box"]) < 80:
            score += 90
    for figure in figures:
        fig_box = figure["box"]
        if label_box[1] >= fig_box[1] - 30:
            gap = max(0, label_box[1] - fig_box[3])
            if gap < 120 and _horizontal_gap(label_box, fig_box) < 140:
                score += 70 - int(gap * 0.2)
    return score, label_box, context.strip()


_REFERENCE_LEAD_RE = re.compile(
    r"(?i)(?:\brefer(?:\s+to)?|\bto|\bsee|\bshown|\bgiven|\bin|\bfrom|\bof|\busing|\blike|"
    r"\bas|\band|\bor|\bwith|\bthe|\bis|\bare|\bat|\bon|\bby|\(|,)\s*$"
)


def _line_text(line: dict[str, Any]) -> str:
    return re.sub(r"\s+", " ", "".join(s.get("text", "") for s in line.get("spans", []))).strip()


def _is_inline_figure_reference(page: fitz.Page, rect: fitz.Rect) -> bool:
    """True for "refer to Fig. 12.4" / "shown in Fig. 12.14" — a mention in prose,
    not the printed caption under a figure (also when the mention wraps to a new line)."""
    best: tuple[float, list[dict[str, Any]], int] | None = None
    for block in page.get_text("dict")["blocks"]:
        if block.get("type") != 0:
            continue
        lines = block["lines"]
        for i, line in enumerate(lines):
            lr = fitz.Rect(line["bbox"])
            if not lr.intersects(rect):
                continue
            overlap = min(lr.y1, rect.y1) - max(lr.y0, rect.y0)
            if best is None or overlap > best[0]:
                best = (overlap, lines, i)
    if best is None:
        return False
    _, lines, i = best
    # A line holding nothing but the label ("Fig. 11.8") is a caption, even when PyMuPDF
    # groups it into a block with the paragraph beside it.
    if re.fullmatch(r"(?i)fig(?:ure)?\.?\s*\d+(?:\.\d+)*\s*[.:]?", _line_text(lines[i])):
        return False
    line_rect = fitz.Rect(lines[i]["bbox"])
    after = page.get_text(
        "text", clip=fitz.Rect(rect.x1 + 0.2, line_rect.y0, line_rect.x1 + 1, line_rect.y1)
    ).strip()
    # "(Fig. 12.9)." or "Fig. 12.2 shows …" — captions continue with ":" / "." / nothing.
    if after.startswith(")") or re.match(r"[a-z]", after):
        return True
    before = ""
    if rect.x0 - line_rect.x0 >= 2:
        before = page.get_text(
            "text", clip=fitz.Rect(line_rect.x0, line_rect.y0, rect.x0 - 0.5, line_rect.y1)
        )
        before = re.sub(r"\s+", " ", before or "").strip()
    if before:
        # Captions of two pictures printed side by side can share one text line; a wide
        # blank gap before the label means it starts its own caption column.
        words_before = page.get_text(
            "words", clip=fitz.Rect(line_rect.x0, line_rect.y0, rect.x0 - 0.5, line_rect.y1)
        )
        if words_before and rect.x0 - max(w[2] for w in words_before) > 18:
            return False
        if _REFERENCE_LEAD_RE.search(before):
            return True
        # "Fig. 2.4. The Qutub Minar. Fig. 2.5. …" — a second caption on the same line.
        if re.search(r"[.!?]\s*$", before):
            return False
        return len(re.findall(r"[A-Za-z]{2,}", before)) >= 4
    if i == 0:
        return False
    if fitz.Rect(lines[i - 1]["bbox"]).y1 > line_rect.y0 + 2:
        return False  # the "previous" line is beside this one (a neighbouring caption), not above it
    prev = _line_text(lines[i - 1])
    # "(a)" sub-panel markers or short headers above a caption are not running prose.
    if len(re.findall(r"[A-Za-z]{2,}", prev)) < 3:
        return False
    return not re.search(r"[.!?:]\s*$", prev)


# "Fig. 1.2. (2) Robinson Projection" — the panel marker printed right after the label.
_PANEL_AFTER_LABEL_RE = re.compile(r"^\s*[.:]?\s*\(\s*([0-9]{1,2}|[a-hA-H]|iv|v?i{1,3}|v)\s*\)")
_FIRST_PANELS = frozenset({"1", "a", "i"})


def _panel_after_label(page: fitz.Page, rect: fitz.Rect) -> str | None:
    """Panel id ("1", "2", "a", …) printed just after a figure label, else None."""
    try:
        tail = page.get_textbox(fitz.Rect(rect.x1, rect.y0 - 1, rect.x1 + 45, rect.y1 + 1))
    except Exception:
        return None
    m = _PANEL_AFTER_LABEL_RE.match(tail or "")
    return m.group(1).lower() if m else None


def label_key(label: dict[str, Any]) -> str:
    """Label identity: panels of one figure ("1.2" (1) and (2)) are separate pictures."""
    panel = label.get("panel")
    return f"{label['fig_number']}#{panel}" if panel else label["fig_number"]


def _panel_label_rect(label: dict[str, Any]) -> fitz.Rect | None:
    """Only panels pin their own label; plain figures keep the page-wide label search."""
    return label.get("label_rect") if label.get("panel") else None


def is_later_panel(panel: str | None) -> bool:
    return bool(panel) and panel not in _FIRST_PANELS


def _find_figure_labels(
    page: fitz.Page,
    figures: list[dict[str, Any]],
    figure_captions: list[dict[str, Any]],
    dpi: int,
) -> list[dict[str, Any]]:
    labels_by_number: dict[str, dict[str, Any]] = {}
    for match in FIGURE_LABEL_RE.finditer(page.get_text()):
        label_text = match.group(0)
        fig_number = match.group(1)
        for rect in page.search_for(label_text):
            if _is_inline_figure_reference(page, rect):
                continue
            score, label_box, context = _score_label_candidate(
                page, rect, fig_number, figures, figure_captions, dpi
            )
            candidate = {
                "fig_number": fig_number,
                "panel": _panel_after_label(page, rect),
                "label_text": label_text,
                "label_rect": fitz.Rect(rect),
                "label_box": label_box,
                "score": score,
                "context": context,
            }
            key = label_key(candidate)
            current = labels_by_number.get(key)
            if current is None or score > current["score"]:
                labels_by_number[key] = candidate
    return list(labels_by_number.values())


def _figure_match_score(label_box: tuple[int, int, int, int], figure_box: tuple[int, int, int, int]) -> float:
    if label_box[3] < figure_box[1] - 40:
        return float("inf")
    vertical_gap = max(0, label_box[1] - figure_box[3])
    if label_box[1] < figure_box[3]:
        vertical_gap = max(0, figure_box[1] - label_box[3]) * 0.5
    horizontal_penalty = _horizontal_gap(label_box, figure_box)
    if _horizontal_overlap(label_box, figure_box) > 0:
        horizontal_penalty *= 0.35
    return vertical_gap * 2.5 + horizontal_penalty * 0.4


def _caption_fig_number_mismatch(caption: str, fig_number: str) -> bool:
    """True when OCR/layout caption names a different Fig. number."""
    m = FIGURE_LABEL_RE.search(caption or "")
    if not m:
        return False
    return m.group(1) != fig_number


def _is_shallow_figure_crop(
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> bool:
    """Reject thin layout strips (ants row, caption-only) mistaken for figures."""
    sane = _sanitize_box(box, width=image_size[0], height=image_size[1])
    if sane is None:
        return True
    xmin, ymin, xmax, ymax = sane
    w, h = xmax - xmin, ymax - ymin
    if h < 150 or w < 120:
        return True
    area = w * h
    if area < 28_000 and max(w, h) / max(1, min(w, h)) > 2.2:
        return True
    return False


def _vector_figure_for_label(page: fitz.Page, label: dict[str, Any]) -> Any | None:
    """Figure located from the PDF's own drawings when it is a vector diagram.

    Returns None for raster photos (the embedded-image path keeps their original pixels)
    and when no drawing belongs to the label, so callers fall back to layout boxes.
    """
    from app.services.pdf_extract_pipeline.vector_figure import (
        locate_figure,
        page_text_lines,
        prose_mask_rects,
    )

    rect = label.get("label_rect")
    if rect is None:
        return None
    try:
        lines = page_text_lines(page)
        others = [
            lbl["label_rect"]
            for lbl in label.get("page_labels") or []
            if lbl is not label and lbl.get("label_rect") is not None
        ]
        vec = locate_figure(page, rect, lines=lines, other_label_rects=others)
        if vec is None or vec.vector_paths < 3:
            return None
        if vec.core.width < 40 and vec.core.height < 40:
            return None  # a stray tick/marker, not the figure
        core_area = max(1.0, vec.core.width * vec.core.height)
        img_area = 0.0
        for info in page.get_image_info():
            if int(info.get("width") or 0) <= 2:
                continue
            inter = fitz.Rect(info["bbox"]) & vec.core
            if not inter.is_empty:
                img_area += inter.width * inter.height
        if img_area > 0.6 * core_area:
            return None  # mostly a photo
        vec.mask = prose_mask_rects(page, vec, lines=lines)
        return vec
    except Exception:
        return None


def _resolve_figure_box(
    page: fitz.Page,
    *,
    label: dict[str, Any],
    layout_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    dpi: int,
) -> tuple[int, int, int, int]:
    """Vector diagram geometry first; else refine layout box / embedded photos above the label."""
    vec = _vector_figure_for_label(page, label)
    if vec is not None:
        label["vector_figure"] = vec
        return pdf_rect_to_image_box(vec.rect, dpi)
    fig_number = label["fig_number"]
    refined = refine_figure_box(
        page,
        layout_box=layout_box,
        label_box=label["label_box"],
        fig_number=fig_number,
        image_size=image_size,
        dpi=dpi,
        label_rect_hint=_panel_label_rect(label),
    )
    if not _is_shallow_figure_crop(refined, image_size):
        return refined
    # ponytail: vector diagrams (e.g. Fig 2.6 rain gauge) refine to a shallow strip;
    # keep the layout box when refinement collapses height but YOLO still saw a tall region.
    refined_sane = _sanitize_box(refined, width=image_size[0], height=image_size[1])
    layout_sane = _sanitize_box(layout_box, width=image_size[0], height=image_size[1])
    if refined_sane and layout_sane:
        refined_h = refined_sane[3] - refined_sane[1]
        layout_h = layout_sane[3] - layout_sane[1]
        if (
            layout_h >= max(200, refined_h * 2)
            and not _is_shallow_figure_crop(layout_box, image_size)
        ):
            return layout_box
    fallback = _fallback_figure_box(label["label_box"], image_size, figure_height=420)
    embedded_first = refine_figure_box(
        page,
        layout_box=fallback,
        label_box=label["label_box"],
        fig_number=fig_number,
        image_size=image_size,
        dpi=dpi,
        label_rect_hint=_panel_label_rect(label),
    )
    if _box_area(embedded_first) > _box_area(refined) * 1.25:
        return embedded_first
    return refined


def _caption_for_numbered_figure(
    page: fitz.Page,
    label: dict[str, Any],
    figure_box: tuple[int, int, int, int],
    figure_captions: list[dict[str, Any]],
    image_size: tuple[int, int],
    dpi: int,
) -> str:
    fig_number = label["fig_number"]
    rect = label.get("label_rect")
    if rect is not None:
        from app.services.pdf_extract_pipeline.vector_figure import printed_caption

        printed = printed_caption(page, rect)
        if printed and not _caption_fig_number_mismatch(printed, fig_number):
            return printed[:500]
    caption = _caption_for_label(
        page, label["label_box"], image_size, dpi, fig_number=fig_number
    )
    layout_cap = _caption_from_layout(figure_box, figure_captions, page, image_size, dpi)
    if layout_cap and not _caption_fig_number_mismatch(layout_cap, fig_number):
        caption = layout_cap or caption
    if not caption or _caption_fig_number_mismatch(caption, fig_number):
        caption = label.get("context") or label["label_text"] or f"Fig. {fig_number}"
    return caption[:500]


def _is_prose_orphan_caption(caption: str) -> bool:
    cap = re.sub(r"\s+", " ", (caption or "").strip())
    if len(cap) < 14:
        return True
    if FIGURE_LABEL_RE.search(cap):
        return False
    # OCR/layout crumbs like "nitor the weather around us?"
    if cap and cap[0].islower():
        return True
    words = cap.split()
    if len(words) <= 4 and not cap[:1].isupper():
        return True
    return False


def _skip_intro_collage_orphan(
    box: tuple[int, int, int, int],
    page_assigned_boxes: list[tuple[int, int, int, int]],
    image_size: tuple[int, int],
    *,
    has_numbered_on_page: bool,
) -> bool:
    """Drop footer-band collage crumbs below a full-width hero figure (Ch.2 p.1)."""
    if not has_numbered_on_page or not page_assigned_boxes:
        return False
    img_w, _ = image_size
    wide = [b for b in page_assigned_boxes if (b[2] - b[0]) / max(1, img_w) > 0.72]
    if not wide:
        return False
    anchor_bottom = max(b[3] for b in wide)
    return box[1] >= anchor_bottom - 40


def _orphan_caption_duplicates_numbered(caption: str, assigned_numbers: set[str]) -> bool:
    m = FIGURE_LABEL_RE.search(caption or "")
    return bool(m and m.group(1) in assigned_numbers)


def _should_skip_orphan_figure(
    box: tuple[int, int, int, int],
    caption: str,
    page_assigned_boxes: list[tuple[int, int, int, int]],
    image_size: tuple[int, int],
    *,
    assigned_numbers: set[str],
    has_numbered_on_page: bool,
) -> bool:
    if not has_numbered_on_page:
        return False
    if _is_prose_orphan_caption(caption):
        return True
    if _orphan_caption_duplicates_numbered(caption, assigned_numbers):
        return True
    if _skip_intro_collage_orphan(box, page_assigned_boxes, image_size, has_numbered_on_page=True):
        return True
    if any(boxes_overlap_ratio(box, other) >= 0.28 for other in page_assigned_boxes):
        return True
    sane = _sanitize_box(box, width=image_size[0], height=image_size[1])
    if sane:
        w, h = sane[2] - sane[0], sane[3] - sane[1]
        if w < 140 and h < 140:
            return True
    return False


def _assign_labels_to_figures(
    labels: list[dict[str, Any]],
    figures: list[dict[str, Any]],
    max_score: float = 500,
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    pairings: list[tuple[float, dict[str, Any], dict[str, Any]]] = []
    for label in labels:
        for figure in figures:
            score = _figure_match_score(label["label_box"], figure["box"])
            if score < max_score:
                pairings.append((score, label, figure))
    pairings.sort(key=lambda x: x[0])
    used_numbers: set[str] = set()
    used_figures: set[int] = set()
    assignments: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for _, label, figure in pairings:
        if label_key(label) in used_numbers:
            continue
        fid = id(figure)
        if fid in used_figures:
            continue
        used_numbers.add(label_key(label))
        used_figures.add(fid)
        assignments.append((label, figure))
    return assignments


def _fallback_figure_box(
    label_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    figure_height: int = 300,
) -> tuple[int, int, int, int]:
    xmin, ymin, xmax, ymax = label_box
    width = max(220, xmax - xmin + 40)
    cx = (xmin + xmax) / 2
    crop_xmin = max(0, int(cx - width / 2))
    crop_xmax = min(image_size[0], int(cx + width / 2))
    crop_ymax = max(0, int(ymin - 8))
    crop_ymin = max(0, int(crop_ymax - figure_height))
    return crop_xmin, crop_ymin, crop_xmax, crop_ymax


def _caption_for_label(
    page: fitz.Page,
    label_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    dpi: int,
    *,
    fig_number: str | None = None,
) -> str:
    xmin, ymin, xmax, ymax = label_box
    line_box = (
        max(0, xmin - 40),
        max(0, ymin - 8),
        min(image_size[0], xmax + 360),
        min(image_size[1], ymax + 12),
    )
    line_text = _text_from_region(page, line_box, image_size, dpi)
    if fig_number and re.search(rf"(?i)fig\.?\s*{re.escape(fig_number)}\b", line_text):
        cleaned = re.sub(r"\s+", " ", line_text.strip())
        if len(cleaned) >= 8:
            return cleaned[:500]

    search_box = (
        max(0, xmin - 30),
        ymax,
        min(image_size[0], xmax + 220),
        min(image_size[1], ymax + 180),
    )
    below = _text_from_region(page, search_box, image_size, dpi)
    return below or line_text


def _nearby_text_for_figure(
    page: fitz.Page,
    figure_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    dpi: int,
) -> tuple[str, str]:
    xmin, ymin, xmax, ymax = figure_box
    above_box = (
        max(0, xmin - 50),
        max(0, ymin - 460),
        min(image_size[0], xmax + 50),
        ymin,
    )
    below_box = (
        max(0, xmin - 40),
        ymax,
        min(image_size[0], xmax + 220),
        min(image_size[1], ymax + 180),
    )
    return (
        _text_from_region(page, above_box, image_size, dpi),
        _text_from_region(page, below_box, image_size, dpi),
    )


def _caption_from_layout(
    figure_box: tuple[int, int, int, int],
    figure_captions: list[dict[str, Any]],
    page: fitz.Page,
    image_size: tuple[int, int],
    dpi: int,
) -> str:
    best: tuple[float, str] | None = None
    for cap in figure_captions:
        cap_box = cap["box"]
        if cap_box[1] < figure_box[3] - 30:
            continue
        gap = cap_box[1] - figure_box[3]
        if gap > 220:
            continue
        overlap = _horizontal_overlap(figure_box, cap_box)
        if overlap <= 0:
            continue
        text = cap.get("text") or _text_from_region(page, cap_box, image_size, dpi)
        score = overlap - gap * 0.2
        if text.strip() and (best is None or score > best[0]):
            best = (score, text.strip())
    return best[1][:500] if best else ""


def _find_table_number(text: str) -> str | None:
    m = TABLE_NUMBER_RE.search(text or "")
    return m.group(1) if m else None


_SENTENCE_END_RE = re.compile(r"[.!?]\s*$")


def _caption_like(text: str) -> bool:
    """Short title-style line (e.g. "Indian Astronomical Observatory, Hanle") — not a
    sentence fragment pulled from the surrounding paragraph."""
    t = re.sub(r"\s+", " ", (text or "").strip())
    if not t or _is_prose_orphan_caption(t):
        return False
    if re.search(r"(?i)\breprint\b|not\s+to\s+be\s+republished|\btextbook\s+of\b|\|", t):
        return False
    if FIGURE_LABEL_RE.search(t):
        return True
    words = t.split()
    if len(words) > 14 or t.endswith("?"):
        return False
    if not (t[0].isupper() or t[0] in "(“\"'"):
        return False
    # A full sentence or a clause cut off mid-line is body text, not a caption.
    if len(words) >= 8 and _SENTENCE_END_RE.search(t):
        return False
    if len(words) >= 6 and re.search(r"\b(is|are|was|were|has|have|can|will|used)\b", t, re.I):
        return False
    return not re.search(r"\b(the|a|an|of|to|in|and|is|are|which|that|with)$", t, re.I)


def _caption_from_embedded_context(
    page: fitz.Page,
    rect: fitz.Rect,
    nearby_before: str,
    nearby_after: str,
) -> str:
    """Caption-like line next to an embedded photo from the PDF text layer; "" when the
    neighbours are only body text (vision description fills in later)."""
    first_after = next((ln for ln in (nearby_after or "").splitlines() if ln.strip()), "")
    last_before = next((ln for ln in reversed((nearby_before or "").splitlines()) if ln.strip()), "")
    below = page.get_text(
        "text",
        clip=fitz.Rect(rect.x0 - 20, rect.y1, rect.x1 + 40, min(page.rect.height, rect.y1 + 40)),
    )
    for cand in (below, first_after, last_before):
        cand = re.sub(r"\s+", " ", (cand or "").strip())
        if _caption_like(cand):
            return cand[:500]
    return ""


def _embedded_teaching_rects_in_image_box(
    page: fitz.Page,
    figure_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    *,
    dpi: int,
) -> list[fitz.Rect]:
    """Embedded PDF photos whose center lies inside a layout figure box."""
    from app.services.pdf_extract_pipeline.embedded_figure_refinement import (
        list_embedded_figure_rects,
    )

    layout_rect = image_box_to_pdf_rect(figure_box, page.rect, image_size, dpi)
    pw, ph = page.rect.width, page.rect.height
    page_area = pw * ph
    hits: list[fitz.Rect] = []
    for rect in list_embedded_figure_rects(page):
        if page_area > 0 and (rect.width * rect.height) / page_area > 0.40:
            continue
        if rect.width * rect.height < 8000:
            continue
        cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
        if layout_rect.contains(fitz.Point(cx, cy)):
            hits.append(rect)
    return hits


def _layout_box_spans_multiple_photos(
    page: fitz.Page,
    figure_box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    *,
    dpi: int,
) -> bool:
    return len(_embedded_teaching_rects_in_image_box(page, figure_box, image_size, dpi=dpi)) >= 2


def _caption_line_rect(page: fitz.Page, rect: fitz.Rect) -> fitz.Rect:
    """The whole printed line a "Fig. N" label starts (captions are centred under their picture)."""
    cx, cy = (rect.x0 + rect.x1) / 2, (rect.y0 + rect.y1) / 2
    try:
        blocks = page.get_text("dict").get("blocks", [])
    except Exception:
        return rect
    for block in blocks:
        for line in block.get("lines", []):
            box = fitz.Rect(line.get("bbox"))
            if box.x0 - 1 <= cx <= box.x1 + 1 and box.y0 - 1 <= cy <= box.y1 + 1:
                return box | rect
    return rect


def _caption_column(page: fitz.Page, label: dict[str, Any]) -> tuple[float, float] | None:
    """When another figure's caption sits beside this one on the same row (two photos side by
    side, e.g. Fig. 1.3 plankton | Fig. 1.4 whale), the x-range this caption owns: halfway to
    each neighbouring caption. None when the caption has its row to itself."""
    me_label = label.get("label_rect")
    if me_label is None:
        return None
    me = _caption_line_rect(page, me_label)
    lo, hi = 0.0, float(page.rect.width)
    found = False
    for other in label.get("page_labels") or []:
        r = other.get("label_rect")
        if other is label or r is None or label_key(other) == label_key(label):
            continue
        if min(r.y1, me_label.y1) - max(r.y0, me_label.y0) < 0.5 * min(r.height, me_label.height):
            continue  # not on the same printed row
        o = _caption_line_rect(page, r)
        if o.x0 >= me.x1 - 2:
            hi = min(hi, (me.x1 + o.x0) / 2)
            found = True
        elif o.x1 <= me.x0 + 2:
            lo = max(lo, (o.x1 + me.x0) / 2)
            found = True
    return (lo, hi) if found and hi - lo > 40 else None


def _narrow_to_caption_column(
    page: fitz.Page,
    label: dict[str, Any],
    box: tuple[int, int, int, int],
    image_size: tuple[int, int],
    *,
    dpi: int,
) -> tuple[int, int, int, int]:
    """A crop spanning a neighbour's picture is cut back to the pictures above its own caption.

    The layout model often returns one region for two photos printed side by side, and the
    embedded-photo refinement unions "panels" on one row; both give every caption on that row
    the same merged crop, so one figure is lost as a duplicate.
    """
    col = _caption_column(page, label)
    if col is None:
        return box
    lo, hi = col
    rect = image_box_to_pdf_rect(box, page.rect, image_size, dpi)
    if rect.x0 >= lo - 2 and rect.x1 <= hi + 2:
        return box
    photos = [
        r
        for r in _embedded_teaching_rects_in_image_box(page, box, image_size, dpi=dpi)
        if lo <= (r.x0 + r.x1) / 2 < hi
    ]
    if photos:
        x0, x1 = min(r.x0 for r in photos), max(r.x1 for r in photos)
        y0 = min(rect.y0, min(r.y0 for r in photos))
    else:
        x0, x1, y0 = max(rect.x0, lo), min(rect.x1, hi), rect.y0
    narrowed = fitz.Rect(x0, y0, x1, rect.y1) & page.rect
    if narrowed.is_empty or narrowed.width < 30:
        return box
    return pdf_rect_to_image_box(narrowed, dpi)


def _extract_embedded_pdf_figures(
    page: fitz.Page,
    image: Image.Image,
    *,
    dpi: int,
    page_no: int,
    page_assigned_boxes: list[tuple[int, int, int, int]],
    assigned_numbers: set[str] | None = None,
) -> list[ExtractedAsset]:
    """
    Supplement layout YOLO with embedded PDF XObject images.

    NCERT collage pages often place teaching photos as embedded JPEGs that YOLO
  misses while detecting unrelated regions (e.g. activity photos at page bottom).
    """
    from app.services.pdf_extract_pipeline.embedded_figure_refinement import (
        list_embedded_figure_rects,
    )

    pw, ph = page.rect.width, page.rect.height
    page_area = pw * ph
    out: list[ExtractedAsset] = []
    assigned = list(page_assigned_boxes)

    for rect in sorted(
        list_embedded_figure_rects(page),
        key=lambda r: -(r.width * r.height),
    ):
        if page_area > 0:
            area_frac = (rect.width * rect.height) / page_area
            if area_frac > 0.40:
                continue
        if rect.width * rect.height < 12000:
            continue

        box = pdf_rect_to_image_box(rect, dpi)
        if _box_area(box) < 4000:
            continue
        if is_near_duplicate_box(box, assigned):
            continue

        nearby_before, nearby_after = _nearby_text_for_figure(page, box, image.size, dpi)
        caption = _caption_from_embedded_context(page, rect, nearby_before, nearby_after)
        if is_prose_figure_region(page, box, image.size, dpi, caption=caption):
            continue
        if assigned_numbers and _should_skip_orphan_figure(
            box,
            caption,
            page_assigned_boxes,
            image.size,
            assigned_numbers=assigned_numbers,
            has_numbered_on_page=True,
        ):
            continue

        out.append(
            ExtractedAsset(
                asset_type="figure",
                page_no=page_no,
                image_bytes=_figure_image_bytes(page, image, box, image.size, dpi),
                number=None,
                caption=caption,
                nearby_before=nearby_before,
                nearby_after=nearby_after,
                bbox=box,
                source="embedded_pdf",
            )
        )
        assigned.append(box)

    return out


def extract_assets_from_page(
    page_extraction: PageExtraction,
    page: fitz.Page,
    *,
    dpi: int,
    document_has_fig_numbers: bool,
    table_structured: dict[int, str] | None = None,
    assigned_fig_numbers: set[str] | None = None,
    assigned_figure_boxes: list[tuple[int, int, int, int]] | None = None,
) -> list[ExtractedAsset]:
    image = page_extraction.pil_image
    if image is None:
        return []
    image_size = image.size
    page_no = page_extraction.page_no + 1

    figures: list[dict[str, Any]] = []
    figure_captions: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    table_captions: list[dict[str, Any]] = []
    formulas: list[dict[str, Any]] = []

    for det in page_extraction.layout_dets:
        box = det.bbox
        item = {"det": det, "box": box}
        cat = det.category_type
        if cat == "figure":
            figures.append(item)
        elif cat == "figure_caption":
            figure_captions.append(item)
        elif cat == "table":
            tables.append(item)
        elif cat == "table_caption":
            table_captions.append(item)
        elif cat in ("isolate_formula", "isolated", "inline"):
            formulas.append(item)

    for caption in table_captions:
        caption["text"] = _text_from_region(page, caption["box"], image_size, dpi)

    assets: list[ExtractedAsset] = []
    global_assigned_numbers = assigned_fig_numbers or set()
    page_assigned_boxes = list(assigned_figure_boxes or [])
    figure_labels = _find_figure_labels(page, figures, figure_captions, dpi)
    for _lbl in figure_labels:
        _lbl["page_labels"] = figure_labels
    assignments = _assign_labels_to_figures(figure_labels, figures)
    assigned_numbers = {label_key(lbl) for lbl, _ in assignments}
    # Base numbers ("1.2"): an unnumbered crop whose caption reads "Fig. 1.2" is a duplicate.
    assigned_bases = {lbl["fig_number"] for lbl, _ in assignments}
    assigned_ids = {id(fig) for _, fig in assignments}

    for label, figure in assignments:
        box = figure["box"]
        if _box_area(box) < 4000:
            continue
        fig_number = label["fig_number"]
        box = _resolve_figure_box(
            page,
            label=label,
            layout_box=box,
            image_size=image_size,
            dpi=dpi,
        )
        if label.get("vector_figure") is None:
            box = _narrow_to_caption_column(page, label, box, image_size, dpi=dpi)
        if label.get("vector_figure") is None and _is_shallow_figure_crop(box, image_size):
            from app.services.pdf_extract_pipeline.embedded_figure_refinement import (
                try_extract_embedded_jpeg_bytes,
            )
            from app.services.pdf_extract_pipeline.raster import image_box_to_pdf_rect

            layout_rect = image_box_to_pdf_rect(box, page.rect, image_size, dpi)
            if not try_extract_embedded_jpeg_bytes(page, fig_number, layout_rect, label_rect=_panel_label_rect(label)):
                continue
        nearby_before, nearby_after = _nearby_text_for_figure(page, box, image_size, dpi)
        caption = _caption_for_numbered_figure(
            page, label, box, figure_captions, image_size, dpi
        )
        assets.append(
            ExtractedAsset(
                asset_type="figure",
                page_no=page_no,
                image_bytes=_figure_image_bytes(
                    page, image, box, image_size, dpi, fig_number=fig_number,
                    vector=label.get("vector_figure"), label_rect=_panel_label_rect(label),
                ),
                number=fig_number,
                panel=label.get("panel"),
                caption=caption,
                nearby_before=nearby_before,
                nearby_after=nearby_after,
                bbox=box,
                source="layout",
            )
        )
        if not assets[-1].image_bytes:
            assets.pop()
            continue
        page_assigned_boxes.append(box)

    for label in figure_labels:
        fig_number = label["fig_number"]
        if label_key(label) in assigned_numbers:
            continue
        if not label.get("panel") and fig_number in global_assigned_numbers:
            continue
        seed = _fallback_figure_box(label["label_box"], image_size)
        if _box_area(seed) < 4000:
            continue
        box = _resolve_figure_box(
            page,
            label=label,
            layout_box=seed,
            image_size=image_size,
            dpi=dpi,
        )
        if label.get("vector_figure") is None:
            box = _narrow_to_caption_column(page, label, box, image_size, dpi=dpi)
        if label.get("vector_figure") is None and _is_shallow_figure_crop(box, image_size):
            from app.services.pdf_extract_pipeline.embedded_figure_refinement import (
                try_extract_embedded_jpeg_bytes,
            )
            from app.services.pdf_extract_pipeline.raster import image_box_to_pdf_rect

            layout_rect = image_box_to_pdf_rect(box, page.rect, image_size, dpi)
            if not try_extract_embedded_jpeg_bytes(page, fig_number, layout_rect, label_rect=_panel_label_rect(label)):
                continue
        caption = _caption_for_numbered_figure(
            page, label, box, figure_captions, image_size, dpi
        )
        # Vector crops paint out any body text inside them, so prose overlap is not a reason to drop.
        if label.get("vector_figure") is None and is_prose_figure_region(
            page, box, image_size, dpi, caption=caption
        ):
            continue
        assets.append(
            ExtractedAsset(
                asset_type="figure",
                page_no=page_no,
                image_bytes=_figure_image_bytes(
                    page, image, box, image_size, dpi, fig_number=fig_number,
                    vector=label.get("vector_figure"), label_rect=_panel_label_rect(label),
                ),
                number=fig_number,
                panel=label.get("panel"),
                caption=caption,
                bbox=box,
                source="layout_fallback",
            )
        )
        page_assigned_boxes.append(box)

    has_numbered_on_page = bool(assigned_numbers)
    orphan_source = "layout_unnumbered" if not document_has_fig_numbers else "layout_orphan"
    for fig in figures:
        if id(fig) in assigned_ids:
            continue
        box = fig["box"]
        if _box_area(box) < 4000:
            continue
        if is_near_duplicate_box(box, page_assigned_boxes):
            continue
        if _layout_box_spans_multiple_photos(page, box, image_size, dpi=dpi):
            continue
        nearby_before, nearby_after = _nearby_text_for_figure(page, box, image_size, dpi)
        section = section_heading_above_figure(page, box, image_size, dpi)
        last_before = nearby_before.splitlines()[-1].strip()[:200] if nearby_before else ""
        caption = section or (last_before if _caption_like(last_before) else "")
        if is_prose_figure_region(page, box, image_size, dpi, caption=caption):
            continue
        if has_numbered_on_page and _should_skip_orphan_figure(
            box,
            caption,
            page_assigned_boxes,
            image_size,
            assigned_numbers=assigned_bases,
            has_numbered_on_page=True,
        ):
            continue
        if document_has_fig_numbers:
            sane = _sanitize_box(box, width=image_size[0], height=image_size[1])
            if sane:
                w, h = sane[2] - sane[0], sane[3] - sane[1]
                if w < 140 and h < 140:
                    continue
        assets.append(
            ExtractedAsset(
                asset_type="figure",
                page_no=page_no,
                image_bytes=_figure_image_bytes(page, image, box, image_size, dpi),
                number=None,
                caption=caption,
                nearby_before=nearby_before,
                nearby_after=nearby_after,
                bbox=box,
                source=orphan_source,
            )
        )
        page_assigned_boxes.append(box)

    for formula in formulas:
        box = formula["box"]
        if _box_area(box) < 400:
            continue
        latex = formula["det"].latex or ""
        pdf_math = extract_formula_text_from_pdf(page, box, image_size, dpi)
        structured = merge_formula_structured_text(pdf_math, latex)
        expanded_box = expand_formula_bbox(box, image_size)
        assets.append(
            ExtractedAsset(
                asset_type="formula",
                page_no=page_no,
                image_bytes=_crop_formula_box(image, box),
                structured_text=structured,
                bbox=expanded_box,
                source="layout",
            )
        )

    for idx, table in enumerate(tables, start=1):
        box = table["box"]
        caption_item = None
        if table_captions:
            caption_item = min(
                table_captions,
                key=lambda c: abs(_box_center(c["box"])[1] - _box_center(box)[1]),
            )
        caption_text = caption_item["text"] if caption_item else ""
        table_number = _find_table_number(caption_text)
        structured = ""
        if table_structured and idx - 1 in table_structured:
            structured = table_structured[idx - 1]
        assets.append(
            ExtractedAsset(
                asset_type="table",
                page_no=page_no,
                image_bytes=_figure_image_bytes(page, image, box, image_size, dpi),
                number=table_number,
                caption=caption_text,
                structured_text=structured,
                bbox=box,
                source="layout",
            )
        )

    assets.extend(
        _extract_embedded_pdf_figures(
            page,
            image,
            dpi=dpi,
            page_no=page_no,
            page_assigned_boxes=page_assigned_boxes,
            assigned_numbers=assigned_bases,
        )
    )

    return [a for a in assets if a.image_bytes]
