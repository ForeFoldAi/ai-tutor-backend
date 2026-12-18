"""Two photos printed side by side, each with its own caption (NCERT Class 8 Geography
Fig. 1.3 plankton | Fig. 1.4 whale): each figure must be cropped to its own photo."""

from __future__ import annotations

import fitz

from app.services.pdf_extract_pipeline.figure_pairing import (
    _find_figure_labels,
    _narrow_to_caption_column,
)
from app.services.pdf_extract_pipeline.raster import image_box_to_pdf_rect, pdf_rect_to_image_box

DPI = 144


def _photo(color: tuple[int, int, int]) -> bytes:
    pix = fitz.Pixmap(fitz.csRGB, fitz.IRect(0, 0, 120, 90), False)
    pix.set_rect(pix.irect, color)
    return pix.tobytes("png")


def _page() -> fitz.Page:
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(20, 20, 290, 220), stream=_photo((40, 60, 200)))
    page.insert_image(fitz.Rect(300, 20, 575, 220), stream=_photo((10, 90, 120)))
    page.insert_text((60, 236), "Fig. 1.3. Fluorescent plankton on a beach", fontsize=9)
    page.insert_text((330, 236), "Fig. 1.4. The blue whale, the largest mammal", fontsize=9)
    page.insert_text((60, 300), "As we saw, world map projections on a flat surface are tricky.", fontsize=11)
    return page


def test_merged_side_by_side_box_is_narrowed_to_each_caption():
    page = _page()
    labels = _find_figure_labels(page, [], [], DPI)
    for lbl in labels:
        lbl["page_labels"] = labels
    by_num = {l["fig_number"]: l for l in labels}
    assert set(by_num) == {"1.3", "1.4"}
    size = (int(595 * DPI / 72), int(842 * DPI / 72))
    merged = pdf_rect_to_image_box(fitz.Rect(15, 15, 580, 225), DPI)  # one layout region for both

    left = image_box_to_pdf_rect(_narrow_to_caption_column(page, by_num["1.3"], merged, size, dpi=DPI), page.rect, size, DPI)
    right = image_box_to_pdf_rect(_narrow_to_caption_column(page, by_num["1.4"], merged, size, dpi=DPI), page.rect, size, DPI)
    assert left.x0 < 25 and 285 < left.x1 < 296
    assert 295 < right.x0 < 305 and right.x1 > 570


def test_caption_alone_on_its_row_keeps_box():
    doc = fitz.open()
    page = doc.new_page(width=595, height=842)
    page.insert_image(fitz.Rect(20, 20, 575, 220), stream=_photo((40, 60, 200)))
    page.insert_text((200, 236), "Fig. 2.1. A wide river valley", fontsize=9)
    labels = _find_figure_labels(page, [], [], DPI)
    for lbl in labels:
        lbl["page_labels"] = labels
    size = (int(595 * DPI / 72), int(842 * DPI / 72))
    box = pdf_rect_to_image_box(fitz.Rect(15, 15, 580, 225), DPI)
    assert _narrow_to_caption_column(page, labels[0], box, size, dpi=DPI) == box
