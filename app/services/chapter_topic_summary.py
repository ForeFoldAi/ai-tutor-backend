"""One or two sentences on every topic of a chapter ("summarize the topics of this chapter").

The AI only writes the sentences; the topic list itself comes from code, so no topic is ever
missing, and with no AI available the student still gets the plain list. (The chapter walkthrough
teaches two topics at a time, so a summary answered by it named 2 of 7 topics.)
"""

from __future__ import annotations

import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_MAX_CHARS = 14000  # all excerpts together: stays well under the provider's request limit
_MAX_TOPICS = 25
_LINE_RE = re.compile(r"^\W*(\d{1,2})\s*[|.):\-]+\s*(.+?)\s*$")
# Same chapter, same summary: saves the call when a whole class asks.
_cache: dict[tuple, dict[int, str]] = {}

_SYSTEM = (
    "You summarise the topics of one school textbook chapter for {level} students. "
    "For EVERY numbered topic write exactly one line: the number, then |, then 1-2 short, simple "
    "sentences (at most 35 words) saying what the topic is about and its main idea. "
    "Use only that topic's own text, and be exact about who does what; leave out anything the text "
    "does not say. Ignore exercises and word meanings. Do not repeat the title. If a topic has no text, write only "
    "the number and |. No introduction, no question, nothing else."
)


def _topic_texts(topics: list[dict[str, Any]], chunks: list[Any]) -> list[str]:
    """Each topic's own text: by page when the outline knows it, else between its headings."""
    from app.services.chapter_outline import _lesson_prose, _page

    ordered = sorted(chunks, key=_page)
    if all(t.get("page") is not None for t in topics):
        starts = [int(t["page"]) for t in topics]
        out = []
        for i, start in enumerate(starts):
            stop = starts[i + 1] if i + 1 < len(starts) else 10**6
            if topics[i].get("text_end_page") is not None:
                stop = min(stop, int(topics[i]["text_end_page"]) + 1)
            rows = [d for d in ordered if start <= _page(d) < max(stop, start + 1)]
            out.append(" ".join(filter(None, (_lesson_prose(getattr(d, "page_content", "") or "") for d in rows))))
        return out
    whole = "\n".join(getattr(d, "page_content", "") or "" for d in ordered)
    spots: list[int | None] = []
    after = 0
    for t in topics:
        title = r"\s+".join(re.escape(w) for w in (t.get("title") or "").split())
        num = re.escape((t.get("section_number") or "").strip())
        m = (re.compile(rf"{num}\.?\s+{title}", re.I).search(whole, after) if num else None) or re.compile(
            title, re.I
        ).search(whole, after)
        spots.append(m.start() if m else None)
        after = m.end() if m else after
    out = []
    for i, start in enumerate(spots):
        stop = next((s for s in spots[i + 1 :] if s is not None), len(whole))
        out.append(whole[start:stop] if start is not None else "")
    return out


def _shares(lengths: list[int], total: int) -> list[int]:
    """Split ``total`` characters: what short topics do not need goes to the long ones."""
    out = [0] * len(lengths)
    left = total
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    for n, i in enumerate(order):
        out[i] = min(lengths[i], left // (len(order) - n))
        left -= out[i]
    return out


def parse_summary_lines(raw: str, count: int) -> dict[int, str]:
    """``{0-based topic index: sentence}`` from the "1| ..." lines."""
    raw = re.sub(r"<think>[\s\S]*?</think>", "", raw or "")
    found: dict[int, str] = {}
    for line in raw.splitlines():
        m = _LINE_RE.match(line)
        if m and 1 <= int(m.group(1)) <= count and re.search(r"[A-Za-z]{3}", m.group(2)):
            found.setdefault(int(m.group(1)) - 1, m.group(2).strip(" *|"))
    return found


def topic_summaries(
    topics: list[dict[str, Any]], chunks: list[Any], *, chapter_id: int, class_level: str = "", subject_name: str = ""
) -> dict[int, str]:
    """Short summary per topic index; empty when the AI is not available."""
    from app.services.chapter_outline import _slices
    from app.services.llm_client import complete_sync

    topics = topics[:_MAX_TOPICS]
    if not topics or not chunks:
        return {}
    key = (chapter_id, tuple(t.get("title") or "" for t in topics))
    if key in _cache:
        return _cache[key]
    texts = [" ".join(text.split()) for text in _topic_texts(topics, chunks)]
    rows = []
    for i, (t, text, size) in enumerate(zip(topics, texts, _shares([len(x) for x in texts], _MAX_CHARS))):
        excerpt = _slices(text, 3, size // 3) if len(text) > size else text
        if len(text) < 120 and i + 1 < len(texts) and texts[i + 1]:
            # "I Too Had A Dream" is only a heading; its letter comes under "TO MY GRANDSON".
            excerpt = f"(only a heading; its text may be the start of the next part) {texts[i + 1][:900]}"
        rows.append(f"[{i + 1}. {t.get('title')}]\n{excerpt or '(no text)'}")
    try:
        raw = complete_sync(
            [
                {"role": "system", "content": _SYSTEM.format(level=(class_level or "school").replace("_", " ").title())},
                {"role": "user", "content": f"Subject: {subject_name}\n\n" + "\n\n".join(rows)},
            ],
            feature="chat",
            max_tokens=min(2000, 300 + 80 * len(topics)),
            temperature=0.2,
            timeout=25.0,
        )
    except Exception as exc:
        logger.warning("topic summaries failed for chapter %s: %s", chapter_id, exc)
        return {}
    found = parse_summary_lines(raw, len(topics))
    if len(found) == len(topics):  # a partial answer is tried again next time
        if len(_cache) > 200:
            _cache.clear()
        _cache[key] = found
    return found
