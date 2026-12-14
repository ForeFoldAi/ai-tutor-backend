"""Chapter brief: the chapter's key facts, sent with every question (chat and voice).

The search shows the model a few passages. A short brief of the WHOLE chapter keeps the
basics in view whatever the search returns: the book's own summary box, its definitions,
its formulas, its keywords and its section list.

Built from the chapter's own text with rules — no LLM call, so it costs no quota and cannot
invent anything. Cached per chapter (rebuilt when the chapter is re-indexed).
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)

_cache: "OrderedDict[str, str]" = OrderedDict()
_lock = threading.Lock()
_MAX_CACHED = 64

# Summary-box headings in NCERT books. The PDF text sometimes prints the heading AFTER the
# box (Ganita Prakash, older Science), so both sides of the heading are tried.
_SUMMARY_HEAD_RE = re.compile(
    r"(?im)^[ \t#]*(summary|snapshots?|before we move on|let us recap|key ?points|points to remember|"
    r"in a nutshell|what (?:have we|you have) (?:discussed|learnt|learned))[ \t.…]*$"
)
# Where a summary box ends (exercises, activities, page furniture).
_BOX_END_RE = re.compile(
    r"(?im)^[ \t#]*(keep the curiosity alive|let us enhance|questions and activities|think about it|"
    r"exercises?\b|figure it out|try\s*this|keywords|discover, design|a step further|"
    r"\d+\.\s|chapter \d+\.indd|reprint \d{4})"
)
BULLET_CHARS = r"[•Æ▪●◆■�]"
_BULLET_RE = re.compile(r"(?m)^[ \t]*(?:" + BULLET_CHARS + r"|[yz](?=\s+[A-Z])|-)\s+")
# Ingested text often runs a box's bullets together on one line: " \ufffd A \u2026 \ufffd B \u2026", " y A \u2026 y B".
_INLINE_BULLET_RE = re.compile(r"(?:\s+" + BULLET_CHARS + r"|(?<=[.)])\s+[yz])\s+(?=[A-Z(])")
_JUNK_LEAD_RE = re.compile(r"^(?:[\s,;:#\-]|" + BULLET_CHARS + r"|[yz]\s+(?=[A-Z]))+")
_FURNITURE_RE = re.compile(r"(?im)^.*(?:\.indd|reprint \d{4}|^\s*\d{1,3}\s*$).*$\n?")

_DEF_RE = re.compile(
    r"[^.?!\n]{8,180}?\b(?:is|are) (?:called|known as|defined as|termed|referred to as)\b[^.?!]{2,140}[.]"
    r"|[^.?!\n]{0,60}\bwe call\b[^.?!]{3,140}[.]",
    re.I,
)
_FORMULA_RE = re.compile(
    r"(?m)^[ \t]*([A-Z][A-Za-z ()]{1,40}\s*=\s*[A-Za-z0-9 ()×x*/÷+\-−^²³.√]{3,60})[ \t]*$"
)
_KEYWORDS_HEAD_RE = re.compile(r"(?im)^[ \t]*keywords?[ \t]*$")


def _text(d: Any) -> str:
    return getattr(d, "page_content", "") or ""


def chapter_text(ordered_chunks: list[Any]) -> str:
    """The chapter as one text, with the splitter's overlap between chunks removed."""
    out: list[str] = []
    prev = ""
    for d in ordered_chunks:
        t = _text(d)
        head = t.strip()[:60]
        if prev and len(head) >= 25:
            at = prev[-900:].find(head)
            if at >= 0:
                overlap = len(prev[-900:]) - at
                t = t.strip()[overlap:] if overlap < len(t.strip()) else ""
        out.append(t)
        prev = _text(d)
    return "\n".join(out)


def _clean_lines(block: str) -> str:
    block = _FURNITURE_RE.sub("", block)
    block = re.sub(r"(?m)^#+\s*", "", block)
    block = _INLINE_BULLET_RE.sub("\n\u2022 ", block)
    block = _SUMMARY_HEAD_RE.sub("", block)  # a repeated heading inside the box
    block = _BULLET_RE.sub("• ", block)
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    # Re-join wrapped lines: a line that does not start a bullet continues the previous one.
    merged: list[str] = []
    for ln in lines:
        if merged and not ln.startswith("•"):
            merged[-1] += " " + ln
        else:
            merged.append(ln)
    out: list[str] = []
    for m in merged:
        m = re.sub(r"\s{2,}", " ", m).strip()
        if m and m not in out:  # chunk overlap repeats bullets
            out.append(m)
    return "\n".join(out)


def _looks_like_summary(block: str) -> bool:
    sentences = len(re.findall(r"[a-z][.)]\s", block + " "))
    return sentences >= 2 and len(block) >= 120


def summary_box(text: str, *, max_chars: int = 1400) -> str:
    """The book's own end-of-chapter summary, verbatim (cleaned), or ''."""
    for m in _SUMMARY_HEAD_RE.finditer(text):
        after = text[m.end(): m.end() + 3000]
        end = _BOX_END_RE.search(after, 40)
        forward = after[: end.start()] if end else after[:1600]
        before = text[max(0, m.start() - 2600): m.start()]
        # Backwards: from the last bullet run before the heading.
        starts = [b.start() for b in _BULLET_RE.finditer(before)]
        backward = ""
        if len(starts) >= 2:
            first = starts[0]
            for a, b in zip(starts, starts[1:]):
                if b - a > 700:  # a long gap = the bullets above are not one box
                    first = b
            backward = before[first:]
        for cand in (forward, backward):
            cand = _clean_lines(cand)
            if _looks_like_summary(cand):
                return cand[:max_chars].rsplit("\n", 1)[0] if len(cand) > max_chars else cand
    return ""


def definitions(text: str, *, limit: int = 8) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for m in _DEF_RE.finditer(text):
        s = _JUNK_LEAD_RE.sub("", re.sub(r"\s+", " ", m.group(0))).strip(" -")
        key = re.sub(r"[^a-z]", "", s.lower())[:50]
        if re.search(r"\s[yz]\s+[A-Z]", s):  # two bullets glued together by the PDF
            continue
        if s[:15] and s.count(s[:15]) > 1 or re.search(r"(\b\w+ \w+ \w+\b).{0,40}\1", s):  # PDF repeated a line
            continue
        if len(s) < 25 or key in seen or "?" in s or "__" in s or re.match(r"(?i)(fill in|choose|state whether)", s):
            continue
        seen.add(key)
        out.append(s)
        if len(out) >= limit:
            break
    return out


def formulas(text: str, *, limit: int = 8) -> list[str]:
    out: list[str] = []
    for m in _FORMULA_RE.finditer(text):
        f = re.sub(r"\s+", " ", m.group(1)).strip()
        # Word formulas only ("Area = length × breadth"), not worked arithmetic ("3 + 6 = 9").
        if sum(c.isalpha() for c in f.split("=", 1)[1]) < 3 or f in out:
            continue
        out.append(f)
        if len(out) >= limit:
            break
    return out


def keywords(text: str, *, limit: int = 20) -> list[str]:
    m = _KEYWORDS_HEAD_RE.search(text)
    if not m:
        return []
    words: list[str] = []
    for ln in text[m.end(): m.end() + 1500].splitlines():
        ln = ln.strip()
        if not ln:
            continue
        if len(ln) > 32 or ln.endswith((".", "?")) or re.match(r"\d", ln) or ".indd" in ln:
            break
        words.append(ln)
        if len(words) >= limit:
            break
    return words if len(words) >= 4 else []


def section_titles(ordered_chunks: list[Any], *, limit: int = 12) -> list[str]:
    out: list[str] = []
    for d in ordered_chunks:
        meta = getattr(d, "metadata", None) or {}
        hint = re.sub(r"\s+", " ", str(meta.get("section_hint") or "").replace("#", " ")).strip()
        # "2.3 We call 1 a lower bound…" is body text, not a heading.
        if not hint or len(hint) > 60 or hint.endswith((".", "?", ",", "!")) or _SUMMARY_HEAD_RE.match(hint):
            continue
        words = hint.split()
        half = len(words) // 2
        if half and words[:half] == words[half:2 * half]:  # "The Ahoms The Ahoms"
            words = words[:half]
        if len(words) > 1 and words[0] == words[1]:  # "4.1 4.1 Does…"
            words = words[1:]
        label = " ".join(words)
        if re.match(r"(?i)(figure it out|try this|activity|repeat activity|safety first|sa\b|why\?)",
                    re.sub(r"^[\d.]+\s*", "", label)):
            continue
        if label not in out:
            out.append(label)
        if len(out) >= limit:
            break
    return out


def build_brief(ordered_chunks: list[Any], *, max_chars: int = 2000) -> str:
    text = chapter_text(ordered_chunks)
    if len(text) < 400:
        return ""
    parts: list[str] = []
    summ = summary_box(text, max_chars=int(max_chars * 0.6))
    if summ:
        parts.append("Book's summary:\n" + summ)
    defs = [d for d in definitions(text) if d.lower()[:40] not in summ.lower()]
    if defs:
        parts.append("Definitions:\n" + "\n".join(f"• {d}" for d in defs))
    forms = formulas(text)
    if forms:
        parts.append("Formulas:\n" + "\n".join(f"• {f}" for f in forms))
    keys = keywords(text)
    if keys:
        parts.append("Keywords: " + ", ".join(keys))
    secs = section_titles(ordered_chunks)
    if len(secs) >= 2:
        parts.append("Sections: " + " | ".join(secs))
    out = ""
    for p in parts:
        if len(out) + len(p) + 2 > max_chars:
            room = max_chars - len(out) - 2
            if room > 200:
                out += ("\n\n" if out else "") + p[:room].rsplit("\n", 1)[0]
            break
        out += ("\n\n" if out else "") + p
    kept: list[str] = []
    for ln in out.splitlines():
        ln = ln.rstrip()
        body = ln.lstrip("\u2022 ")
        # Drop a cut-off repeat of an earlier line ("• The symbol … For exa").
        if ln and len(body) > 10 and any(k.lstrip("\u2022 ").startswith(body) for k in kept):
            continue
        if ln or (kept and kept[-1]):
            kept.append(ln)
    return "\n".join(kept).strip()


def _fingerprint(chunks: list[Any]) -> str:
    meta0 = getattr(chunks[0], "metadata", None) or {}
    chars = sum(len(_text(d)) for d in chunks)
    return f"{meta0.get('textbook_upload_id') or meta0.get('source')}:{len(chunks)}:{chars}"


def chapter_brief(chapter_chunks: list[Any], *, max_chars: int | None = None) -> str:
    """Cached brief for one chapter's chunks ('' when the chapter has too little text)."""
    if not chapter_chunks or os.environ.get("CHAPTER_BRIEF", "1").strip().lower() in ("0", "false", "no", "off"):
        return ""
    limit = max_chars or int(os.environ.get("CHAPTER_BRIEF_CHARS", "2000"))
    key = f"{_fingerprint(chapter_chunks)}:{limit}"
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    try:
        from app.services.context_builder import order_chunks

        brief = build_brief(order_chunks(chapter_chunks), max_chars=limit)
    except Exception as exc:  # fail open: no brief
        logger.warning("[BRIEF] build failed: %s", exc)
        brief = ""
    with _lock:
        _cache[key] = brief
        while len(_cache) > _MAX_CACHED:
            _cache.popitem(last=False)
    if brief:
        logger.info("[BRIEF] %s: %d chars", key.split(":")[0], len(brief))
    return brief


def brief_chars_for(context_budget: int) -> int:
    """Brief size for a context budget: chat (14k chars) → 2,000; voice (6k) → 1,000."""
    cap = int(os.environ.get("CHAPTER_BRIEF_CHARS", "2000"))
    return max(0, min(cap, context_budget // 6))


def with_brief(context: str, brief: str) -> str:
    """Context text with the chapter brief on top."""
    if not brief:
        return context
    return (
        "CHAPTER BRIEF (key facts of the whole chapter, from the book):\n"
        f"{brief}\n\nTEXTBOOK PASSAGES FOR THIS QUESTION:\n{context}"
    )
