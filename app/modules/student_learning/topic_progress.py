"""Chapter topic list + coverage progress (no agent — heading match + storage)."""

from __future__ import annotations

import logging
import re
from typing import Any

from sqlalchemy.orm import Session

from app.modules.catalog.models import TextbookUpload
from app.modules.student_learning.models import StudentChapterProgress
from app.services.section_heading import (
    extract_headings_from_chunks,
    is_pedagogy_box_text,
    normalize_title,
    resolve_heading_scope,
    title_match_score,
)
from app.services.vector_service import fetch_chapter_chunks

logger = logging.getLogger(__name__)

_TOPICS_LEFT_RE = re.compile(
    r"(?:"
    r"topics?\s+(?:are\s+)?(?:left|remaining)|"
    r"remaining\s+topics?|"
    r"how\s+many\s+topics?|"
    r"what\s+topics?\s+(?:do\s+i\s+have\s+)?(?:left|remaining)|"
    r"topics?\s+i\s+(?:haven'?t|have\s+not)\s+(?:done|covered|studied)|"
    r"what(?:'?s|\s+is)\s+left\s+(?:in\s+(?:this\s+)?chapter)?|"
    r"how\s+much\s+(?:of\s+(?:this|the)\s+chapter\s+)?(?:is\s+)?(?:left|remaining)|"
    r"what(?:'?s|\s+is)\s+remaining|"
    r"how\s+much\s+(?:have\s+i|did\s+i)\s+(?:completed?|covered?|finished|done)|"
    r"(?:my|chapter)\s+progress\b|"
    r"how\s+(?:far|close)\s+am\s+i\b|"
    r"what\s+should\s+i\s+(?:study|learn|do)\s+next"
    r")",
    re.I,
)

# Full inventory (not "what's left"): "what topics are present in this chapter?"
_TOPICS_LIST_RE = re.compile(
    r"(?:"
    r"what\s+topics?\s+(?:are\s+)?(?:present|covered|there|included|in)\b|"
    r"topics?\s+(?:are\s+)?(?:present|covered|included|there)\s+in\b|"
    r"topics?\s+(?:in|of|from|covered\s+in)\s+(?:(?:this|the|current)\s+)?chapter\b|"
    r"(?:list|name|give|show|tell|display|mention|enumerate|write)\s+(?:out\s+|down\s+)?(?:me\s+)?"
    r"(?:out\s+)?(?:all\s+)?(?:of\s+)?(?:the\s+|this\s+chapter'?s?\s+|chapter\s+)?"
    r"(?:main\s+|important\s+|key\s+)?(?:topics?|sub-?\s?topics?)\b|"
    r"(?:topics?|sub-?topics?)\s+list\b|list\s+of\s+(?:all\s+)?(?:the\s+)?(?:topics?|sub-?topics?)\b|"
    r"^\s*(?:all\s+)?(?:the\s+)?(?:topics?|sub-?topics?)\s*\??\s*$|"
    r"which\s+topics?\s+(?:are\s+)?(?:there|in|covered)\b|"
    r"table\s+of\s+contents|chapter\s+contents?\b|"
    r"what\s+(?:is|are)\s+(?:the\s+)?(?:main\s+)?topics?\b(?!\s+of\s+(?:the|this)\s+(?!chapter))|"
    r"what\s+all\s+(?:the\s+)?topics?\b|what\s+topics?\s+(?:do|does|will|can)\b|"
    r"(?:say|read)\s+(?:out\s+)?(?:me\s+)?(?:all\s+)?(?:the\s+)?topics?\b|^\s*(?:all\s+)?(?:the\s+)?topics?\s+please\b"
    r")",
    re.I,
)

_MIN_MATCH_SCORE = 50.0  # section_heading returns 52 for single-token ⊂ multi-token title

_NOISE_TOPIC_RE = re.compile(
    r"^(?:chapter|unit|let'?s\s+(?:remember|explore)|don'?t\s+miss(?:\s+out)?|"
    r"think about|in a nutshell|alert|check your learning|give it a thought|"
    r"no warning|warning\b|watch\b|"
    r"including\b|such as\b|"
    # End-matter / non-teaching headings that must never appear in a student TOC
    r"exercises?|questions?|activities\b|activity\s*[\d.\-]*\s*$|projects?|summary|keypoints?|"
    # Bare figure / table labels and the State Board page header are not topics.
    r"(?:figure|fig\.?|table)\s*[\d.]*\s*$|government'?s\s+gift|scert\b|"
    r"what\s+you\s+have\s+learnt|extend|group\s+discussion|index|contents?|"
    r"multiple\s+choice|fill\s+in|match\s+the|true\s+or\s+false|"
    r"a\s+note\s+on|legend)\b",
    re.I,
)


def is_topics_left_query(query: str) -> bool:
    return bool(_TOPICS_LEFT_RE.search((query or "").strip()))


def is_chapter_topics_list_query(query: str) -> bool:
    """True when the student wants the full chapter topic inventory (not remaining-only)."""
    q = (query or "").strip()
    if not q or is_topics_left_query(q):
        return False
    from app.services.voice_chapter_vocab import is_chapter_summary_request

    if is_chapter_summary_request(q):  # "summary of the topics in this chapter" wants more than names
        return False
    return bool(_TOPICS_LIST_RE.search(q))


def topic_key(title: str) -> str:
    return normalize_title(title)[:120]


def _section_sort_key(number: str, title: str) -> tuple:
    parts: list[int] = []
    for p in (number or "").split("."):
        try:
            parts.append(int(p))
        except ValueError:
            parts.append(0)
    return (tuple(parts) if parts else (10**9,), (title or "").lower())


def collection_name_for(board: str, class_level: str, subject_name: str) -> str:
    return f"{board}_{class_level}_{subject_name}".replace(" ", "_")


def _load_chapter_chunks(
    *,
    chapter_id: int,
    board: str = "",
    class_level: str = "",
    subject_name: str = "",
    chapter_name: str = "",
) -> list[Any]:
    if not subject_name and not chapter_id:
        return []
    # The chapter id names the upload exactly; the client's subject text may differ
    # from the uploaded one ("English - Poorvi" vs "English -  Poorvi") and then
    # this read an empty collection.
    try:
        from app.services.chapter_collection import resolve_chat_collection

        collection = resolve_chat_collection(board, class_level, subject_name, [str(chapter_id)])
    except Exception:
        collection = collection_name_for(board, class_level, subject_name)
    chunks = fetch_chapter_chunks(
        collection,
        [str(chapter_id)],
        chapter_names=[chapter_name] if chapter_name else None,
    )
    if chunks:
        return chunks
    try:
        from app.services.pdf_text_layer import load_pdf_text_chunks_for_uploads

        return load_pdf_text_chunks_for_uploads([str(chapter_id)])
    except Exception:
        return []


_SENTENCE_FRAGMENT_TOPIC_RE = re.compile(
    r"^(?:(?:if|when|now|as|for|with|from|after|before|by)\b|m\.|cm\b|mm\b)|"
    r"\b(?:now you|familiar with|is placed|is located|in size|"
    r"the position,\s*size|table\b)\b",
    re.I,
)

# Formula / sign-convention dumps overwhelm a first topic list for weak learners.
_HEAVY_SUBTOPIC_RE = re.compile(
    r"\b(formula|magnification|sign\s+convention|power\s+of\s+a\s+lens|"
    r"ray\s+diagrams?)\b",
    re.I,
)


def _is_usable_section_number(num: str) -> bool:
    """Reject measurement / figure-caption numbers (3.00, 4.0) mistaken as sections."""
    n = (num or "").strip()
    if not n or "." not in n:
        return False
    parts = n.split(".")
    if not all(p.isdigit() for p in parts):
        return False
    # "3.00" / "4.0" look like measurements, not NCERT section ids.
    if any(len(p) >= 2 and p != str(int(p)) for p in parts[1:]):
        return False
    if len(parts) == 2 and parts[1] == "0":
        return False
    return True


def _is_usable_topic_title(title: str, *, chapter_name: str = "", numbered: bool = False) -> bool:
    """numbered: the title came with a section number (6.1 Pressure) — a real heading, so
    one-word titles and comma lists ("Storms, Thunderstorms, and Lightning") are fine."""
    from app.services.section_heading import normalize_heading_line

    t = normalize_heading_line(title or "")
    t = t.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    # Titles may still carry a leading section number from bad metadata.
    t = re.sub(r"^\d+(?:\.\d+)+\s+", "", t).strip()
    if len(t) < 4 or len(t) > 80:
        return False
    if t.count(",") >= 2 and not (numbered and t.count(",") <= 3 and len(t) <= 60):
        return False  # place/name dumps
    if _NOISE_TOPIC_RE.match(t) or is_pedagogy_box_text(t):
        return False
    if _SENTENCE_FRAGMENT_TOPIC_RE.search(t):
        return False
    if chapter_name and normalize_title(chapter_name) == topic_key(t):
        return False
    # Require at least one letter
    if not re.search(r"[A-Za-z]", t):
        return False
    # Drop truncated / too-thin titles ("The Big", "A Note")
    words = [w for w in re.findall(r"[A-Za-z0-9']+", t) if w.lower() not in {"a", "an", "the", "of", "and", "in", "to"}]
    if numbered:
        return len(words) >= 2 or (len(words) == 1 and len(words[0]) >= 4)
    if len(words) < 2 and len(t) < 12:
        return False
    if len(words) == 1 and len(words[0]) < 5:
        return False
    return True


_HEADING_FUNCTION_WORDS = frozenset({
    "of", "and", "the", "their", "its", "a", "an", "on", "in", "for", "to", "with", "from",
})
_HEADING_CONCEPT_WORDS = frozenset({
    "resource", "resources", "distribution", "categories", "category", "stewardship",
    "responsible", "wise", "restoration", "regeneration", "renewable", "natural",
    "use", "uses",
})
_CITATION_HEADING_RE = re.compile(r"\bin\s+['\u2018\"]", re.I)


def _chapter_title_body(chapter_name: str) -> str:
    body = normalize_title(chapter_name or "")
    body = re.sub(r"^chapter\s+\d+\s*", "", body).strip(" -")
    return body


def _is_chapter_title_fragment(title: str, chapter_name: str) -> bool:
    """'and Their Use' / 'Natural Resources' sliced out of the chapter title."""
    chapter = _chapter_title_body(chapter_name)
    topic = normalize_title(title)
    if not topic or not chapter or topic == chapter:
        return False
    return topic in chapter


def _is_proper_name_label(title: str) -> bool:
    """Map keys and place names: 'Mumbai High', 'Iron Ore', 'Fatehgarh Sahib'."""
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", title or "")
    if not words or len(words) > 4:
        return False
    if any(w.lower() in _HEADING_FUNCTION_WORDS or w.lower() in _HEADING_CONCEPT_WORDS for w in words):
        return False
    return all(w[0].isupper() for w in words)


def is_unnumbered_teaching_heading(title: str, *, chapter_name: str = "") -> bool:
    """A real idea heading in a chapter that has no 1.1 / 1.2 section numbers."""
    if not _is_usable_topic_title(title, chapter_name=chapter_name):
        return False
    if _is_chapter_title_fragment(title, chapter_name):
        return False
    if _CITATION_HEADING_RE.search(title or ""):
        return False
    if _is_proper_name_label(title):
        return False
    words = [w.lower() for w in re.findall(r"[A-Za-z']+", title or "")]
    return any(w in _HEADING_CONCEPT_WORDS or w in {"of", "and", "their"} for w in words)


_MENTION_STOP = frozenset(
    "the a an of and or to in on for with from by at as is are was were be "
    "this that these those it its into about your you we our their does have".split()
)


def topic_mentioned_in_text(title: str, text: str) -> bool:
    """True when an explanation already names this chapter topic."""
    title_l = (title or "").lower().strip()
    text_l = (text or "").lower()
    if not title_l:
        return False
    if len(title_l) >= 6 and title_l in text_l:
        return True
    tokens = [
        w for w in re.findall(r"[a-z0-9]+", title_l)
        if len(w) >= 4 and w not in _MENTION_STOP
    ]
    if not tokens:
        return title_l in text_l
    hits = sum(1 for w in tokens if w in text_l)
    need = 1 if len(tokens) == 1 else max(2, int(round(len(tokens) * 0.6)))
    return hits >= need


def topics_missing_from_text(topics: list[dict[str, str]], text: str) -> list[dict[str, str]]:
    missing: list[dict[str, str]] = []
    for topic in topics or []:
        title = (topic.get("title") or "").strip()
        if title and not topic_mentioned_in_text(title, text):
            missing.append(topic)
    return missing


def _title_display(title: str) -> str:
    from app.services.section_heading import normalize_heading_line

    t = normalize_heading_line(title or "")
    t = re.sub(r"[\x00-\x1f\x7f]", "", t)
    t = re.sub(r"^\d+(?:\.\d+)+\s+", "", t).strip()
    # NCERT often prints section titles in ALL CAPS — soften for students.
    if t.isupper() and len(t) > 4:
        t = t.title()
    return t


_MINOR_WORDS = frozenset("a an the to of in on at by for and or with from is it its as be".split())


def _looks_like_heading(title: str) -> bool:
    """Long real headings ("What Can a Force Do to the Objects on Which It Is Applied?") are
    questions or Title Case; long figure captions are sentence case."""
    t = (title or "").strip()
    if t.endswith("?"):
        return True
    words = [w for w in re.findall(r"[A-Za-z][\w'-]*", t) if w.lower() not in _MINOR_WORDS]
    if len(words) < 3:
        return False
    return sum(1 for w in words if w[0].isupper()) / len(words) >= 0.7


_TOPICS_CACHE: dict[tuple, tuple[float, list[dict[str, Any]]]] = {}
_TOPICS_CACHE_TTL_SEC = 600.0


def list_chapter_topics(
    *,
    chapter_id: int,
    board: str = "",
    class_level: str = "",
    subject_name: str = "",
    chapter_name: str = "",
) -> list[dict[str, Any]]:
    """Chapter topics in book order: ``{key, title, section_number?, subtopics?: [{key, title}]}``.

    Cached for a few minutes: every chat turn and the learning overview ask for it, and
    building it reads every chunk of the chapter.
    """
    import copy
    import time

    ck = (int(chapter_id or 0), board, class_level, subject_name, chapter_name)
    hit = _TOPICS_CACHE.get(ck)
    now = time.monotonic()
    if hit is not None and now - hit[0] < _TOPICS_CACHE_TTL_SEC:
        return copy.deepcopy(hit[1])
    topics = _build_chapter_topics(
        chapter_id=chapter_id,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
        chapter_name=chapter_name,
    )
    if topics:
        if len(_TOPICS_CACHE) > 512:
            _TOPICS_CACHE.clear()
        _TOPICS_CACHE[ck] = (now, copy.deepcopy(topics))
    return topics


def clear_topics_cache() -> None:
    _TOPICS_CACHE.clear()


def _contiguous_sections(rows: list[dict[str, Any]], bridge: set[int] | None = None) -> list[dict[str, Any]]:
    """Keep the run of main sections 1.1, 1.2, 1.3 …; drop stray far numbers.

    Figure captions (9.7, 9.16) parse like sections. A real section follows the previous one
    (gap of at most 2); a caption number jumps ahead. Real sections 1.7, 1.8 … are kept.
    """
    def minor(r: dict[str, Any]) -> int:
        try:
            return int(str(r.get("section_number") or "").split(".")[1])
        except (ValueError, IndexError):
            return 10**6

    ordered = sorted(rows, key=minor)
    kept: list[dict[str, Any]] = []
    last = 0
    seen = set(bridge or ())
    for r in ordered:
        m = minor(r)
        # Numbers printed between (as a subsection or a filtered heading) close the gap.
        while last + 1 in seen and last + 1 < m:
            last += 1
        if m - last <= 2:
            kept.append(r)
            last = m
    return kept if len(kept) >= 2 else rows


def _build_chapter_topics(
    *,
    chapter_id: int,
    board: str = "",
    class_level: str = "",
    subject_name: str = "",
    chapter_name: str = "",
) -> list[dict[str, Any]]:
    rows = _build_chapter_topics_raw(
        chapter_id=chapter_id, board=board, class_level=class_level,
        subject_name=subject_name, chapter_name=chapter_name,
    )
    chapter = dict(
        chapter_id=chapter_id, board=board, class_level=class_level,
        subject_name=subject_name, chapter_name=chapter_name,
    )
    return _repair_topic_titles(_drop_caption_topics(rows, **chapter), **chapter)


_CAPTION_TITLE_RE = re.compile(
    r"(?:fig(?:ure)?\.?|table)\s*\d+(?:\.\d+)*\s+(?:(?:fig(?:ure)?\.?|table)\s*\d+(?:\.\d+)*\s+)*"
    r"([A-Z][^\n.]{2,70})",
    re.I,
)


def _drop_caption_topics(rows: list[dict[str, Any]], **chapter: Any) -> list[dict[str, Any]]:
    """'Structure of ethene' printed as 'Figure 4.7 Structure of ethene' is a caption, not a topic.

    A title counts as a caption only when it never appears in the text except after Figure/Table N.
    """
    try:
        text = "\n".join(getattr(d, "page_content", "") or "" for d in _load_chapter_chunks(**chapter))
    except Exception:
        return rows
    if not text:
        return rows
    caption_text = " ".join(m.group(1) for m in _CAPTION_TITLE_RE.finditer(text))
    if not caption_text:
        return rows
    squash = lambda x: re.sub(r"[^a-z0-9]", "", (x or "").lower())  # noqa: E731
    flat, cap = squash(text), squash(caption_text)

    def is_caption(title: str) -> bool:
        k = squash(re.sub(r"^\d+(?:\.\d+)+\s+", "", title or ""))
        return len(k) >= 6 and k in cap and flat.count(k) <= cap.count(k)

    out = []
    for r in rows:
        if is_caption(r.get("title") or ""):
            continue
        if r.get("subtopics"):
            r = {**r, "subtopics": [x for x in r["subtopics"] if not is_caption(x.get("title") or "")]}
        out.append(r)
    return out if out else rows


def _repair_topic_titles(rows: list[dict[str, Any]], **chapter: Any) -> list[dict[str, Any]]:
    """Heading lines wrapped in the PDF reach the list cut off ("How did the headmen of").

    Only the shown title is completed: the key stays, so saved progress still matches.
    """
    from app.services.chapter_outline import _DANGLING_END_RE, repair_outline_titles

    titles = [r.get("title") or "" for r in rows]
    titles += [x.get("title") or "" for r in rows for x in r.get("subtopics") or []]
    if not any(_DANGLING_END_RE.search(t.strip()) for t in titles):
        return rows
    try:
        chunks = _load_chapter_chunks(**chapter)
        fixed = (repair_outline_titles({"topics": rows}, chunks) or {}).get("topics") or rows
    except Exception:
        logger.debug("topic title repair failed", exc_info=True)
        return rows
    out = []
    for old, new in zip(rows, fixed):
        row = dict(old)
        row["title"] = new.get("title") or old.get("title")
        if old.get("subtopics"):
            row["subtopics"] = [
                {**so, "title": sn.get("title") or so.get("title")}
                for so, sn in zip(old["subtopics"], new.get("subtopics") or old["subtopics"])
            ]
        out.append(row)
    return out


_CAPTION_LINE_RE = re.compile(r"^\s*(?:#+\s*)?(?:fig(?:ure)?\.?|table|activity|act\.)\s*\d", re.I)
_SECTION_END_HEADING_RE = re.compile(
    r"^(?:project\s+work|projects?|exercises?|summary|key\s*words|keypoints?|what\s+you\s+have\s+learnt)\b", re.I
)
_BARE_SECTION_NO_RE = re.compile(r"^\s*(\d+(?:\.\d+)+)\.?\s*$")
_SECTION_NO_DOT_RE = re.compile(r"^(\s*\d+(?:\.\d+)+)\.\s+(?=[A-Za-z])")


def _joined_number_lines(text: str) -> list[str]:
    """State Board PDFs print '11.2' on one line and 'Expenditures by the Government' on the
    next, or '11.3.1. Direct Taxes' with a dot: give the heading parser '11.2 Expenditures…'."""
    lines = [x for x in text.splitlines() if x.strip()]
    out: list[str] = []
    i = 0
    while i < len(lines):
        m = _BARE_SECTION_NO_RE.match(lines[i])
        if m and i + 1 < len(lines) and lines[i + 1].strip()[:1].isupper():
            out.append(f"{m.group(1)} {lines[i + 1].strip()}")
            i += 2
            continue
        out.append(_SECTION_NO_DOT_RE.sub(r"\1 ", lines[i]))
        i += 1
    return out


def _build_chapter_topics_raw(
    *,
    chapter_id: int,
    board: str = "",
    class_level: str = "",
    subject_name: str = "",
    chapter_name: str = "",
) -> list[dict[str, Any]]:
    from app.services.section_heading import normalize_heading_line, parse_heading_line

    chunks = _load_chapter_chunks(
        chapter_id=chapter_id,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
        chapter_name=chapter_name,
    )
    if not chunks:
        return []

    headings = list(extract_headings_from_chunks(chunks))
    # Full-text scan: metadata alone often only has exercises / deep subsections.
    for doc in chunks:
        for raw in _joined_number_lines(getattr(doc, "page_content", "") or ""):
            line = normalize_heading_line(raw)
            if not line or len(line) > 160:
                continue
            # "Figure 4.7 … Structure of ethene" is a caption, not section 4.7.
            if _CAPTION_LINE_RE.match(raw):
                continue
            parsed = parse_heading_line(line)
            if not parsed:
                continue
            number, title, level = parsed
            if not number or "." not in number:
                continue
            headings.append(
                type("H", (), {
                    "section_number": number,
                    "title": title,
                    "level": level,
                    "raw_hint": line,
                    "page": 0,
                })()
            )

    # Prefer real main sections (9.1, 9.2). Figure captions (9.7, 9.16) often look
    # numbered — keep only one-dot ids that parse as short section titles, then
    # fill thin TOCs with true subsections (9.2.1), never figure numbers.
    def _num(h: Any) -> str:
        return (getattr(h, "section_number", None) or "").strip()

    numbered = [h for h in headings if _is_usable_section_number(_num(h))]
    main = [h for h in numbered if _num(h).count(".") == 1]
    sub = [h for h in numbered if _num(h).count(".") == 2]

    def _collect(pool: list[Any], *, limit: int) -> list[dict[str, str]]:
        rows: list[dict[str, str]] = []
        seen_local: set[str] = set()
        for h in pool:
            num = _num(h)
            title = _title_display(getattr(h, "title", "") or "")
            # Trim trailing prose glued onto headings by OCR.
            title = re.split(r"\bNow you\b|\bTable\b", title, maxsplit=1)[0].strip(" -:,")
            if not _is_usable_topic_title(title, chapter_name=chapter_name, numbered=bool(num)):
                continue
            # One-dot figure captions tend to be long sentence-like titles.
            if num.count(".") == 1 and (
                (len(title) > 48 and not _looks_like_heading(title))
                or title.lower().startswith("ray diagrams")
            ):
                continue
            key = topic_key(title)
            if not key or key in seen_local:
                continue
            seen_local.add(key)
            row = {"key": key, "title": title}
            if num:
                row["section_number"] = num
            rows.append(row)
            if len(rows) >= limit:
                break
        return rows

    out = _collect(main, limit=40)
    if len(out) >= 2:
        # 11.4 printed only as 11.4.1, 11.5 "Project work" filtered: those numbers still exist,
        # so 11.6 after 11.3 is a real section, not a figure number (State Board Budget chapter).
        bridge: set[int] = set()
        for h in numbered:
            parts = _num(h).split(".")
            if len(parts) < 2 or not parts[1].isdigit() or len(parts[1]) > 2:
                continue
            # Not plain "9.7 …" lines: figure captions look the same and must stay filtered.
            title = re.sub(r"^\d+(?:\.\d+)+\s+", "", normalize_heading_line(getattr(h, "title", "") or ""))
            # Activities and figures share these numbers, so only real sections bridge.
            if len(parts) >= 3 or _SECTION_END_HEADING_RE.match(title):
                bridge.add(int(parts[1]))
        out = _contiguous_sections(out, bridge=bridge)

    # Subsections (9.2.1) belong under their section as subtopics.
    parent_nums = {r["section_number"] for r in out if r.get("section_number")}
    have = {r["key"] for r in out}
    child_rows = [
        r for r in _collect(
            [h for h in sub if any(_num(h).startswith(p + ".") for p in parent_nums)], limit=60
        )
        if r["key"] not in have
    ]
    by_num = {r["section_number"]: r for r in out if r.get("section_number")}
    for c in sorted(child_rows, key=lambda t: _section_sort_key(t.get("section_number") or "", t.get("title") or "")):
        parent = by_num.get(".".join(str(c.get("section_number") or "").split(".")[:2]))
        if parent is None:
            continue
        subs = parent.setdefault("subtopics", [])
        if len(subs) < 8:
            subs.append({"key": c["key"], "title": c["title"], "section_number": c["section_number"]})
    # A thin list of sections with no subsections at all: promote light subsections as topics.
    if len(out) < 3 and not any(r.get("subtopics") for r in out):
        light = [r for r in child_rows if not _HEAVY_SUBTOPIC_RE.search(r.get("title") or "")]
        for row in light[: 9 - len(out)]:
            out.append(row)
    out.sort(key=lambda t: _section_sort_key(t.get("section_number") or "", t.get("title") or ""))
    # Numbered books (1.1, 1.2 …) keep their section list unchanged.
    if sum(1 for r in out if r.get("section_number")) >= 2:
        return out
    # Unnumbered books (readers, EVS, most State Board): the chapter's lesson outline.
    outline_rows = _outline_topic_rows(
        chapter_id,
        chunks,
        chapter_name=chapter_name,
        subject_name=subject_name,
        class_level=class_level,
    )
    if outline_rows:
        return outline_rows
    if out:
        return out
    return _unnumbered_concept_topics(chunks, chapter_name=chapter_name)


def _outline_topic_rows(
    chapter_id: int,
    chunks: list[Any],
    *,
    chapter_name: str,
    subject_name: str,
    class_level: str,
) -> list[dict[str, str]]:
    try:
        from app.services.chapter_outline import get_chapter_outline, outline_topic_rows

        outline = get_chapter_outline(
            chapter_id,
            chunks,
            chapter_name=chapter_name,
            subject_name=subject_name,
            class_level=class_level,
        )
    except Exception:
        logger.exception("chapter outline failed for %s", chapter_id)
        return []
    rows: list[dict[str, Any]] = []
    for r in outline_topic_rows(outline):
        row: dict[str, Any] = {"key": r["key"], "title": r["title"]}
        if str(r.get("page") or "").isdigit():
            row["page"] = int(r["page"])
        if r.get("subtopics"):
            row["subtopics"] = [
                {"key": x["key"], "title": x["title"], **({"page": x["page"]} if x.get("page") else {})}
                for x in r["subtopics"]
            ]
        rows.append(row)
    return rows


def chapter_outline_and_chunks(
    *,
    chapter_id: int,
    board: str = "",
    class_level: str = "",
    subject_name: str = "",
    chapter_name: str = "",
) -> tuple[dict | None, list[Any]]:
    """Cached lesson outline plus the chapter's chunks (for whole-chapter overviews)."""
    chunks = _load_chapter_chunks(
        chapter_id=chapter_id,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
        chapter_name=chapter_name,
    )
    if not chunks:
        return None, []
    try:
        from app.services.chapter_outline import get_chapter_outline

        return (
            get_chapter_outline(
                chapter_id,
                chunks,
                chapter_name=chapter_name,
                subject_name=subject_name,
                class_level=class_level,
            ),
            chunks,
        )
    except Exception:
        logger.exception("chapter outline failed for %s", chapter_id)
        return None, chunks


def _unnumbered_concept_topics(chunks: list[Any], *, chapter_name: str) -> list[dict[str, str]]:
    """Chapters without 9.1-style numbers still have idea headings in the prose.

    Map labels and title fragments parse as headings too. Keep only the idea lines.
    A heading wrapped onto the next line ("... of Natural" / "Resources: Stewardship")
    is one topic.
    """
    from app.services.section_heading import normalize_heading_line, parse_heading_line

    lines: list[str] = []
    for doc in chunks:
        for raw in (getattr(doc, "page_content", "") or "").splitlines():
            line = normalize_heading_line(raw)
            if line and len(line) <= 160:
                lines.append(line)

    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    skip: set[int] = set()
    for i, line in enumerate(lines):
        if i in skip:
            continue
        parsed = parse_heading_line(line)
        if not parsed:
            continue
        number, title, _level = parsed
        if number:
            continue
        title = _title_display(title)
        words = title.split()
        if words and words[-1].lower() in {"natural", "of", "and", "the", "their"}:
            for j in range(i + 1, min(i + 4, len(lines))):
                nxt = lines[j].strip()
                if not nxt:
                    continue
                if nxt[0].isupper() and len(nxt.split()) <= 6:
                    title = f"{title} {nxt}".strip()
                    skip.add(j)
                break
        if not is_unnumbered_teaching_heading(title, chapter_name=chapter_name):
            continue
        key = topic_key(title)
        if not key or key in seen:
            continue
        seen.add(key)
        rows.append({"key": key, "title": title})
        if len(rows) >= 12:
            return rows
    return rows


def iter_topic_units(topics: list[dict[str, Any]]):
    """(topic, unit) pairs: each subtopic of a topic, or the topic itself when it has none."""
    for t in topics or []:
        subs = [s for s in (t.get("subtopics") or []) if s.get("key")]
        if subs:
            for s in subs:
                yield t, s
        else:
            yield t, t


def all_topic_keys(topics: list[dict[str, Any]]) -> set[str]:
    keys: set[str] = set()
    for t in topics or []:
        if t.get("key"):
            keys.add(t["key"])
        for s in t.get("subtopics") or []:
            if s.get("key"):
                keys.add(s["key"])
    return keys


def topic_fraction(topic: dict[str, Any], covered: set[str]) -> float:
    """1.0 when the topic is done: matched itself, or every one of its subtopics touched."""
    if topic.get("key") in covered:
        return 1.0
    subs = [s for s in (topic.get("subtopics") or []) if s.get("key")]
    if not subs:
        return 0.0
    return sum(1 for s in subs if s["key"] in covered) / len(subs)


def coverage_pct(topics: list[dict[str, Any]], covered: list[str] | set[str], *, completed: bool) -> int:
    """Chapter % = average topic completion (subtopics give partial credit). 100 only when done."""
    if completed:
        return 100
    if not topics:
        return 0
    cov = set(covered or [])
    fracs = [topic_fraction(t, cov) for t in topics]
    if all(f >= 1.0 for f in fracs):
        return 100
    return min(99, int(round(100 * sum(fracs) / len(topics))))


def match_topic_keys_for_query(
    query: str,
    topics: list[dict[str, Any]],
    *,
    scope_title: str | None = None,
) -> list[str]:
    """Topic / subtopic keys this question is about.

    Matches subtopics too ("explain renewable resources" → *Renewable resources*). When the
    question fits several topics equally ("what is natural resources" vs three titles that
    all say "natural resources") nothing is credited from the wording: the retrieved section
    (``scope_title``) decides instead of the first title in the list.
    """
    candidates: list[dict[str, Any]] = []
    for t in topics or []:
        candidates.append(t)
        candidates.extend(s for s in (t.get("subtopics") or []) if s.get("key"))

    def _best(text: str) -> tuple[list[str], float]:
        best = 0.0
        keys: list[str] = []
        for c in candidates:
            score = title_match_score(text, c.get("title") or "")
            if score > best + 1e-9:
                best, keys = score, [c["key"]]
            elif best > 0 and abs(score - best) <= 1e-9 and c["key"] not in keys:
                keys.append(c["key"])
        return keys, best

    matched: list[str] = []
    if scope_title:
        sk = topic_key(scope_title)
        if any(c["key"] == sk for c in candidates):
            matched.append(sk)
        else:
            keys, best = _best(scope_title)
            if best >= _MIN_MATCH_SCORE and len(keys) == 1:
                matched.append(keys[0])

    keys, best = _best(query)
    if best >= _MIN_MATCH_SCORE and len(keys) == 1 and keys[0] not in matched:
        matched.append(keys[0])
    return matched


def topic_keys_for_pages(topics: list[dict[str, Any]], pages: list[int]) -> list[str]:
    """The topic (or subtopic) whose textbook pages hold the passage the answer came from.

    Used when the question's wording fits no single title ("what is natural resources").
    Only outline-based topics carry pages; numbered sections return [].
    """
    paged = [t for t in topics or [] if isinstance(t.get("page"), int)]
    if not paged or not pages:
        return []
    from collections import Counter

    votes: Counter[str] = Counter()
    first_page = min(t["page"] for t in paged)
    for p in pages:
        topic = None
        for t in paged:
            if t["page"] <= p:
                topic = t
        if topic is None and p < first_page:
            topic = min(paged, key=lambda t: t["page"])  # chapter opening → first topic
        if topic is None:
            continue
        subs = [s for s in (topic.get("subtopics") or []) if isinstance(s.get("page"), int)]
        if topic.get("subtopics"):
            sub = None
            for s in subs:
                if s["page"] <= p:
                    sub = s
            # Text before the first subtopic belongs to the topic's intro, not a part.
            if sub is not None:
                votes[sub["key"]] += 1
        else:
            votes[topic["key"]] += 1
    if not votes:
        return []
    key, n = votes.most_common(1)[0]
    return [key] if n * 2 > len(pages) else []


def turn_topic_keys(
    query: str,
    topics: list[dict[str, Any]],
    *,
    scope_title: str | None = None,
    doc_pages: list[int] | None = None,
    extra_keys: list[str] | None = None,
) -> list[str]:
    """Topic / subtopic keys this turn taught (wording first, then where the answer came from)."""
    keys = match_topic_keys_for_query(query, topics, scope_title=scope_title) if query else []
    if not keys and doc_pages:
        keys = topic_keys_for_pages(topics, doc_pages)
    for k in extra_keys or []:
        if k not in keys:
            keys.append(k)
    return keys


def topic_pointer(topics: list[dict[str, Any]], key: str | None) -> dict[str, Any] | None:
    """{"topic_key", "topic", "subtopic_key", "subtopic"} for a topic or subtopic key."""
    if not key:
        return None
    for t in topics or []:
        if t.get("key") == key:
            return {"topic_key": t["key"], "topic": t.get("title"), "subtopic_key": None, "subtopic": None}
        for sub in t.get("subtopics") or []:
            if sub.get("key") == key:
                return {
                    "topic_key": t.get("key"),
                    "topic": t.get("title"),
                    "subtopic_key": sub["key"],
                    "subtopic": sub.get("title"),
                }
    return None


def current_topic_key(topics: list[dict[str, Any]], covered: list[str]) -> str | None:
    """The topic or part studied most recently (covered keys are kept in study order)."""
    valid = all_topic_keys(topics)
    for k in reversed(list(covered or [])):
        if k in valid:
            return k
    return None


def next_topic_pointer(
    topics: list[dict[str, Any]], covered: list[str] | set[str], current_key: str | None, *, completed: bool = False
) -> dict[str, Any] | None:
    """First unfinished topic / part after the current one, in book order (wraps to the start)."""
    if completed:
        return None
    cov = set(covered or [])
    units = list(iter_topic_units(topics))
    if not units:
        return None

    def _done(t: dict[str, Any], u: dict[str, Any]) -> bool:
        return u.get("key") in cov or t.get("key") in cov

    pos = -1
    if current_key:
        for i, (t, u) in enumerate(units):
            if u.get("key") == current_key or t.get("key") == current_key:
                pos = i  # last unit of a topic studied as a whole
    order = list(range(pos + 1, len(units))) + list(range(0, pos + 1))
    for i in order:
        t, u = units[i]
        if not _done(t, u):
            return topic_pointer(topics, u.get("key"))
    return None


def turn_topic_tag(
    *,
    query: str,
    chapter_ids: list[str] | None,
    subject_name: str = "",
    chapter: str = "",
    board: str = "",
    class_level: str = "",
    scope_title: str | None = None,
    doc_pages: list[int] | None = None,
    extra_keys: list[str] | None = None,
) -> dict[str, Any] | None:
    """Which topic / part a reply belongs to, for the chip on the answer. Fail-open."""
    if not chapter_ids:
        return None
    try:
        chapter_id = int(str(chapter_ids[0]).strip())
    except (TypeError, ValueError):
        return None
    try:
        if not (board and class_level and subject_name and chapter):
            from app.core.database import SessionLocal

            with SessionLocal() as db:
                meta = resolve_chapter_meta_from_upload(db, chapter_id)
            board = board or meta.get("board") or ""
            class_level = class_level or meta.get("class_level") or ""
            subject_name = subject_name or meta.get("subject_name") or ""
            chapter = chapter or meta.get("chapter_name") or ""
        topics = list_chapter_topics(
            chapter_id=chapter_id,
            board=board,
            class_level=class_level,
            subject_name=subject_name,
            chapter_name=chapter,
        )
        keys = turn_topic_keys(
            query, topics, scope_title=scope_title, doc_pages=doc_pages, extra_keys=extra_keys
        )
        if not keys:
            return None
        tag = topic_pointer(topics, keys[0])
        if tag and len(keys) > 1:
            last = topic_pointer(topics, keys[-1])
            if last and last.get("topic_key") != tag.get("topic_key"):
                tag["through_topic"] = last.get("topic")
        return tag
    except Exception:
        logger.debug("turn_topic_tag failed", exc_info=True)
        return None


def _recompute_pct(topics_total: int, covered: list[str], *, completed: bool) -> int:
    """Flat % for callers without the topic list (one unit per topic)."""
    if completed:
        return 100
    if topics_total <= 0:
        return 0
    return min(99, int(round(100 * len(set(covered)) / topics_total)))


def ensure_progress_row(
    db: Session,
    *,
    user_id: int,
    chapter_id: int,
    subject_name: str,
    chapter_name: str | None,
    scope_key: str,
    board: str = "",
    class_level: str = "",
    topics: list[dict[str, Any]] | None = None,
) -> StudentChapterProgress:
    from datetime import UTC, datetime

    from sqlalchemy import select

    row = db.scalar(
        select(StudentChapterProgress).where(
            StudentChapterProgress.user_id == user_id,
            StudentChapterProgress.chapter_id == chapter_id,
        )
    )
    if topics is None:
        topics = list_chapter_topics(
            chapter_id=chapter_id,
            board=board,
            class_level=class_level,
            subject_name=subject_name,
            chapter_name=chapter_name or "",
        )
    now = datetime.now(UTC)
    if row is None:
        row = StudentChapterProgress(
            user_id=user_id,
            chapter_id=chapter_id,
            subject_name=subject_name,
            chapter_name=chapter_name,
            status="in_progress",
            first_accessed_at=now,
            last_accessed_at=now,
            scope_key=scope_key,
            progress_pct=0,
            topics_total=len(topics),
            covered_topics=[],
        )
        db.add(row)
    else:
        row.last_accessed_at = now
        row.subject_name = subject_name
        if chapter_name:
            row.chapter_name = chapter_name
        row.scope_key = scope_key
        if topics and (not row.topics_total or row.topics_total != len(topics)):
            row.topics_total = len(topics)
        if row.status != "completed":
            row.status = "in_progress"
        if topics:
            row.progress_pct = coverage_pct(
                topics, list(row.covered_topics or []), completed=row.status == "completed"
            )
        else:
            row.progress_pct = _recompute_pct(
                row.topics_total or 0,
                list(row.covered_topics or []),
                completed=row.status == "completed",
            )
    db.flush()
    return row


def mark_topic_keys_covered(
    db: Session,
    *,
    user_id: int,
    chapter_id: int,
    keys: list[str],
    topics: list[dict[str, Any]],
    subject_name: str,
    chapter_name: str | None,
    scope_key: str,
    board: str = "",
    class_level: str = "",
    weak: dict[str, bool] | None = None,
) -> StudentChapterProgress:
    """Add keys to the row, drop keys no longer in the chapter's topic list, recompute %.

    Lesson parts the textbook does not list ("topic::part") and "weak:<key>" (needs practice) are kept
    beside the topic keys. They never count towards the percentage."""
    from datetime import UTC, datetime

    row = ensure_progress_row(
        db,
        user_id=user_id,
        chapter_id=chapter_id,
        subject_name=subject_name,
        chapter_name=chapter_name,
        scope_key=scope_key,
        board=board,
        class_level=class_level,
        topics=topics,
    )
    valid = all_topic_keys(topics)
    old = list(row.covered_topics or [])
    extra = lambda k: "::" in k or k.startswith("weak:")  # noqa: E731
    covered = [k for k in old if k in valid or extra(k)] if valid else old
    for k, is_weak in (weak or {}).items():
        if (mark := f"weak:{k}") in covered:
            covered.remove(mark)
        if is_weak:
            covered.append(mark)
    # The last key is where the student is now: a topic studied again moves to the end.
    for k in keys:
        if k in valid or "::" in k:
            if k in covered:
                covered.remove(k)
            covered.append(k)
    if covered != old or row.topics_total != len(topics):
        row.covered_topics = covered
        row.topics_total = len(topics)
        if row.status == "completed":
            row.progress_pct = 100
        else:
            row.progress_pct = coverage_pct(topics, covered, completed=False)
            if topics and row.progress_pct >= 100:
                row.status = "completed"
                row.completed_at = datetime.now(UTC)
        db.flush()
    return row


def mark_query_topics_covered(
    db: Session,
    *,
    user_id: int,
    chapter_id: int,
    query: str,
    subject_name: str,
    chapter_name: str | None,
    scope_key: str,
    board: str = "",
    class_level: str = "",
    scope_title: str | None = None,
    extra_keys: list[str] | None = None,
    doc_pages: list[int] | None = None,
) -> StudentChapterProgress | None:
    """Record topics touched by this question; update progress_pct."""
    try:
        topics = list_chapter_topics(
            chapter_id=chapter_id,
            board=board,
            class_level=class_level,
            subject_name=subject_name,
            chapter_name=chapter_name or "",
        )
        if not topics:
            return ensure_progress_row(
                db,
                user_id=user_id,
                chapter_id=chapter_id,
                subject_name=subject_name,
                chapter_name=chapter_name,
                scope_key=scope_key,
                board=board,
                class_level=class_level,
                topics=topics,
            )
        keys = turn_topic_keys(
            query, topics, scope_title=scope_title, doc_pages=doc_pages, extra_keys=extra_keys
        )
        return mark_topic_keys_covered(
            db,
            user_id=user_id,
            chapter_id=chapter_id,
            keys=keys,
            topics=topics,
            subject_name=subject_name,
            chapter_name=chapter_name,
            scope_key=scope_key,
            board=board,
            class_level=class_level,
        )
    except Exception:
        logger.exception("mark_query_topics_covered failed chapter_id=%s", chapter_id)
        return None


def _topic_view(topic: dict[str, Any], covered: set[str], *, completed: bool) -> dict[str, Any]:
    frac = 1.0 if completed else topic_fraction(topic, covered)
    view: dict[str, Any] = {
        "key": topic.get("key"),
        "title": topic.get("title"),
        "done": frac >= 1.0,
        "progress_pct": int(round(100 * frac)),
    }
    if topic.get("section_number"):
        view["section_number"] = topic["section_number"]
    subs = topic.get("subtopics") or []
    if subs:
        view["subtopics"] = [
            {
                "key": s.get("key"),
                "title": s.get("title"),
                "done": completed or s.get("key") in covered or topic.get("key") in covered,
            }
            for s in subs
        ]
    return view


def chapter_topic_snapshot(
    db: Session,
    *,
    user_id: int,
    chapter_id: int,
    subject_name: str,
    chapter_name: str | None,
    board: str = "",
    class_level: str = "",
) -> dict[str, Any]:
    """Topics total/covered/remaining + progress for API or tutor answers.

    ``covered`` / ``remaining`` hold whole topics; ``topics`` holds every topic with its
    subtopics and done flags (for the checklist).
    """
    from sqlalchemy import select

    topics = list_chapter_topics(
        chapter_id=chapter_id,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
        chapter_name=chapter_name or "",
    )
    row = db.scalar(
        select(StudentChapterProgress).where(
            StudentChapterProgress.user_id == user_id,
            StudentChapterProgress.chapter_id == chapter_id,
        )
    )
    covered_list = list(row.covered_topics or []) if row else []
    covered_keys = set(covered_list)
    completed = bool(row and row.status == "completed")
    views = [_topic_view(t, covered_keys, completed=completed) for t in topics]
    cur_key = current_topic_key(topics, covered_list)
    current = topic_pointer(topics, cur_key)
    nxt = next_topic_pointer(topics, covered_keys, cur_key, completed=completed)
    for v in views:
        v["current"] = bool(current and v.get("key") == current["topic_key"])
        for sv in v.get("subtopics") or []:
            sv["current"] = bool(current and current.get("subtopic_key") and sv.get("key") == current["subtopic_key"])
    covered = [t for t, v in zip(topics, views) if v["done"]]
    remaining = [t for t, v in zip(topics, views) if not v["done"]]
    pct = coverage_pct(topics, covered_keys, completed=completed) if topics else (100 if completed else 0)
    return {
        "topics_total": len(topics),
        "topics_covered": len(covered),
        "progress_pct": pct,
        "covered": covered,
        "remaining": remaining,
        "all_topics": topics,
        "topics": views,
        "covered_keys": covered_list,
        "status": (row.status if row else "not_started"),
        "current": current,
        "next": nxt,
        "last_studied_at": (row.last_accessed_at.isoformat() if row and row.last_accessed_at else None),
        # "Mark complete" pressed before the topics were actually covered.
        "self_marked": bool(
            completed and topics and coverage_pct(topics, covered_keys, completed=False) < 100
        ),
    }


def format_chapter_topics_list_answer(
    topics: list[dict[str, str]],
    *,
    chapter_label: str = "this chapter",
    spoken: bool = False,
    summaries: dict[int, str] | None = None,
) -> str:
    """Full topic inventory for text chat (bullets) or voice (spoken numbering).

    ``summaries`` (topic index -> sentence) turns it into a summary of every topic.
    """
    summaries = summaries or {}
    clean = [t for t in (topics or []) if (t.get("title") or "").strip()]
    n = len(clean)
    if n == 0:
        if spoken:
            return (
                f"I could not find the topic list for {chapter_label} yet. "
                "Ask about one idea from the chapter, or open the chapter again after it finishes indexing."
            )
        return (
            f"I could not find a topic list for {chapter_label} yet. "
            "Try asking about a specific idea from the chapter, or open the chapter again after it finishes indexing."
        )

    def _label(t: dict[str, Any]) -> str:
        title = (t.get("title") or "").strip()
        num = (t.get("section_number") or "").strip()
        return f"{num} {title}".strip() if num and not spoken else title  # "Topic 1: one point one" confuses the ear

    def _sub_titles(t: dict[str, Any]) -> list[str]:
        return [(s.get("title") or "").strip() for s in (t.get("subtopics") or []) if (s.get("title") or "").strip()]

    if spoken:
        parts = [f"This chapter has {n} main topic{'s' if n > 1 else ''}."]
        for i, t in enumerate(clean[:25], start=1):
            subs = _sub_titles(t)
            line = f"Topic {i}: {_label(t)}"
            line += "" if line[-1] in ".?!" else "."
            if summaries.get(i - 1):
                line += f" {summaries[i - 1]}"
            elif subs:
                line += " It covers " + ", ".join(subs[:-1]) + (" and " if len(subs) > 1 else "") + subs[-1] + "."
            parts.append(line)
        if n > 25:
            parts.append(f"And {n - 25} more after that.")
        parts.append("Which topic should we start with?")
        return " ".join(parts)

    lines = [f"**Topics in {chapter_label}** ({n}):", ""]
    for i, t in enumerate(clean[:40], start=1):
        if summaries.get(i - 1):
            lines.append(f"{i}. **{_label(t)}**: {summaries[i - 1]}")
            continue
        lines.append(f"{i}. **{_label(t)}**" if summaries else f"{i}. {_label(t)}")
        for sub in _sub_titles(t):
            lines.append(f"   - {sub}")
    if n > 40:
        lines.append(f"…and {n - 40} more.")
    lines.append("")
    lines.append("Which topic would you like to learn first?")
    lines.append(
        "Reply with its number or name. In **Learning** mode I'll teach it step by step; "
        "in **Revision** mode I'll answer your questions about it."
    )
    return "\n".join(lines)


def topics_from_retrieved_docs(
    docs: list[Any] | None,
    *,
    chapter_name: str = "",
) -> list[dict[str, str]]:
    """Build a topic list from retrieved textbook chunks when DB heading fetch is empty."""
    if not docs:
        return []
    from app.services.section_heading import parse_heading_line

    out: list[dict[str, str]] = []
    seen: set[str] = set()

    def _add(title: str, number: str = "") -> bool:
        title = (title or "").strip()
        if not _is_usable_topic_title(title, chapter_name=chapter_name):
            return len(out) >= 40
        key = topic_key(title)
        if not key or key in seen:
            return len(out) >= 40
        seen.add(key)
        row = {"key": key, "title": title}
        if number:
            row["section_number"] = number
        out.append(row)
        return len(out) >= 40

    # Metadata / early-line headings from the shared extractor.
    for h in extract_headings_from_chunks(docs):
        if h.level < 1 and not (h.section_number and "." in (h.section_number or "")):
            continue
        if _add(h.title or "", (h.section_number or "").strip()):
            return out

    # Full-text scan so later section headings are not dropped by the extractor's line peek.
    for doc in docs:
        for raw in (getattr(doc, "page_content", "") or "").splitlines():
            line = raw.strip()
            if not line or len(line) > 160:
                continue
            parsed = parse_heading_line(line)
            if not parsed:
                continue
            number, title, level = parsed
            if level < 1 and not (number and "." in number):
                continue
            if _add(title or line, (number or "").strip()):
                break
    out.sort(key=lambda t: _section_sort_key(t.get("section_number") or "", t.get("title") or ""))
    return out[:40]


def try_chapter_topics_list_reply(
    db: Session | None,
    *,
    query: str,
    chapter_ids: list[str] | None,
    subject_name: str = "",
    chapter: str = "",
    board: str = "",
    class_level: str = "",
    docs: list[Any] | None = None,
    spoken: bool = False,
) -> str | None:
    """If the student asks for the chapter topic list, return a ready inventory answer."""
    from app.services.voice_chapter_vocab import is_chapter_summary_request

    # "in detail" is the walkthrough, which teaches a few topics at a time.
    summary = is_chapter_summary_request(query) and not re.search(r"\bdetail", query, re.I)
    if not summary and not is_chapter_topics_list_query(query):
        return None
    summaries: dict[int, str] = {}
    topics: list[dict[str, str]] = []
    label = chapter or "this chapter"
    if chapter_ids:
        try:
            chapter_id = int(str(chapter_ids[0]).strip())
        except (TypeError, ValueError):
            chapter_id = 0
        if chapter_id and db is not None:
            meta = resolve_chapter_meta_from_upload(db, chapter_id)
            label = chapter or meta.get("chapter_name") or label
            topics = list_chapter_topics(
                chapter_id=chapter_id,
                board=board or meta.get("board") or "",
                class_level=class_level or meta.get("class_level") or "",
                subject_name=subject_name or meta.get("subject_name") or "",
                chapter_name=label,
            )
            if summary and len(topics) > 1:
                from app.services.chapter_topic_summary import topic_summaries

                level = class_level or meta.get("class_level") or ""
                subject = subject_name or meta.get("subject_name") or ""
                chunks = _load_chapter_chunks(
                    chapter_id=chapter_id,
                    board=board or meta.get("board") or "",
                    class_level=level,
                    subject_name=subject,
                    chapter_name=label,
                )
                summaries = topic_summaries(
                    topics, chunks, chapter_id=chapter_id, class_level=level, subject_name=subject
                )
    if summary and len(topics) < 2:
        return None  # one story or lesson: the walkthrough sums it up better than a list of one
    if not topics:
        topics = topics_from_retrieved_docs(docs, chapter_name=label)
    if not topics:
        return None
    return format_chapter_topics_list_answer(topics, chapter_label=label, spoken=spoken, summaries=summaries)


def chapter_toc_context_block(
    topics: list[dict[str, str]],
    *,
    max_n: int = 40,
    start: int = 1,
) -> str:
    """Inject ordered topic titles into LLM context for whole-chapter walkthroughs.

    ``start`` is the first topic's number (a later part of a chapter taught in parts).
    """
    clean = [t for t in (topics or []) if (t.get("title") or "").strip()]
    if not clean:
        return ""
    lines = ["CHAPTER TOPICS IN ORDER (cover each one; do not skip):"]
    for i, t in enumerate(clean[:max_n], start=start):
        title = (t.get("title") or "").strip()
        num = (t.get("section_number") or "").strip()
        label = f"{num} {title}".strip() if num else title
        lines.append(f"{i}. {label}")
    return "\n".join(lines)


def format_topics_left_answer(snapshot: dict[str, Any], *, chapter_label: str = "this chapter") -> str:
    total = int(snapshot.get("topics_total") or 0)
    remaining = snapshot.get("remaining") or []
    covered = snapshot.get("covered") or []
    pct = int(snapshot.get("progress_pct") or 0)
    views = {v.get("key"): v for v in (snapshot.get("topics") or [])}

    if total == 0:
        return (
            f"I could not find a topic list for {chapter_label} yet. "
            "Try asking about a specific idea from the chapter, or open the chapter again after it finishes indexing."
        )

    left = len(remaining)
    lines = [
        f"In {chapter_label} there are {total} topics. You have finished {len(covered)} — "
        f"the chapter is {pct}% done.",
    ]
    if left == 0:
        lines.append("You have covered all topics in this chapter. Great work!")
        return "\n".join(lines)

    lines.append(f"Topics left ({left}):")
    for i, t in enumerate(remaining[:20], start=1):
        v = views.get(t.get("key")) or {}
        subs_left = [s["title"] for s in (v.get("subtopics") or []) if not s.get("done")]
        subs_all = v.get("subtopics") or []
        if subs_all and len(subs_left) < len(subs_all):
            lines.append(f"{i}. {t['title']} (part done — still: {', '.join(subs_left)})")
        else:
            lines.append(f"{i}. {t['title']}")
    if left > 20:
        lines.append(f"…and {left - 20} more.")
    if covered:
        lines.append("Already covered:")
        for i, t in enumerate(covered[:8], start=1):
            lines.append(f"{i}. {t['title']}")
    cur = snapshot.get("current") or None
    nxt = snapshot.get("next") or None
    lines.append("")
    if cur:
        lines.append(f"Last time you studied: {pointer_label(cur)}.")
    if nxt:
        lines.append(f"Want to continue with “{pointer_label(nxt)}”?")
    else:
        lines.append(f"Want to start with “{remaining[0]['title']}”?")
    return "\n".join(lines)


def pointer_label(p: dict[str, Any] | None) -> str:
    """'Categories of Natural Resources › Renewable resources' (or just the topic)."""
    if not p:
        return ""
    if p.get("subtopic"):
        return f"{p.get('topic')} › {p['subtopic']}"
    return str(p.get("topic") or "")


def try_topics_left_reply(
    db: Session,
    *,
    user_id: int,
    query: str,
    chapter_ids: list[str] | None,
    subject_name: str = "",
    chapter: str = "",
    board: str = "",
    class_level: str = "",
) -> str | None:
    """If the student asks how many topics are left, return a ready answer."""
    if not is_topics_left_query(query) or not chapter_ids:
        return None
    try:
        chapter_id = int(str(chapter_ids[0]).strip())
    except (TypeError, ValueError):
        return None
    meta = resolve_chapter_meta_from_upload(db, chapter_id)
    snap = chapter_topic_snapshot(
        db,
        user_id=user_id,
        chapter_id=chapter_id,
        subject_name=subject_name or meta.get("subject_name") or "",
        chapter_name=chapter or meta.get("chapter_name"),
        board=board or meta.get("board") or "",
        class_level=class_level or meta.get("class_level") or "",
    )
    label = chapter or meta.get("chapter_name") or "this chapter"
    return format_topics_left_answer(snap, chapter_label=label)


def record_turn_topic_progress(
    *,
    student_user_id: int,
    query: str,
    chapter_ids: list[str] | None,
    subject_name: str = "",
    chapter: str = "",
    board: str = "",
    class_level: str = "",
    scope_title: str | None = None,
    extra_keys: list[str] | None = None,
    doc_pages: list[int] | None = None,
) -> None:
    """Fail-open: mark matched chapter topics covered for this tutoring turn.

    ``extra_keys``: topic keys taught this turn regardless of wording (a chapter walkthrough
    part credits the topics it walked through).
    """
    if not chapter_ids or not student_user_id:
        return
    try:
        chapter_id = int(str(chapter_ids[0]).strip())
    except (TypeError, ValueError):
        return
    try:
        from app.core.database import SessionLocal
        from app.modules.student_learning.service import ensure_scope_or_reset
        from app.modules.users.models import User

        db = SessionLocal()
        try:
            user = db.get(User, student_user_id)
            if user is None:
                return
            scope_key = ensure_scope_or_reset(db, user)
            meta = resolve_chapter_meta_from_upload(db, chapter_id)
            mark_query_topics_covered(
                db,
                user_id=student_user_id,
                chapter_id=chapter_id,
                query=query,
                subject_name=subject_name or meta.get("subject_name") or "",
                chapter_name=chapter or meta.get("chapter_name"),
                scope_key=scope_key,
                board=board or meta.get("board") or "",
                class_level=class_level or meta.get("class_level") or "",
                scope_title=scope_title,
                extra_keys=extra_keys,
                doc_pages=doc_pages,
            )
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
    except Exception:
        logger.exception("record_turn_topic_progress failed")


def resolve_chapter_meta_from_upload(db: Session, chapter_id: int) -> dict[str, str]:
    tb = db.get(TextbookUpload, chapter_id)
    if tb is None:
        return {}
    board = getattr(tb.board, "value", None) or str(tb.board or "")
    class_level = getattr(tb.class_level, "value", None) or str(tb.class_level or "")
    return {
        "board": board,
        "class_level": class_level,
        "subject_name": tb.subject_name or "",
        "chapter_name": tb.chapter or tb.file_name or "",
    }


if __name__ == "__main__":
    assert topic_key("  Rain Fall ") == "rain fall"
    assert is_topics_left_query("How many topics left?")
    assert is_topics_left_query("what topics are remaining in this chapter")
    assert not is_topics_left_query("what is rain")
    snap = {
        "topics_total": 3,
        "progress_pct": 33,
        "covered": [{"key": "a", "title": "Rain"}],
        "remaining": [{"key": "b", "title": "Wind"}, {"key": "c", "title": "Clouds"}],
    }
    ans = format_topics_left_answer(snap, chapter_label="Weather")
    assert "Topics left (2)" in ans and "Wind" in ans
    print("topic_progress self-check ok")


def resume_snapshot(
    *,
    student_user_id: int | str,
    chapter_ids: list[str] | None,
    subject_name: str = "",
    chapter: str = "",
    board: str = "",
    class_level: str = "",
) -> dict[str, Any] | None:
    """Progress + where the student stopped, for a welcome line. Fail-open (None)."""
    try:
        uid = int(str(student_user_id))
        chapter_id = int(str((chapter_ids or [""])[0]).strip())
    except (TypeError, ValueError):
        return None
    try:
        from app.core.database import SessionLocal

        with SessionLocal() as db:
            meta = resolve_chapter_meta_from_upload(db, chapter_id)
            return chapter_topic_snapshot(
                db,
                user_id=uid,
                chapter_id=chapter_id,
                subject_name=subject_name or meta.get("subject_name") or "",
                chapter_name=chapter or meta.get("chapter_name"),
                board=board or meta.get("board") or "",
                class_level=class_level or meta.get("class_level") or "",
            )
    except Exception:
        logger.debug("resume_snapshot failed", exc_info=True)
        return None
