"""What textbook text the model sees for one question.

The search used to hand the model ~5 separate 512-token pieces. A definition cut in two, a
worked example missing its last line, or a maths problem matched to a page that merely shared
its numbers were common causes of wrong answers. This module turns the ranked hits into
readable textbook text, within the same character budget (free-tier token limits):

1. Concept search — a maths / numerical problem is searched by its concept words, not by its
   numbers ("60 km/h for 3.5 hours" → "speed distance time average speed").
2. Whole section — when the best hits sit in one textbook section that fits the budget, the
   whole section goes in, in reading order.
3. Neighbours — otherwise each top hit brings the passage just before and after it.

Every step fails open: on any problem the ranked hits are returned unchanged.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)


def _on(name: str, default: str) -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _meta(d: Any) -> dict:
    return getattr(d, "metadata", None) or {}


def _text(d: Any) -> str:
    return getattr(d, "page_content", "") or ""


def _page(d: Any) -> int:
    try:
        return int(_meta(d).get("page", 0) or 0)
    except (TypeError, ValueError):
        return 0


def _key(d: Any) -> tuple:
    """Identity of a chunk across copies (the chunk cache hands out copies)."""
    m = _meta(d)
    return (str(m.get("textbook_upload_id") or m.get("source") or ""), _page(d), _text(d)[:120])


# --- 1. Concept search -------------------------------------------------------------------

# Numbers that name something in the book stay: "Example 5", "Exercise 2.3", "Fig. 9.3", "Q4".
_REF_NUM_RE = re.compile(
    r"\b(?:example|exercise|ex|fig(?:ure)?|table|question|q|section|chapter|ch|activity|page|"
    r"class|step|no)\.?\s*#?\s*\d+(?:\.\d+)*(?:\s*\([a-z]{1,4}\))?",
    re.I,
)
_BARE_NUM_RE = re.compile(r"(?<![\w.])[-+]?\d+(?:[.,]\d+)*(?:\s*/\s*\d+)?(?![\w])")
_SPACES_RE = re.compile(r"\s{2,}")

# Problem words → the concept words a textbook section uses for them.
_CONCEPTS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(p, re.I), words)
    for p, words in (
        (r"km\s*/\s*h|m\s*/\s*s|\bspeed|\btravels?|\bjourney|\bkm\b", "speed distance time"),
        (r"average", "average mean"),
        (r"%|percent", "percentage"),
        (r"\binterest|\bprincipal|\bper annum|\bp\.?a\.?\b", "interest principal rate time"),
        (r"\bprofit|\bloss|\bcost price|\bselling price|\bc\.?p\.?\b|\bs\.?p\.?\b", "profit loss cost price selling price"),
        (r"\bdiscount|\bmarked price", "discount marked price"),
        (r"\bratio|\bproportion", "ratio proportion"),
        (r"\barea\b|\bperimeter", "area perimeter"),
        (r"\bvolume|\bcapacity|\blitres?\b", "volume capacity"),
        (r"\bangle|°|\bdegrees?\b", "angles"),
        (r"\btriangle", "triangle"),
        (r"\bcircle|\bradius|\bdiameter|\bcircumference", "circle radius circumference"),
        (r"\bfraction|\d\s*/\s*\d", "fractions"),
        (r"\bdecimal", "decimals"),
        (r"\bequation|\bsolve for|(?:\b|\d)[xyz]\s*[=+\-]", "linear equation variable"),
        (r"\bsquare root|√", "square root"),
        (r"\bcube root|∛", "cube root"),
        (r"\^|\bpower\b|\bexponent|\bsquared?\b|\bcubed?\b", "exponents powers"),
        (r"\bprobability|\bdice|\bcoin", "probability"),
        (r"\bmean\b|\bmedian\b|\bmode\b|\bdata\b", "data handling mean median mode"),
        (r"\bhcf\b|\blcm\b|\bfactors?\b|\bmultiples?\b", "factors multiples hcf lcm"),
        (r"\bforce\b|\bnewton", "force"),
        (r"\bpressure", "pressure force area"),
        (r"\bdensity|\bmass\b", "mass density volume"),
        (r"\bcurrent\b|\bresistance|\bvoltage|\bohm", "electric current resistance potential difference"),
        (r"\bwork done|\benergy\b|\bpower\b|\bjoule|\bwatt", "work energy power"),
        (r"\bacceleration|\bvelocity", "velocity acceleration motion"),
        (r"\bmoles?\b|\bmolar", "mole concept molar mass"),
        (r"\bfocal length|\blens|\bmirror|\bmagnification", "lens mirror focal length"),
    )
)


def concept_search_query(query: str) -> str:
    """Search text for a numerical problem: its numbers removed, its concept words added.

    Questions with fewer than two bare numbers are returned unchanged — "what is a prime
    number", "Example 5", "Fig. 9.3" are searched as typed.
    """
    q = (query or "").strip()
    if not q or not _on("CONCEPT_SEARCH", "1"):
        return q
    refs = _REF_NUM_RE.findall(q)
    without_refs = _REF_NUM_RE.sub(" ", q)
    if len(_BARE_NUM_RE.findall(without_refs)) < 2:
        return q
    words = _SPACES_RE.sub(" ", _BARE_NUM_RE.sub(" ", without_refs)).strip(" ,.;:")
    concepts: list[str] = []
    for pat, add in _CONCEPTS:
        if pat.search(q):
            concepts.extend(w for w in add.split() if w not in concepts)
    out = " ".join(p for p in (" ".join(refs), words, " ".join(concepts)) if p).strip()
    return out or q


# --- reading order -----------------------------------------------------------------------


def _overlap_next(a: str, b: str) -> bool:
    """True when chunk b continues chunk a (the splitter repeats ~50 tokens across the cut)."""
    head = b.strip()[:60]
    return len(head) >= 25 and head in a[-900:]


def order_chunks(chunks: list[Any]) -> list[Any]:
    """Chapter chunks in reading order.

    New uploads carry ``chunk_seq``. Older ones are ordered by page, then chained inside a
    page by the overlap the splitter leaves between consecutive chunks.
    """
    if not chunks:
        return []
    if all(_meta(d).get("chunk_seq") is not None for d in chunks):
        return sorted(chunks, key=lambda d: (str(_meta(d).get("textbook_upload_id") or ""), int(_meta(d)["chunk_seq"])))
    by_page: dict[tuple, list[Any]] = {}
    for d in chunks:
        by_page.setdefault((str(_meta(d).get("textbook_upload_id") or ""), _page(d)), []).append(d)
    out: list[Any] = []
    for key in sorted(by_page):
        group = by_page[key]
        if len(group) == 1:
            out.extend(group)
            continue
        # A chunk nobody continues into is the page's first; follow the chain from it.
        has_prev = {i for i, b in enumerate(group) for j, a in enumerate(group) if i != j and _overlap_next(_text(a), _text(b))}
        starts = [i for i in range(len(group)) if i not in has_prev] or [0]
        used: set[int] = set()
        for s in starts:
            cur = s
            while cur is not None and cur not in used:
                used.add(cur)
                out.append(group[cur])
                cur = next(
                    (j for j, b in enumerate(group) if j not in used and _overlap_next(_text(group[cur]), _text(b))),
                    None,
                )
        out.extend(group[i] for i in range(len(group)) if i not in used)
    return out


def _chars(docs: list[Any]) -> int:
    # _format_chunk_for_context adds a short "[page N] [source] [section]" tag per chunk.
    return sum(len(_text(d)) + 90 for d in docs)


def _in_reading_order(selected: list[Any], ordered: list[Any]) -> list[Any]:
    pos = {_key(d): i for i, d in enumerate(ordered)}
    return sorted(selected, key=lambda d: pos.get(_key(d), 10**9))


# --- 2. Whole section ---------------------------------------------------------------------


def _section_of(d: Any) -> str:
    m = _meta(d)
    return str(m.get("section_number") or m.get("section_hint") or "").strip()


def whole_section(hits: list[Any], ordered: list[Any], char_budget: int) -> list[Any] | None:
    """All chunks of the top hits' section (top hit first, then the next distinct one), if they fit."""
    if not hits or not ordered:
        return None
    sections: list[str] = []
    for d in hits[:3]:
        s = _section_of(d)
        if s and s not in sections:
            sections.append(s)
    if not sections:
        return None
    picked: list[Any] = []
    for s in sections[:2]:
        part = [d for d in ordered if _section_of(d) == s]
        if not part or len(part) > 40:
            continue
        if _chars(picked + part) > char_budget:
            if picked:
                break
            return None  # the top section alone is bigger than the budget → neighbours instead
        picked.extend(part)
    if not picked:
        return None
    # Hits from other sections (e.g. the worked example) keep their place if they still fit.
    have = {_key(d) for d in picked}
    for d in hits:
        if _key(d) not in have and _chars(picked + [d]) <= char_budget:
            picked.append(d)
            have.add(_key(d))
    return _in_reading_order(picked, ordered)


# --- 3. Neighbours ------------------------------------------------------------------------


def with_neighbours(hits: list[Any], ordered: list[Any], char_budget: int, *, top: int = 4) -> list[Any]:
    """Ranked hits, each followed by the passage before and after it, within the budget."""
    if not hits or not ordered:
        return hits
    pos = {_key(d): i for i, d in enumerate(ordered)}
    picked: list[Any] = []
    have: set[tuple] = set()

    def add(d: Any) -> bool:
        k = _key(d)
        if k in have:
            return True
        if picked and _chars(picked + [d]) > char_budget:
            return False
        picked.append(d)
        have.add(k)
        return True

    for rank, d in enumerate(hits):
        if not add(d):
            break
        i = pos.get(_key(d))
        if rank >= top or i is None:
            continue
        for j in (i - 1, i + 1):
            if 0 <= j < len(ordered):
                n = ordered[j]
                # Never pull text across a chapter/upload boundary.
                if str(_meta(n).get("textbook_upload_id") or "") == str(_meta(d).get("textbook_upload_id") or ""):
                    add(n)
    return _in_reading_order(picked, ordered)


def build_context_docs(
    hits: list[Any],
    chapter_chunks: list[Any],
    *,
    char_budget: int,
    scope_kind: str = "general",
) -> list[Any]:
    """Final, readable list of textbook chunks for the prompt (see module doc)."""
    if not hits or not chapter_chunks:
        return hits
    try:
        ordered = order_chunks(chapter_chunks)
        if not _on("SECTION_CONTEXT", "1"):
            return hits
        # A main-section / subsection question already gets its whole heading scope.
        if scope_kind == "general":
            section = whole_section(hits, ordered, char_budget)
            if section:
                logger.info("[RAG] whole section %r: %d chunks", _section_of(section[0]), len(section))
                return section
            return with_neighbours(hits, ordered, char_budget)
        return _in_reading_order(hits, ordered)
    except Exception as exc:  # fail open
        logger.warning("[RAG] context builder failed: %s", exc)
        return hits
