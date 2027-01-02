"""Topic lesson plans: teach one textbook topic completely, one small step at a time.

A student who says "let's start topic 4" used to get one ~70-word answer built from
three retrieved passages, for a topic that runs five pages with ten figures and seven
case studies. Here the topic's own pages are found from the chapter's topic list, all
of their text and figures are gathered, and one LLM call plans the lesson:

  hook -> steps (teaching move, explain, textbook example, figure, check, simpler re-teach)
       -> checklist, hard terms, goals -> explain-back -> summary -> exam questions

The plan is checked against the textbook text (figures and key terms must occur in it;
numbers that do not are reported), cached in document storage per topic text, and
reused for every student. Voice (Nest) and text chat both teach from it.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import re
import threading
import time
from difflib import SequenceMatcher
from typing import Any

from app.services import lesson_progress
from app.services.lesson_scene import build_scene_verbose, planner_scene_guide, scene_subject
from app.services.lesson_scene import WORD_TEMPLATES
from app.services.lesson_scene_solve import auto_scene
from app.services.lesson_scene_verify import scene_problems
from app.services.lesson_scene_verify import verify_plan
from app.services.lesson_board import fit_boards, missing as boards_missing, write_boards
from app.services.lesson_worked import WORKED_PASS, add_worked, fit_worked, needs_worked
from app.services.lesson_parts import chapter_parts, divide, find_part
from app.services.lesson_clarity import CLARITY_PASS, clarify_plan, clarity_failed
from app.services.open_ask import grade_open_ask, is_open_ask
from app.services.topic_lesson_interactive import drop_unmatched_interactives

logger = logging.getLogger(__name__)

LESSON_VERSION = 6
_CACHE_PREFIX = "_topic_lessons"
_MAX_TOPIC_CHARS = 16000
# Groq on_demand caps input at 7,000 tokens per minute per key; a bigger request gets HTTP 413
# on every key. Math and science text runs ~3 characters per token, so the plan prompt
# (instructions + topic text) is kept under this estimate. Env override for paid tiers.
_PLAN_INPUT_TOKENS = int(os.environ.get("LLM_TOPIC_LESSON_INPUT_TOKENS", "6500"))
_CHARS_PER_TOKEN = 2.8
_mem: dict[str, dict] = {}
_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()

# ---------------------------------------------------------------------------
# Which topic did the student ask for?
# ---------------------------------------------------------------------------

_ORDINALS = {
    "first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6, "seventh": 7,
    "eighth": 8, "ninth": 9, "tenth": 10, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "last": -1,
}
_NUM_RE = re.compile(
    r"\b(?:topics?|lesson|section|part)\s*(?:no\.?|number)?\s*(\d{1,2}|" + "|".join(_ORDINALS) + r")\b"
    r"|\b(\d{1,2})(?:st|nd|rd|th)?\s+topic\b"
    r"|\b(" + "|".join(_ORDINALS) + r")\s+topic\b",
    re.I,
)
_NEXT_RE = re.compile(r"\b(?:next|following)\s+(?:topic|lesson|section|one)\b|\bmove\s+on\b", re.I)
_STOPWORDS = frozenset(
    "a an the of in on to and or for is are what how why do does did with by from at as about "
    "let's lets let us start begin teach me explain learn topic lesson please can you we".split()
)


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _STOPWORDS and len(w) > 2}


def resolve_topic_index(ref: str, titles: list[str], current: int | None = None) -> int | None:
    """0-based index of the topic ``ref`` names: "topic 4", "fourth topic", "next topic", or its title."""
    if not titles:
        return None
    text = (ref or "").strip()
    if not text:
        return None
    if _NEXT_RE.search(text) and current is not None:
        return current + 1 if current + 1 < len(titles) else None
    m = _NUM_RE.search(text)
    if m:
        tok = next(g for g in m.groups() if g).lower()
        n = int(tok) if tok.isdigit() else _ORDINALS[tok]
        n = len(titles) if n == -1 else n
        return n - 1 if 1 <= n <= len(titles) else None
    want = _words(text)
    if not want:
        return None
    # A topic title, not a concept inside it: "Explain What Leads to Urbanisation?" opens the
    # topic; "explain urbanisation" stays a normal question (it is answered, not taught as a lesson).
    bare = " ".join(w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOPWORDS)
    best: tuple[float, int] | None = None
    for i, title in enumerate(titles):
        have = _words(title)
        if not have:
            continue
        overlap = len(want & have) / len(have)
        extra = len(want - have)
        title_bare = " ".join(w for w in re.findall(r"[a-z0-9]+", title.lower()) if w not in _STOPWORDS)
        ratio = SequenceMatcher(None, bare, title_bare).ratio()
        score = ratio if ratio >= 0.85 else (overlap if overlap >= 0.75 and extra <= 2 else 0.0)
        if best is None or score > best[0]:
            best = (score, i)
    return best[1] if best and best[0] > 0 else None


def _stem(word: str) -> str:
    """Rough singular/plural fold, so "cities" finds "city" and "migrants" finds "migrant"."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def _fold(word: str) -> str:
    """_stem applied until stable, so a word and its plural always meet: "lens" and "lenses" both
    fold to "len" (one pass gave "len" vs "lens", and "teach me lenses" opened a mirrors topic)."""
    once = _stem(word)
    return _stem(once) if once != word else once


def _root(word: str) -> str:
    """_fold without -ed / -ing, so "how lenses form images" finds "image formed"."""
    folded = _fold(word)
    return re.sub(r"(?:ed|ing)$", "", folded) if len(folded) > 5 else folded


# Words of the request itself, found in every topic's text: "I want to give the answer for…" opened
# topic 1 because the text also had "want" and "give" (live test 2026-12-23).
_ASK_WORDS = frozenset(
    "want wants like need give gives tell say said know ans answer answers question questions show find "
    "get got try some one more about also here this that have has was were you your our can could would "
    # Everyday words: "what should I eat today?" opened "TO MY GRANDSON" (2026-12-29).
    "should will shall may might must did done doing dont didnt cant wont am im ive let lets please help "
    "today tomorrow yesterday now later time day morning evening night who whom whose when where which "
    "eat play go going come came make made mean means meaning homework study studying learn learning teach "
    "good bad nice new old much many thing things something anything people person there they them he she him her "
    "best favourite favorite really very just then than not no yes ok okay first last don won win match game work works use used colour color".split()
)
# A long topic uses most ordinary words once; one it teaches keeps coming back.
_LONG_TOPIC_WORDS = 300
_TAUGHT_COUNT = 3


def match_topic_by_content(ref: str, titles: list[str], texts: list[str]) -> int | None:
    """0-based topic whose title or text best covers a question ("what is urbanisation?").

    Lesson mode only: the student has switched to lessons, so an ordinary question opens the
    topic that teaches it. A word in the title counts more than one in the text. Nearly all of the
    question's words must be in the topic, and one must be in its title or keep coming back:
    otherwise None, and the chat answers the question ("who is the prime minister?").
    """
    want = {_root(w) for w in _words(ref) - _ASK_WORDS}
    if not want or not titles:
        return None
    need = len(want) if len(want) <= 3 else -(-len(want) * 3 // 4)
    best: tuple[float, int] | None = None
    for i, title in enumerate(titles):
        in_title = {_root(w) for w in _words(title)}
        body = [_root(w) for w in re.findall(r"[a-z0-9]+", (texts[i] if i < len(texts) else "").lower())]
        counts: dict[str, int] = {}
        for w in body:
            if w in want:
                counts[w] = counts.get(w, 0) + 1
        hit = {w for w in want if w in in_title or counts.get(w)}
        if len(hit) < need:
            continue
        taught = _TAUGHT_COUNT if len(body) > _LONG_TOPIC_WORDS else 1
        if not (want & in_title) and max(counts.values(), default=0) < taught:
            continue
        score = sum(3.0 if w in in_title else 0.0 for w in want)
        score += sum(min(c, 10) / 10 + 1 for c in counts.values())
        if best is None or score > best[0]:
            best = (score, i)
    return best[1] if best else None


# ---------------------------------------------------------------------------
# The topic's own text and figures
# ---------------------------------------------------------------------------

_END_MATTER_RE = re.compile(
    r"^\s*#*\s*(?:questions?(?:\s+and\s+activities)?|exercises?|let'?s\s+recall|"
    r"think\s+about\s+your\s+learning|end[-\s]of[-\s]chapter|keywords?|glossary|"
    r"before\s+we\s+move\s+on|the\s+big\s+questions?|what\s+we\s+have\s+learnt|improve\s+your\s+learning|"
    r"points\s+to\s+remember|summary)\b",
    re.I | re.M,
)


def _page(doc: Any) -> int:
    try:
        return int((getattr(doc, "metadata", None) or {}).get("page", 0) or 0)
    except (TypeError, ValueError):
        return 0


def topic_page_range(topics: list[dict], i: int, chunks: list[Any], end_matter_page: int | None = None) -> tuple[int, int]:
    """[start, stop) pages of topic ``i``: from its page to the next topic's page."""
    start = int(topics[i].get("page") or 0)
    if i + 1 < len(topics) and topics[i + 1].get("page") is not None:
        stop = int(topics[i + 1]["page"])
    elif end_matter_page is not None:
        stop = int(end_matter_page)
    else:
        stop = max((_page(d) for d in chunks), default=start) + 1
    return start, max(stop, start + 1)


def topic_text(chunks: list[Any], start: int, stop: int, *, last_topic: bool, cap: int = _MAX_TOPIC_CHARS) -> tuple[str, list[int]]:
    """Text of pages [start, stop) in book order; the last topic stops at the exercises."""
    parts: list[str] = []
    pages: list[int] = []
    for d in sorted(chunks, key=_page):
        p = _page(d)
        if p < start or p >= stop:
            continue
        text = (getattr(d, "page_content", "") or "").strip()
        if not text:
            continue
        if last_topic:
            m = _END_MATTER_RE.search(text)
            if m and p > start:
                text = text[: m.start()].strip()
                if text:
                    parts.append(f"[page {p}]\n{text}")
                    pages.append(p)
                break
        parts.append(f"[page {p}]\n{text}")
        pages.append(p)
    joined = "\n\n".join(parts)
    return joined[:cap], pages


def chapter_text(chunks: list[Any]) -> str:
    """Whole chapter in book order, each page marked "[page N]"."""
    parts = []
    for d in sorted(chunks, key=_page):
        text = (getattr(d, "page_content", "") or "").strip()
        if text:
            parts.append(f"[page {_page(d)}]\n{text}")
    return "\n\n".join(parts)


def _heading_re(title: str, whole_line: bool) -> re.Pattern:
    words = [re.escape(w) for w in re.findall(r"[A-Za-z0-9']+", title)]
    body = r"[\s:,\-–—]+".join(words)
    lead = r"(?m)^[ \t#*>]*(?:\d+(?:\.\d+)*\.?[ \t]*)?"
    tail = r"[ \t]*[?:.!]?[ \t*]*$" if whole_line else r"\b"
    return re.compile(lead + body + tail, re.I)


def locate_topics(titles: list[str], full: str) -> list[int | None]:
    """Offset of each topic's heading in the chapter text, searched in book order.

    A heading line ("2.3. Poles of a Bar Magnet", "# Planning Our Cities") is preferred over
    the words appearing at a line start inside a sentence. Not found -> None.
    """
    out: list[int | None] = []
    after = 0
    for title in titles:
        pos = None
        if re.search(r"[A-Za-z]{3,}", title or ""):
            for whole in (True, False):
                m = _heading_re(title, whole).search(full, after)
                if m:
                    pos = m.start()
                    break
        out.append(pos)
        if pos is not None:
            after = pos + 1
    return out


def topic_slice(full: str, spans: list[int | None], i: int, cap: int = _MAX_TOPIC_CHARS) -> tuple[str, list[int]] | None:
    """Text from topic i's heading to the next found heading (the last one stops at the exercises)."""
    start = spans[i]
    if start is None:
        return None
    if i == 0 or all(s is None for s in spans[:i]):
        start = 0  # the chapter's opening lines belong to the first topic
    nxt = next((s for s in spans[i + 1 :] if s is not None), None)
    end = nxt if nxt is not None else len(full)
    if nxt is None:
        m = _END_MATTER_RE.search(full, spans[i] + 1)
        if m:
            end = m.start()
    before = list(re.finditer(r"\[page (\d+)\]", full[:start]))
    page0 = int(before[-1].group(1)) if before else 0
    text = re.sub(r"(?:\s*\[page \d+\])+\s*$", "", full[start:end]).strip()
    pages = sorted({page0, *(int(p) for p in re.findall(r"\[page (\d+)\]", text))})
    if not text.startswith("[page"):
        text = f"[page {page0}]\n{text}"
    return text[:cap], pages


_FIG_RE = re.compile(r"\bFig(?:ure)?\.?\s*(\d+\.\d+)", re.I)


def figures_cited(text: str) -> list[str]:
    seen: list[str] = []
    for n in _FIG_RE.findall(text or ""):
        if n not in seen:
            seen.append(n)
    return seen


# A printed caption ("Fig. 1.3. Fluorescent plankton ..."), not a body reference ("see Fig. 1.3").
_CAPTION_RE = re.compile(
    r"\bFig(?:ure)?\.?\s*(\d+\.\d+)\.\s+(?=[(\[A-Z‘'\"“])[^\n]{0,300}?(?=\s{2,}|\n|$)"
)


def _fig_ref_re(num: str) -> re.Pattern:
    return re.compile(rf"\bFig(?:ure)?s?\.?\s*{re.escape(num)}(?!\d)", re.I)


def figure_owners(slices: list[str]) -> dict[str, set[int]]:
    """Figure number -> indexes of the topics that should show it.

    A topic's text runs from its heading to the next heading, but a caption is printed where
    the layout puts it: the plankton and blue-whale photos (Fig. 1.3, 1.4) sit at the top of the
    page whose heading starts "The Blue of the Blue Planet", so in reading order their captions
    land at the end of the topic before. Candidates are the topics that print the caption and
    their neighbours that share its page. A body sentence that points at the figure ("see
    Fig. 1.5") decides; else the candidates with the most caption words that the other
    candidates' own text lacks. When no candidate's text tells them apart, the figure stays
    with every topic that prints it, as before.
    """
    bodies = [_CAPTION_RE.sub(" ", s or "") for s in slices]
    words = [_content_words(b) for b in bodies]
    printed: dict[str, dict[int, str]] = {}
    for i, s in enumerate(slices):
        for m in _CAPTION_RE.finditer(s or ""):
            printed.setdefault(m.group(1), {}).setdefault(i, m.group(0))
    owners: dict[str, set[int]] = {}
    for num, where in printed.items():
        cands: set[int] = set(where)
        for i, cap in where.items():
            page = _figure_page(slices[i], cap[:40])
            for j in (i - 1, i + 1):
                if 0 <= j < len(slices) and page is not None and f"[page {page}]" in (slices[j] or ""):
                    cands.add(j)
        refs = {j for j in cands if _fig_ref_re(num).search(bodies[j])}
        if refs:
            owners[num] = refs
            continue
        cw = _content_words(next(iter(where.values()))) - _FIG_GENERIC

        def score(j: int) -> int:
            others = set().union(*(words[k] for k in cands if k != j))
            return len(cw & (words[j] - others))

        scores = {j: score(j) for j in cands}
        top = max(scores.values())
        owners[num] = {j for j, sc in scores.items() if sc == top} if top > 0 else set(where)
    return owners


def rehome_figure_captions(slices: list[str], i: int, owners: dict[str, set[int]], cap: int = _MAX_TOPIC_CHARS) -> str:
    """Topic ``i``'s text with captions of figures owned by another topic taken out and the
    captions of its own figures (printed inside another topic's text) put in, after the marker
    of the page they are printed on, so the planner and the page lookup see them."""
    text = slices[i] or ""
    text = _CAPTION_RE.sub(lambda m: " " if i not in owners.get(m.group(1), {i}) else m.group(0), text)
    have = {m.group(1) for m in _CAPTION_RE.finditer(text)}
    inserts: dict[int, list[str]] = {}  # position in text -> captions, in book order
    for j, other in enumerate(slices):
        if j == i:
            continue
        for m in _CAPTION_RE.finditer(other or ""):
            if i not in owners.get(m.group(1), set()) or m.group(1) in have:
                continue
            have.add(m.group(1))
            page = _figure_page(other, m.group(0)[:40])
            marker = f"[page {page}]\n" if page is not None else ""
            pos = text.find(marker) if marker else -1
            at = pos + len(marker) if pos >= 0 else 0
            inserts.setdefault(at, []).append(m.group(0).strip())
    for at in sorted(inserts, reverse=True):
        text = text[:at] + "".join(f"{c}  " for c in inserts[at]) + text[at:]
    return text[:cap]


def figure_page_of(slices: list[str], num: str) -> int | None:
    for s in slices:
        m = next((c for c in _CAPTION_RE.finditer(s or "") if c.group(1) == num), None)
        if m:
            return _figure_page(s, m.group(0)[:40])
    return None


def topic_figures(chapter_ids: list[str], pages: list[int]) -> dict[str, dict]:
    """Figure number -> image payload (same shape as chat related_images) for the topic's pages."""
    ids = [int(c) for c in chapter_ids if str(c).strip().isdigit()]
    if not ids or not pages:
        return {}
    try:
        from sqlalchemy import select

        from app.core.database import SessionLocal
        from app.modules.catalog.models import TextbookImage
        from app.services.image_service.junk_figure_filter import is_page_chrome_textbook_image
        from app.services.image_service.textbook_image_retrieval import _payload_row

        lo, hi = min(pages), max(pages)
        out: dict[str, dict] = {}
        with SessionLocal() as db:
            rows = db.scalars(
                select(TextbookImage)
                .where(
                    TextbookImage.textbook_upload_id.in_(ids),
                    TextbookImage.is_decorative.is_(False),
                    TextbookImage.page_index >= lo,
                    TextbookImage.page_index <= hi,
                )
                .order_by(TextbookImage.page_index, TextbookImage.sequence)
            ).all()
            for im in rows:
                if is_page_chrome_textbook_image(im):
                    continue
                num = (im.figure_number or "").strip()
                key = num or f"p{im.page_index}-{im.sequence}"
                if key in out:
                    if not num:
                        continue
                    # Another panel of the same figure ("Fig. 1.2. (2)"): keep it as "1.2(2)".
                    n = 2
                    while f"{num}({n})" in out:
                        n += 1
                    key = f"{num}({n})"
                try:
                    out[key] = _payload_row(im, 1.0)
                except Exception:
                    continue
        # Same rule as chat: a crop that is mostly printed page text is a bad extraction,
        # never a picture to put on a lesson step.
        from app.services.image_service.text_heavy import drop_text_heavy

        kept = {id(r) for r in drop_text_heavy(list(out.values()))}
        return {k: v for k, v in out.items() if id(v) in kept}
    except Exception as exc:
        logger.warning("[LESSON] figures for %s failed: %s", chapter_ids, exc)
        return {}


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

_MOVES = frozenset({
    "ask_first", "figure_read", "case_compare", "worked_example",
    "lab", "visual", "sort", "socratic", "explain",
})
_CHECK_TYPES = frozenset({"recall", "understand", "apply", "do"})
_CHECKLIST_KINDS = frozenset({
    "definition", "case", "figure", "activity", "number", "formula", "procedure",
})
_MASTERY = frozenset({"say", "use", "catch"})
_INTERACTIVE_KINDS = frozenset({"science_experiment", "math_lesson"})

_SYSTEM = """You plan how an expert tutor will teach ONE topic of a school textbook to a {level} student, one small step at a time, so that an average student understands every idea in it and can answer any test question on it.

Use ONLY the TOPIC TEXT. Return ONLY JSON:
{{"hook":"...",
 "content_checklist":[{{"id":"c1","kind":"definition|case|figure|activity|number|formula|procedure","text":"...","page":N,"required":true}}],
 "hard_terms":[{{"term":"...","meaning":"...","first_step":0}}],
 "goals":[{{"id":"g1","objective":"...","checklist_ids":["c1"],"mastery":"say|use|catch"}}],
 "steps":[{{"title":"...","pages":[N],
   "move":"ask_first|figure_read|case_compare|worked_example|lab|visual|sort|socratic|explain",
   "goal_id":"g1","checklist_ids":["c1"],
   "explain":"...","example":"...","connect":"...",
   "figures":["7.8"],
   "interactive":{{"kind":"science_experiment|math_lesson","query":"...","experimentType":"...","topicKey":"..."}},
   "key_points":["..."],
   "key_terms":[{{"term":"...","meaning":"..."}}],
   "misconception":"...",
   "check":{{"type":"recall|understand|apply|do","question":"...","answer":"..."}},
   "reteach":"..."}}],
 "explain_back":{{"prompt":"...","points":["..."]}},
 "summary":["..."],
 "exam_questions":[{{"marks":1,"question":"...","answer_points":["..."],"checklist_ids":["c1"]}}]}}

WHO READS THIS: the STUDENT, not a teacher. Every field is said or shown to the student, so write TO them ("you"), never ABOUT them ("students often think", "the learner should"). Talk like a kind older friend explaining to an average {level} student: short sentences (at most about 15 words), everyday words. When the textbook uses a hard word (e.g. "regenerative", "ecosystem", "exploitation"), keep the word but explain it in plain words the first time. Do not copy the textbook's long sentences; retell them simply. Test: a 13-year-old with average English must understand every sentence the first time they hear it. Use plain words instead of formal ones: "has" not "exhibits", "plenty of" not "abundant", "fills up again" not "replenishes", "grow well" not "thrive", "use up" not "deplete".

Rules:
- COVER EVERYTHING VIA THE CHECKLIST, IN BOOK ORDER. content_checklist is the map of this topic: every definition, case study, example, activity, name, place, important number, formula, procedure, figure and box (such as "Let's remember", "Think about it", "Do you know?") gets one item. kind is exactly one of definition, case, figure, activity, number, formula, procedure. page is the textbook page when you know it. required is true when a test could ask it. id is short and stable (c1, c2, ...). Every required id appears in some step's checklist_ids. One idea or one case study per step: split a step rather than crowd it. A short topic needs 2-4 steps; a long one 5-10. Ten steps is right for a long topic; do not plan 11 or more, and do not squeeze a long topic into fewer than 5. Every example in the text is taught, not just named.
- SUBJECT MOVES: read SUBJECT in the user message. When SUBJECT looks like Math (math, mathematics, maths), prefer worked_example and visual. When it looks like Science (science, physics, chemistry, biology, evs), prefer lab and figure_read. When it looks like Social (social, history, geography, civics, economics, political), prefer case_compare and figure_read. Other subjects: mix moves. Vary the moves across the lesson. Do not use explain for every step.
- move: how this step is taught. One of ask_first, figure_read, case_compare, worked_example, lab, visual, sort, socratic, explain. ask_first opens with a question before the explanation. figure_read teaches from a figure. case_compare sets two textbook cases side by side. worked_example walks one problem. lab is a hands-on or experiment step. visual is a picture, number line, or diagram. sort asks the student to group items; there is no sort widget, so its check asks the student to group or match the items in words. socratic is a short chain of questions. explain is a plain telling, used when no other move fits.
- interactive: optional. Omit the key when this step needs no panel, or when you are unsure which panel fits. Include it only for a real panel: kind is science_experiment or math_lesson, and query is a concrete non-empty line naming the idea to open (e.g. "states of matter particle motion", "rhombus equal sides", "electric circuit"). Do not use vague queries like "science idea" or "math visual". experimentType (science catalog type such as states-of-matter) and topicKey (math topic) are optional but preferred when you know them. A Science lab step uses science_experiment. A Math visual step uses math_lesson. Do not claim a lab or a visual you did not put here.
- goal_id: the goal this step serves. checklist_ids: the checklist items THIS step actually teaches.
- goals: what the student can do when the topic is finished. mastery is say (state the idea), use (apply it in a new case), or catch (spot the mix-up). checklist_ids are the facts that goal needs.
- hard_terms: each textbook word an average {level} student would not already know. meaning is a short plain phrase (at most 12 words). first_step is the 0-based index of the ONE step that explains it. Explain that term there only, in its own short sentence, and do not define it again in later steps.
- explain: what the tutor says aloud for this step, 40-70 words (about 25 seconds), short simple sentences for {level}, no lists, no markdown. Open with the idea in one plain sentence, then the details. Include the step's facts (names, places, numbers, reasons) exactly as the text gives them. Say why, not just what.
- example: the textbook's own example or case for this step, retold in 1-2 sentences; "" if none.
- connect: one sentence linking the idea to everyday life the student knows (a comparison, not a new fact); "" if none fits. Do not start every connect with "Think of". Vary the link (a question, a comparison, a place the student knows). One "Think of" in the whole lesson is enough; zero is better.
- hook: one short, friendly question (at most 20 words) that links the topic to the student's own life before teaching starts. No facts. Make it open (what, why, how, what would happen if), never a yes/no question such as "Have you ever...?" or "Do you know...?".
- figures: figure numbers from the text (e.g. "7.8") that show this step's idea. Only numbers that appear in the text. A figure in the text must also be a checklist item of kind figure.
- key_points: 2-4 short lines a student would write in their notes. key_terms: words the student must know for this step; meaning = a short plain phrase (at most 12 words) a {level} student would understand, not the textbook's full definition. Do not repeat a hard_terms meaning in every step.
- misconception: a mix-up to avoid, said to the student in one sentence starting with "Don't" or "Remember" (e.g. "Don't mix them up: restoration fixes damage, regeneration creates new life."); never "Students often think ...". It must be TRUE: a "Don't think X" line names a wrong idea X, then the right one. "" if there is no real mix-up.
- check: one question the student answers in a few words, or a small action when type is do; answer = the key idea in at most 15 words (what a teacher would accept), not a long sentence. Mix the types across steps: recall (what/which), understand (why/how), apply (what would happen if / which other example), do (sort, label, predict, measure, or compute one step). Do not make every check recall. The answer must be supported by the text. When move is lab or visual, the check must use the on-screen panel (tap a shape, move a slider, say what you see) — never ask the student to draw with a compass or paper they do not have.
- reteach: a simpler second explanation of the same step (30-50 words), using a different comparison, for a student who got the check wrong.
- explain_back: ask the student to explain the whole topic in their own words; points = 3-5 ideas a good answer contains, each written as the fact itself, read aloud to the student ("Industries turn raw materials into higher-value goods."), never as a marking note ("Mentions...", "Explains that...", "States that...").
- summary: 4-6 one-line points covering the whole topic.
- exam_questions: 3-5 questions like a school test on this topic, mixing 1-mark, 3-mark and 5-mark; answer_points = what the teacher expects (one point per mark), each a fact the student would write, never a marking note like "Mentions ...". Include checklist_ids of the facts that question tests whenever they match the checklist.
- Never add facts, names, numbers, dates or places that are not in the TOPIC TEXT."""


def _level(class_level: str) -> str:
    m = re.search(r"(\d+)", class_level or "")
    return f"Class {m.group(1)}" if m else "school"


def _clean_str(v: Any, limit: int) -> str:
    s = re.sub(r"\s+", " ", str(v or "")).strip()
    # "2*10" and "(P/C) * 100" are sums, not markdown: keep them as × before the stars go.
    s = re.sub(r"(?<=[\w)%²³])(?: \* |\*)(?=[\d(₹])|(?<=[\d)%²³])(?: \* |\*)(?=[A-Za-z])", " × ", s)
    s = re.sub(r"[*_#`]+", "", s)
    return s[:limit]


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").lower())


_NAME_RE = re.compile(r"(?<![.!?:]\s)(?<!^)\b([A-Z][a-z]{2,}(?:\s+[A-Z][a-z]{2,})*)")
# Capitalised words that are not names (days, subject words the plan may use in comparisons).
_NOT_NAMES = frozenset({"india", "indian", "think", "imagine", "students", "remember", "class", "figure", "fig"})


def unsupported_names(text: str, src: str) -> list[str]:
    """Names (capitalised words inside a sentence) that the textbook text never mentions."""
    out = []
    for m in _NAME_RE.finditer(text or ""):
        name = m.group(1)
        words = [w for w in name.lower().split() if w not in _NOT_NAMES]
        if words and not all(w in src for w in words):
            out.append(name)
    return out


def _clean_id(v: Any, fallback: str = "") -> str:
    s = re.sub(r"[^A-Za-z0-9_-]", "", str(v or ""))[:40]
    return s or fallback


def _id_list(raw: Any, limit: int = 8) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    for item in raw:
        cid = _clean_id(item)
        if cid and cid not in out:
            out.append(cid)
        if len(out) >= limit:
            break
    return out


def _opt_page(v: Any) -> int | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, int):
        return v if v >= 0 else None
    s = str(v).strip()
    return int(s) if s.isdigit() else None


def _as_required(v: Any) -> bool:
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() not in ("false", "0", "no", "optional")
    return True


def _sanitize_interactive(raw: Any) -> dict | None:
    """Keep a panel only when kind is a known interactive and query is non-empty."""
    if not isinstance(raw, dict):
        return None
    kind = str(raw.get("kind") or "").strip().lower()
    query = _clean_str(raw.get("query"), 400)
    if kind not in _INTERACTIVE_KINDS or not query:
        return None
    out: dict[str, str] = {"kind": kind, "query": query}
    experiment = _clean_str(raw.get("experimentType") or raw.get("experiment_type"), 80)
    topic_key = _clean_str(raw.get("topicKey") or raw.get("topic_key"), 80)
    if experiment:
        out["experimentType"] = experiment
    if topic_key:
        out["topicKey"] = topic_key
    return out


def _sanitize_checklist(raw: Any) -> list[dict]:
    items: list[dict] = []
    seen: set[str] = set()
    for item in raw or []:
        if not isinstance(item, dict):
            continue
        text = _clean_str(item.get("text"), 240)
        if not text:
            continue
        cid = _clean_id(item.get("id"), f"c{len(items) + 1}")
        base = cid
        n = 2
        while cid in seen:
            cid = f"{base}_{n}"[:40]
            n += 1
        seen.add(cid)
        kind = str(item.get("kind") or "definition").strip().lower()
        if kind not in _CHECKLIST_KINDS:
            kind = "definition"
        entry: dict[str, Any] = {
            "id": cid,
            "kind": kind,
            "text": text,
            "required": _as_required(item.get("required", True)),
        }
        page = _opt_page(item.get("page"))
        if page is not None:
            entry["page"] = page
        items.append(entry)
        if len(items) >= 40:
            break
    return items


def _checklist_from_step_titles(steps: list[dict]) -> list[dict]:
    """Backward compatible map when an older plan has no checklist."""
    items: list[dict] = []
    for i, st in enumerate(steps):
        text = _clean_str(st.get("title"), 240) or f"Part {i + 1}"
        entry: dict[str, Any] = {
            "id": f"c{i + 1}",
            "kind": "definition",
            "text": text,
            "required": True,
        }
        pages = st.get("pages") or []
        if pages:
            entry["page"] = int(pages[0])
        items.append(entry)
    return items


def _sanitize_hard_terms(raw: Any, src: str, warnings: list[str]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for t in raw or []:
        if not isinstance(t, dict):
            continue
        term = _clean_str(t.get("term"), 60)
        meaning = _clean_str(t.get("meaning"), 200)
        if not term or not meaning:
            continue
        key = term.lower()
        if key in seen:
            continue
        if key not in src:
            warnings.append(f"hard term dropped, not in text: {term}")
            continue
        seen.add(key)
        entry: dict[str, Any] = {"term": term, "meaning": meaning}
        first = t.get("first_step", t.get("first_step_id"))
        if isinstance(first, bool) or first is None:
            step_ref = None
        elif isinstance(first, int):
            step_ref = first
        else:
            token = str(first).strip()
            step_ref = int(token) if token.lstrip("-").isdigit() else (_clean_id(token) or None)
        if step_ref is not None and step_ref != "":
            entry["first_step"] = step_ref
        out.append(entry)
        if len(out) >= 20:
            break
    return out


def _sanitize_goals(raw: Any, known_ids: set[str]) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for g in raw or []:
        if not isinstance(g, dict):
            continue
        objective = _clean_str(g.get("objective"), 240)
        if not objective:
            continue
        gid = _clean_id(g.get("id"), f"g{len(out) + 1}")
        base = gid
        n = 2
        while gid in seen:
            gid = f"{base}_{n}"[:40]
            n += 1
        seen.add(gid)
        mastery = str(g.get("mastery") or "say").strip().lower()
        if mastery not in _MASTERY:
            mastery = "say"
        ids = [i for i in _id_list(g.get("checklist_ids"), 12) if not known_ids or i in known_ids]
        out.append({"id": gid, "objective": objective, "checklist_ids": ids, "mastery": mastery})
        if len(out) >= 12:
            break
    return out


def validate_plan(
    data: Any, source: str, figure_keys: set[str], *, class_level: str = ""
) -> tuple[dict | None, list[str]]:
    """Keep a plan only if it has teachable steps; drop figures/terms the text does not have.

    New planner fields (move, interactive, checklist, hard terms, goals) are kept when
    present and filled in when an older plan omits them. Ten steps is valid for a long topic.
    """
    warnings: list[str] = []
    if not isinstance(data, dict):
        return None, ["not an object"]
    src = _norm_text(source)
    cited = set(figures_cited(source))
    steps: list[dict] = []
    for raw in data.get("steps") or []:
        if not isinstance(raw, dict):
            continue
        def grounded(field: str, limit: int) -> str:
            """A side field naming someone or somewhere the textbook never mentions is dropped."""
            text = _clean_str(raw.get(field), limit)
            bad = unsupported_names(text, src)
            if bad:
                warnings.append(f"{field} dropped, not in text: {bad[:3]} (step {raw.get('title')!r})")
                return ""
            return text

        explain = _clean_str(raw.get("explain"), 900)
        check = raw.get("check") if isinstance(raw.get("check"), dict) else {}
        question = _clean_str(check.get("question"), 300)
        answer = _clean_str(check.get("answer"), 300)
        if not explain or not question or not answer:
            warnings.append(f"step dropped (missing explain/check): {raw.get('title')!r}")
            continue
        figs = [
            str(f).strip()
            for f in raw.get("figures") or []
            if str(f).strip() in cited or str(f).strip() in figure_keys
        ]
        terms = []
        for t in raw.get("key_terms") or []:
            if not isinstance(t, dict):
                continue
            term = _clean_str(t.get("term"), 60)
            if term and term.lower() in src:
                terms.append({"term": term, "meaning": _clean_str(t.get("meaning"), 200)})
        # Numbers in the explanation that the textbook never gives are likely invented.
        for num in set(re.findall(r"\b\d{2,4}\b", explain)):
            if num not in src:
                warnings.append(f"number {num} not in text (step {raw.get('title')!r})")
        ctype = str(check.get("type") or "recall").strip().lower()
        move = str(raw.get("move") or "explain").strip().lower().replace("-", "_").replace(" ", "_")
        step = {
            "title": _clean_str(raw.get("title"), 90) or f"Part {len(steps) + 1}",
            "pages": [int(p) for p in raw.get("pages") or [] if str(p).isdigit()][:4],
            "move": move if move in _MOVES else "explain",
            "explain": explain,
            "example": grounded("example", 400),
            "connect": grounded("connect", 240),
            "figures": figs[:3],
            "key_points": [
                _clean_str(p, 160)
                for p in raw.get("key_points") or []
                if _clean_str(p, 160) and not unsupported_names(_clean_str(p, 160), src)
            ][:4],
            "key_terms": terms[:4],
            "misconception": grounded("misconception", 300),
            "check": {
                "type": ctype if ctype in _CHECK_TYPES else "recall",
                "question": question,
                "answer": answer,
            },
            "reteach": grounded("reteach", 500),
            "checklist_ids": _id_list(raw.get("checklist_ids")),
        }
        goal_id = _clean_id(raw.get("goal_id"))
        if goal_id:
            step["goal_id"] = goal_id
        interactive = _sanitize_interactive(raw.get("interactive"))
        if interactive:
            step["interactive"] = interactive
        if raw.get("scene") is not None:
            # Drawn by code, every number checked; dropped (falls back to figure/lab) on any doubt.
            # The step title is lesson text too: a picture titled like its step is not new content.
            step_text = " ".join((step["title"], explain, step["example"], question, answer))
            scene, why = build_scene_verbose(raw.get("scene"), class_level, step_text)
            if scene:
                step["scene"] = scene
            else:
                warnings.append(f"scene dropped: {why} (step {raw.get('title')!r}, asked {str(raw.get('scene'))[:160]})")
        steps.append(step)
    if not steps:
        return None, warnings + ["no usable steps"]
    # Every figure the text points at is shown somewhere: attach orphans to the step on their page.
    used = {f for s in steps for f in s["figures"]}
    for fig in figures_cited(source):
        if fig in used or fig not in figure_keys:
            continue
        page = _figure_page(source, fig)
        target = next((s for s in steps if page is not None and page in s["pages"]), steps[-1])
        if len(target["figures"]) < 4:
            target["figures"].append(fig)
    checklist = _sanitize_checklist(data.get("content_checklist"))
    if checklist:
        known = {c["id"] for c in checklist}
        for st in steps:
            st["checklist_ids"] = [i for i in st["checklist_ids"] if i in known]
    else:
        checklist = _checklist_from_step_titles(steps)
        for st, item in zip(steps, checklist):
            st["checklist_ids"] = [item["id"]]
    known = {c["id"] for c in checklist}
    hard_terms = _sanitize_hard_terms(data.get("hard_terms"), src, warnings)
    goals = _sanitize_goals(data.get("goals"), known)
    goal_ids = {g["id"] for g in goals}
    if goal_ids:
        for st in steps:
            if st.get("goal_id") and st["goal_id"] not in goal_ids:
                warnings.append(f"goal_id dropped, not in goals: {st['goal_id']}")
                st.pop("goal_id", None)
    connects = [s["connect"].strip() for s in steps if (s.get("connect") or "").strip()]
    if connects and all(re.match(r"(?i)^think of\b", c) for c in connects):
        warnings.append("every connect starts with 'Think of'")
    if steps and all(s["check"]["type"] == "recall" for s in steps):
        warnings.append("every check is recall")
    # A long topic prefers 5-10 steps. Keep 10; only note a plan that runs past that.
    if len(steps) > 10:
        warnings.append(f"{len(steps)} steps; prefer 5-10 for a long topic")
    if data.get("content_checklist"):
        taught = {i for s in steps for i in s.get("checklist_ids") or []}
        missing = [c["id"] for c in checklist if c.get("required", True) and c["id"] not in taught]
        if missing:
            warnings.append(f"checklist not tied to a step: {missing[:8]}")
    eb = data.get("explain_back") if isinstance(data.get("explain_back"), dict) else {}
    exam = []
    for q in data.get("exam_questions") or []:
        if not isinstance(q, dict) or not _clean_str(q.get("question"), 300):
            continue
        marks = q.get("marks")
        entry: dict[str, Any] = {
            "marks": int(marks) if str(marks).isdigit() and int(marks) in (1, 2, 3, 5) else 3,
            "question": _clean_str(q.get("question"), 300),
            "answer_points": [_clean_str(p, 200) for p in q.get("answer_points") or [] if _clean_str(p, 200)][:6],
        }
        ids = [i for i in _id_list(q.get("checklist_ids"), 6) if i in known]
        if ids:
            entry["checklist_ids"] = ids
        exam.append(entry)
    plan = {
        "hook": _clean_str(data.get("hook"), 240),
        "content_checklist": checklist,
        "hard_terms": hard_terms,
        "goals": goals,
        "steps": steps,
        "explain_back": {
            "prompt": _clean_str(eb.get("prompt"), 240)
            or "Now tell me this whole topic in your own words, as if you were explaining it to a friend.",
            "points": [_clean_str(p, 200) for p in eb.get("points") or [] if _clean_str(p, 200)][:5],
        },
        "summary": [_clean_str(p, 200) for p in data.get("summary") or [] if _clean_str(p, 200)][:6],
        "exam_questions": exam[:5],
    }
    return plan, warnings


def lesson_chat_context(plan: dict, topic_title: str, step_index: int = 0) -> str:
    """Short block to prepend/inject so side-question chat stays on this topic's plan."""
    plan = plan if isinstance(plan, dict) else {}
    title = _clean_str(topic_title, 160) or "this topic"
    steps = [s for s in (plan.get("steps") or []) if isinstance(s, dict)]
    titles: list[str] = []
    for i, st in enumerate(steps):
        name = _clean_str(st.get("title"), 90) or f"Step {i + 1}"
        titles.append(f"{i + 1}. {name}")
    if titles:
        try:
            idx = int(step_index)
        except (TypeError, ValueError):
            idx = 0
        idx = max(0, min(idx, len(titles) - 1))
        current = titles[idx]
    else:
        current = "(no steps yet)"
    lines = [f"Topic: {title}", "Steps:", *(titles or ["(none)"]), f"Current step: {current}"]
    terms: list[str] = []
    for t in plan.get("hard_terms") or []:
        if not isinstance(t, dict):
            continue
        term = _clean_str(t.get("term"), 40)
        if not term:
            continue
        meaning = _clean_str(t.get("meaning"), 80)
        terms.append(f"{term} ({meaning})" if meaning else term)
        if len(terms) >= 8:
            break
    if terms:
        lines.append("Hard terms: " + "; ".join(terms))
    return "\n".join(lines)


def _figure_page(source: str, fig: str) -> int | None:
    pos = source.find(fig)
    if pos < 0:
        return None
    marks = list(re.finditer(r"\[page (\d+)\]", source[:pos]))
    return int(marks[-1].group(1)) if marks else None


def _parse_json(raw: str) -> Any:
    m = re.search(r"\{[\s\S]*\}", raw or "")
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def _cache_key(upload_id: str, text_hash: str) -> str:
    return f"{_CACHE_PREFIX}/v{LESSON_VERSION}/{upload_id}/{text_hash}.json"


def _plan_key(upload_id: str, topic_title: str, source: str) -> str:
    return _cache_key(upload_id, hashlib.sha1(f"{topic_title}\n{source}".encode("utf-8")).hexdigest()[:16])


def _load(key: str) -> dict | None:
    if key in _mem:
        return _mem[key]
    try:
        from app.services.image_service.storage_backend import get_document_storage_backend

        raw = get_document_storage_backend().get_bytes(key)
        if raw:
            data = json.loads(raw.decode("utf-8"))
            _mem[key] = data
            return data
    except Exception as exc:
        logger.debug("[LESSON] cache read %s failed: %s", key, exc)
    return None


def _save(key: str, data: dict) -> None:
    _mem[key] = data
    try:
        from app.services.image_service.storage_backend import get_document_storage_backend

        get_document_storage_backend().save(key, json.dumps(data, ensure_ascii=False).encode("utf-8"))
    except Exception as exc:
        logger.warning("[LESSON] cache write %s failed: %s", key, exc)


def _lock_for(key: str) -> threading.Lock:
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


_POLISH = """You are an editor making a lesson easy for an average {level} student in India whose English is not strong. You get the lesson text as JSON. Rewrite ONLY the wording of each string so the student understands it the first time they read or hear it. Return the SAME JSON shape, the same keys, the same number of items in every list, in the same order.

Rules:
- Speak to the student ("you"). Short sentences, at most about 14 words. Everyday words.
- Keep EVERY fact exactly: every name, place, number, date, example, term and reason stays. Add no new facts, names, numbers or places.
- NEVER shorten by dropping content. If a sentence is long, split it into two or three short ones. A simpler explain usually has MORE sentences than the original, not fewer.
- Textbook terms the student must learn for the exam (e.g. renewable, ecosystem, deplete, sustainable, urbanisation) stay, but the first time each appears in a string, explain it in a SEPARATE short sentence right after: "Soil replenishes on its own. Replenish means to fill up again." Never put the meaning in the middle of a phrase ("Renewable, which means..., resources" is wrong). Explain each term once per string.
- Test answers (answer_points) are what the student writes in the exam: keep the exam terms, use simple clear sentences, keep every fact.
- Never define a plain everyday word ("Carefully means ..." is wrong). Only define real textbook terms.
- Replace formal words that are NOT exam terms with plain ones: "has" not "exhibits", "plenty of" not "abundant", "carefully" not "judiciously", "natural" not "inherent", "grow well" not "thrive".
- In key_terms, keep each "term" exactly; rewrite only "meaning", in at most 10 plain words.
- misconception starts with "Don't" or "Remember". Check it against that step's explain: the warning must be TRUE and clearly useful. A "Don't think X" line must name a WRONG idea X and then give the right one. If the line is false, backwards (e.g. "Don't think non-renewable means it will run out"), or confusing, rewrite it from the step's explain into a correct warning, or make it "" if no real mix-up exists.
- Never add words like "always", "never", "permanently", "all" that make a fact stronger than the explain says.
- No markdown, no lists inside strings, no emojis.
Return ONLY the JSON."""


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text or ""))


def _content_words(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{5,}", (text or "").lower())} - {"which", "means", "there", "their", "these", "those", "about", "would", "could", "should"}


def _same_facts(before: str, after: str, src: str, keep_content: bool = False) -> bool:
    """A polished line may change words, never facts: no new numbers or names, not much shorter or longer."""
    if not isinstance(after, str) or not after.strip():
        return False
    if _numbers(after) - _numbers(before) - _numbers(src):
        return False
    if unsupported_names(after, src):
        return False
    b, a = len(before.split()), len(after.split())
    # Shorter is fine (plain words are shorter); much shorter means facts were dropped.
    if b and not (0.35 * b <= a <= 1.9 * b + 6):
        return False
    if keep_content and b >= 12:
        # Teaching text: most of its ideas (word stems) must still be there.
        old = _content_words(before)
        if old and len(old & _content_words(after)) / len(old) < 0.5:
            return False
        if a < 0.7 * b:
            return False
    return True


# Formal words a Class 6-10 student may not know; fine only when explained right after.
_HARD_RE = re.compile(
    r"\b(abundant|exhibit\w*|replenish\w*|deplet\w*|sustainab\w*|inherent\w*|judicious\w*|thriv\w*|"
    r"regenerative|restorative|significant\w*|enrich\w*|exploit\w*|degrad\w*|finite|infinite|utili[sz]\w*|"
    r"implication\w*|prosperity|adequate\w*|subsequent\w*|consequent\w*|substantial\w*|predominant\w*|"
    r"facilitat\w*|commenc\w*|endeavou?r\w*|approximately|numerous|diminish\w*|ecosystems?|decompos\w*|"
    r"spawning|erosion|pollinat\w*|habitat\w*)\b",
    re.I,
)


def needs_simpler(text: str, max_words: int = 18) -> list[str]:
    """Why a line is still hard for an average student: long sentences, unexplained formal words."""
    issues = []
    for sent in re.split(r"(?<=[.!?])\s+", text or ""):
        if len(sent.split()) > max_words:
            issues.append(f"long sentence ({len(sent.split())} words)")
            break
    for m in _HARD_RE.finditer(text or ""):
        after = (text or "")[m.end():]
        word = m.group(0).lower()[:5]
        explained_here = re.match(r"\s*(?:\w+\s+)?(?:,\s*)?(?:which means|meaning|means|is|are|\()\b", after, re.I)
        # "Soil replenishes on its own. Replenish means to fill up again."
        # "Ecosystem services are benefits…": the term may be two words.
        explained_next = re.search(rf"\b{re.escape(word)}\w*(?:\s+\w+)?\s+(?:means|is|are)\b", after[:160], re.I)
        if not (explained_here or explained_next):
            issues.append(f"hard word '{m.group(0)}'")
    return issues


_DEEPEN = """You rewrite quiz questions for a {level} tutor. Each item has the explanation the student
just heard and a question whose answer can be copied straight from that explanation.
Rewrite each question so the student must think: ask why or how, what would happen if, or apply the
idea to a new case (a place, an object, a situation) that the explanation makes answerable.
Rules:
- Same fact or idea as the original; the answer must follow from the explanation alone.
- Do not quote the explanation's sentence in the question. At most 25 words, simple words for {level}.
- answer: what a teacher would accept, at most 15 words. No new names, numbers or dates.
- type: "understand" for why/how, "apply" for a new case.
Reply with JSON only: {{"checks":[{{"id":N,"type":"understand|apply","question":"...","answer":"..."}}]}}"""


def copyable_check(step: dict) -> bool:
    """The answer is lifted from the explanation and the question restates it (or is plain recall):
    a student can answer by copying the line they just read."""
    check = step.get("check") or {}
    if check.get("type") == "do":
        return False
    told = _stems(" ".join([step.get("explain", ""), step.get("example", ""), *(step.get("key_points") or [])]))
    ans, q = _stems(check.get("answer", "")), _stems(check.get("question", ""))
    if not ans or not told:
        return False
    lifted = len(ans & told) / len(ans) >= 0.75
    restated = bool(q) and len(q & told) / len(q) >= 0.5
    return lifted and (check.get("type") == "recall" or restated)


def checks_to_deepen(plan: dict) -> list[int]:
    """Copyable checks to rewrite; the first plain recall one stays as a warm-up."""
    flagged = [i for i, st in enumerate(plan.get("steps") or []) if copyable_check(st)]
    warm = next((i for i in flagged if plan["steps"][i]["check"].get("type") == "recall"), None)
    return [i for i in flagged if i != warm]


def deepen_checks(plan: dict, source: str, class_level: str, complete) -> tuple[dict, list[str]]:
    """One small call rewrites copyable checks into why / apply questions. A rewrite is kept only if
    it adds no names or numbers the textbook lacks and is not itself copyable; else the original stays.
    Returns notes starting "deepen failed" when the call could not run (try again later)."""
    picked = checks_to_deepen(plan)
    if not picked:
        return plan, []
    items = [
        {
            "id": i,
            "explanation": plan["steps"][i]["explain"],
            "question": plan["steps"][i]["check"]["question"],
            "answer": plan["steps"][i]["check"]["answer"],
        }
        for i in picked
    ]
    try:
        raw = complete(
            [
                {"role": "system", "content": _DEEPEN.format(level=_level(class_level))},
                {"role": "user", "content": json.dumps({"items": items}, ensure_ascii=False)},
            ],
            feature="topic_lesson",
            max_tokens=1500,
            temperature=0.3,
        )
        new = _parse_json(raw)
    except Exception as exc:  # noqa: BLE001 — deeper checks are optional
        return plan, [f"deepen failed: {exc}"]
    rows = new.get("checks") if isinstance(new, dict) else None
    if not isinstance(rows, list):
        return plan, ["deepen failed: bad reply"]
    src = _norm_text(source)
    steps = list(plan["steps"])
    kept = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        try:
            i = int(row.get("id"))
        except (TypeError, ValueError):
            continue
        if i not in picked:
            continue
        question = _clean_str(row.get("question"), 240)
        answer = _clean_str(row.get("answer"), 200)
        ctype = str(row.get("type") or "").strip().lower()
        if not question or not answer or ctype not in ("understand", "apply"):
            continue
        before = steps[i]["check"]
        if _numbers(question + " " + answer) - _numbers(before["question"] + " " + before["answer"]) - _numbers(source):
            continue
        if unsupported_names(question, src) or unsupported_names(answer, src):
            continue
        easier = {"question": before["question"], "answer": before["answer"]}
        trial = {**steps[i], "check": {**before, "type": ctype, "question": question, "answer": answer, "easier": easier}}
        if copyable_check(trial):
            continue
        steps[i] = trial
        kept.append(i + 1)
    return {**plan, "steps": steps}, [f"deepened checks for steps {kept} of {[i + 1 for i in picked]}"]


def _polish_failed(notes: list[str]) -> bool:
    return any(n.startswith("polish failed") or n.startswith("polish skipped") for n in notes)


def polish_plan(plan: dict, source: str, class_level: str, complete) -> tuple[dict, list[str]]:
    """Every student-facing line in plain words, hard terms explained: one pass over the whole
    lesson, then one stricter pass over only the parts that still read hard. A line is kept only
    if its facts are unchanged; otherwise the original stays. Never fails the lesson."""
    out, notes = _polish_once(plan, source, class_level, complete, None)
    hard = [i for i, st in enumerate(out["steps"]) if needs_simpler(st["explain"]) or needs_simpler(st["reteach"])]
    if hard and not any("polish failed" in n or "shape changed" in n for n in notes):
        out, more = _polish_once(out, source, class_level, complete, hard)
        notes += [f"second polish for parts {[i + 1 for i in hard]}"] + more
    left = [i + 1 for i, st in enumerate(out["steps"]) if needs_simpler(st["explain"])]
    if left:
        notes.append(f"parts still hard after polish: {left}")
    return out, notes


def _polish_once(
    plan: dict, source: str, class_level: str, complete, only: list[int] | None
) -> tuple[dict, list[str]]:
    warnings: list[str] = []
    src = _norm_text(source)
    picked = list(range(len(plan["steps"]))) if only is None else only
    view = {
        "hook": plan.get("hook", "") if only is None else "",
        "steps": [
            {
                "explain": st["explain"],
                "example": st["example"],
                "connect": st["connect"],
                "key_points": st["key_points"],
                "key_terms": st["key_terms"],
                "misconception": st["misconception"],
                "reteach": st["reteach"],
                "question": st["check"]["question"],
            }
            for st in (plan["steps"][i] for i in picked)
        ],
        "explain_back_prompt": plan["explain_back"]["prompt"] if only is None else "",
        "explain_back_points": plan["explain_back"]["points"] if only is None else [],
        "summary": plan["summary"] if only is None else [],
        "exam_questions": (
            [{"question": q["question"], "answer_points": q["answer_points"]} for q in plan["exam_questions"]]
            if only is None
            else []
        ),
    }
    system = _POLISH.format(level=_level(class_level))
    if only is not None:
        problems = {
            str(n + 1): needs_simpler(plan["steps"][i]["explain"]) + needs_simpler(plan["steps"][i]["reteach"])
            for n, i in enumerate(picked)
        }
        system += (
            "\n\nTHESE PARTS ARE STILL TOO HARD. Problems found (part number in this list: issues): "
            + json.dumps(problems)
            + ". Every sentence at most 14 words. Every formal word replaced, or explained with ', which means ...,'."
        )
    try:
        raw = complete(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": json.dumps(view, ensure_ascii=False)},
            ],
            feature="topic_lesson",
            max_tokens=6000,
            temperature=0.2,
        )
        new = _parse_json(raw)
    except Exception as exc:  # noqa: BLE001 — polishing is optional
        return plan, [f"polish failed: {exc}"]
    if not isinstance(new, dict) or len(new.get("steps") or []) != len(picked):
        return plan, ["polish skipped: shape changed"]
    # Map the polished parts back onto their places in the lesson.
    full_new_steps: list[dict] = [{} for _ in plan["steps"]]
    for i, nw in zip(picked, new["steps"]):
        full_new_steps[i] = nw
    new["steps"] = full_new_steps

    kept = dropped = 0

    def take(before: str, after: Any, limit: int, keep_content: bool = False) -> str:
        nonlocal kept, dropped
        after = _clean_str(after, limit) if isinstance(after, str) else ""
        if not before:
            return before
        if _same_facts(before, after, src, keep_content):
            kept += 1
            return after
        dropped += 1
        return before

    out = dict(plan)
    out["hook"] = take(plan.get("hook", ""), new.get("hook"), 300) if only is None else plan.get("hook", "")
    steps = []
    for idx, (st, nw) in enumerate(zip(plan["steps"], new["steps"])):
        if idx not in picked:
            steps.append(st)
            continue
        nw = nw if isinstance(nw, dict) else {}
        terms_new = {
            str(t.get("term", "")).strip().lower(): t.get("meaning")
            for t in (nw.get("key_terms") or [])
            if isinstance(t, dict)
        }
        kp_new = nw.get("key_points") if isinstance(nw.get("key_points"), list) else []
        steps.append(
            {
                **st,
                "explain": take(st["explain"], nw.get("explain"), 900, keep_content=True),
                "example": take(st["example"], nw.get("example"), 400, keep_content=True),
                "connect": take(st["connect"], nw.get("connect"), 240),
                "misconception": take(st["misconception"], nw.get("misconception"), 300),
                "reteach": take(st["reteach"], nw.get("reteach"), 500),
                "key_points": [
                    take(p, kp_new[i] if i < len(kp_new) else "", 160) for i, p in enumerate(st["key_points"])
                ],
                "key_terms": [
                    {**t, "meaning": take(t["meaning"], terms_new.get(t["term"].strip().lower()), 200)}
                    for t in st["key_terms"]
                ],
                "check": {**st["check"], "question": take(st["check"]["question"], nw.get("question"), 240)},
            }
        )
    out["steps"] = steps
    if only is None:
        ebp = new.get("explain_back_points") if isinstance(new.get("explain_back_points"), list) else []
        out["explain_back"] = {
            **plan["explain_back"],
            "prompt": take(plan["explain_back"]["prompt"], new.get("explain_back_prompt"), 300),
            "points": [take(p, ebp[i] if i < len(ebp) else "", 200) for i, p in enumerate(plan["explain_back"]["points"])],
        }
        eq = new.get("exam_questions") if isinstance(new.get("exam_questions"), list) else []
        exams = []
        for i, q in enumerate(plan["exam_questions"]):
            nq = eq[i] if i < len(eq) and isinstance(eq[i], dict) else {}
            na = nq.get("answer_points") if isinstance(nq.get("answer_points"), list) else []
            exams.append(
                {
                    **q,
                    "question": take(q["question"], nq.get("question"), 300),
                    "answer_points": [take(a, na[j] if j < len(na) else "", 200) for j, a in enumerate(q["answer_points"])],
                }
            )
        out["exam_questions"] = exams
        sm = new.get("summary") if isinstance(new.get("summary"), list) else []
        out["summary"] = [take(p, sm[i] if i < len(sm) else "", 200) for i, p in enumerate(plan["summary"])]
    warnings.append(f"polish kept {kept} lines, kept original for {dropped}")
    return out, warnings


# Bump to re-run add_scenes + verify_plan on every cached plan the next time its topic opens.
# 6/7: the label checker no longer refuses single digits ("1", "9") or ordinals ("100th"), and step
# titles count as step text, so pictures dropped for that are proposed and checked again; 7 retries refused pictures once.
# 8: longer reply cap (long lessons lost every picture) and one more ask after "no pictures".
# 9: worked-problem pictures (equations, percent change, rounding, standard form...), sliders on more
# pictures (saved ones are rebuilt), and fewer pictures refused over a heading, note or comma.
# 10: worked sums the planner skipped get a picture found by code; "25% of 120 = ..." no longer fails the arithmetic check.
# 11: code-found pictures also when the provider refuses; factor trees for square roots; no half equations.
# 12: things to explore (locker puzzle, factor pairs, tiles...), which replace fixed word charts.
# 13: sums checker no longer changes "84%" or "3x3" slips wrongly.
SCENE_PASS = 13

_ADD_SCENES = """You add code-drawn, animated pictures to a {level} lesson that is already written. For each step
below, choose ONE template from the list that shows what that step explains, using the numbers and
words of its explain or example (not the practice question). Give a picture to every step a template
fits: a worked example, a rule with numbers, a process, a comparison, a shape, an experiment. When both a
number picture and a word picture (process_steps, compare_two, sort_groups) fit, choose the number picture:
the student can change its numbers. For a puzzle or an idea, look first for a template that lets the student
try that exact idea. Skip only
steps that no template shows. Never change the lesson.
Return JSON {{"scenes": [{{"step": <step number>, "scene": {{"template": "...", "params": {{...}}}}}}]}}.
"""


_RETRY_SCENES = """Some pictures you chose were refused by the checker. The reason is given for each step.
Fix each one (same or another template) so it passes: every label, title, group and note must use
words and numbers that appear in that step's own text, and numbers must stay inside the template's
ranges. If no template can show the step honestly, leave it out.
Return JSON {{"scenes": [{{"step": <step number>, "scene": {{"template": "...", "params": {{...}}}}}}]}}.
"""


# 1500 cut off the reply for lessons of ~10 steps, and every picture was lost without a note.
_SCENE_MAX_TOKENS = 4000

_ASK_AGAIN = """

An earlier reply gave no usable pictures. Go through the steps one at a time and give a picture to each
step with a worked example, a rule with numbers, a method in stages or a comparison. If truly none of
the templates fits any step, return {"scenes": []}."""


def _scene_text(st: dict) -> str:
    chk = st.get("check") or {}
    return " ".join(
        (st.get("title") or "", st.get("explain") or "", st.get("example") or "", chk.get("question") or "", chk.get("answer") or "")
    )


def _open_for_picture(st: dict) -> bool:
    """No picture yet, or only a fixed chart of the step's words."""
    return not st.get("scene") or st["scene"].get("template") in WORD_TEMPLATES


def _apply_scenes(data: Any, steps: list[dict], class_level: str, notes: list[str]) -> dict[int, tuple[Any, str]]:
    """Build and check each proposed scene; return the refused ones by step index with the reason."""
    refused: dict[int, tuple[Any, str]] = {}
    for item in (data or {}).get("scenes") or []:
        if not isinstance(item, dict):
            continue
        try:
            i = int(item.get("step")) - 1
        except (TypeError, ValueError):
            continue
        if not 0 <= i < len(steps) or not _open_for_picture(steps[i]):
            continue
        st = steps[i]
        scene, why = build_scene_verbose(item.get("scene"), class_level, _scene_text(st))
        if scene and st.get("scene"):
            # Replacing a word chart: only with something the student can change, and only if it truly fits.
            if not scene.get("sliders"):
                continue
            problems, fixes = scene_problems(scene, " ".join((st.get("explain") or "", st.get("example") or "")))
            if problems or fixes:
                notes.append(f"kept the word chart: {problems[:1] or 'numbers differ'} (step {st.get('title')!r})")
                continue
        if scene:
            st["scene"] = scene
            notes.append(f"scene added to step {i + 1}: {scene['template']}")
            refused.pop(i, None)
        else:
            notes.append(f"scene dropped: {why} (step {st.get('title')!r})")
            refused[i] = (item.get("scene"), why)
    return refused


def _rebuild_scenes(plan: dict, class_level: str) -> dict:
    """Saved pictures get the current drawing and sliders. One that no longer builds is kept as it was."""
    steps = []
    for st in plan.get("steps") or []:
        old = st.get("scene")
        if old:
            new, _ = build_scene_verbose({"template": old.get("template"), "params": old.get("params")}, class_level, _scene_text(st))
            st = {**st, "scene": new or old}
        steps.append(st)
    return {**plan, "steps": steps}


def _add_auto_scenes(plan: dict, class_level: str, subject_name: str, notes: list[str]) -> tuple[dict, list[str]]:
    """Fill steps still without a picture from their own worked sums. Needs no provider."""
    if scene_subject(subject_name) != "math":
        return plan, notes
    steps = [dict(st) for st in plan.get("steps") or []]
    for i, st in enumerate(steps):
        if _open_for_picture(st):
            found = auto_scene(" ".join((st.get("explain") or "", st.get("example") or "")), class_level)
            if found:
                st["scene"] = found
                notes.append(f"scene added to step {i + 1}: {found['template']} (found by code)")
    return {**plan, "steps": steps}, notes


def add_scenes(plan: dict, class_level: str, subject_name: str, complete) -> tuple[dict, list[str]]:
    """One call for a cached plan made before pictures existed: pick a picture for each step that fits.

    Each one is built and checked like a planner scene; anything doubtful is left out. Pictures the
    checker refused go back once with the reason, so a wrong word or range can be fixed: most maths
    steps used to lose their picture over a label like "Finding Next Square" (live test 2026-12-21)."""
    steps = plan.get("steps") or []
    if not steps or not any(_open_for_picture(st) for st in steps) or scene_subject(subject_name) is None:
        return plan, []
    guide = planner_scene_guide(class_level, subject_name)
    view = [
        {"step": i + 1, "title": st.get("title", ""), "explain": st.get("explain", ""), "example": st.get("example", ""),
         "question": (st.get("check") or {}).get("question", ""), "answer": (st.get("check") or {}).get("answer", "")}
        for i, st in enumerate(steps)
        if _open_for_picture(st)
    ]
    def ask(extra: str = "") -> dict | None:
        raw = complete(
            [
                {"role": "system", "content": _ADD_SCENES.format(level=_level(class_level)) + "\n" + guide},
                {"role": "user", "content": json.dumps(view, ensure_ascii=False) + extra},
            ],
            feature="topic_lesson",
            max_tokens=_SCENE_MAX_TOKENS,
            temperature=0.1,
        )
        data = _parse_json(raw)
        return data if isinstance(data, dict) else None

    try:
        data = ask()
        if not (data or {}).get("scenes"):
            # "No pictures" for a whole lesson, or a reply that cannot be read: ask once more.
            data = ask(_ASK_AGAIN) or data
    except Exception as exc:  # noqa: BLE001 - provider down or out of quota: try again next open
        return _add_auto_scenes(plan, class_level, subject_name, [f"scene pass failed: {type(exc).__name__}"])
    if data is None:
        return _add_auto_scenes(plan, class_level, subject_name, ["scene pass failed: unreadable reply"])
    notes: list[str] = []
    steps = [dict(st) for st in steps]
    refused = _apply_scenes(data, steps, class_level, notes)
    if refused:
        retry = [
            {**next(v for v in view if v["step"] == i + 1), "refused_picture": sc, "reason": why}
            for i, (sc, why) in sorted(refused.items())
            if any(v["step"] == i + 1 for v in view)
        ]
        try:
            raw2 = complete(
                [
                    {"role": "system", "content": _RETRY_SCENES + "\n" + guide},
                    {"role": "user", "content": json.dumps(retry, ensure_ascii=False)},
                ],
                feature="topic_lesson",
                max_tokens=_SCENE_MAX_TOKENS,
                temperature=0.1,
            )
            retry_notes: list[str] = []
            _apply_scenes(_parse_json(raw2), steps, class_level, retry_notes)
            notes += [f"retry: {n}" for n in retry_notes]
        except Exception as exc:  # noqa: BLE001 - the first pass still counts
            notes.append(f"scene retry skipped: {type(exc).__name__}")
    return _add_auto_scenes({**plan, "steps": steps}, class_level, subject_name, notes)


def fit_plan_source(source: str, prompt_overhead: str, budget_tokens: int = 0) -> str:
    """Topic text cut (at a sentence end) so instructions + text stay under the input budget."""
    budget = budget_tokens or _PLAN_INPUT_TOKENS
    room = int((budget - len(prompt_overhead) / _CHARS_PER_TOKEN) * _CHARS_PER_TOKEN)
    if len(source) <= room:
        return source
    if room <= 0:
        return ""
    cut = source[:room]
    end = max(cut.rfind(m) for m in (". ", ".\n", "? ", "?\n", "! "))
    return cut[: end + 1] if end > room * 0.7 else cut


def _worked_failed(notes: list[str]) -> bool:
    return any(n.startswith("worked pass failed") for n in notes)


def _plan_prompt(class_level: str, subject_name: str, chapter_name: str, topic_title: str) -> tuple[str, str]:
    return _SYSTEM.format(level=_level(class_level)), (
        f"SUBJECT: {subject_name}\nCLASS: {class_level}\nCHAPTER: {chapter_name}\n"
        f"TOPIC: {topic_title}\n\nTOPIC TEXT:\n"
    )


def plan_topic(
    source: str,
    *,
    upload_id: str,
    topic_title: str,
    chapter_name: str,
    subject_name: str,
    class_level: str,
    figure_keys: set[str],
    complete=None,
) -> tuple[dict | None, list[str]]:
    """Cached plan for one topic text; one LLM call the first time any student opens it."""
    key = _plan_key(upload_id, topic_title, source)
    hit = _load(key)
    if hit and hit.get("polished", True) and hit.get("deepened") and hit.get("scene_pass") == SCENE_PASS:
        if hit.get("worked_pass") == WORKED_PASS or not needs_worked(hit["plan"], subject_name):
            return hit.get("plan"), hit.get("warnings") or []
    with _lock_for(key):
        if complete is None:
            from app.services.llm_client import complete_sync as complete
        hit = _load(key)
        if hit and hit.get("polished", True) and hit.get("deepened"):
            if hit.get("scene_pass") == SCENE_PASS:
                if hit.get("worked_pass") == WORKED_PASS or not needs_worked(hit["plan"], subject_name):
                    return hit.get("plan"), hit.get("warnings") or []
                # Saved before worked problems had steps: write them once, then save.
                lesson_progress.stage("checking")
                plan, notes = add_worked(hit["plan"], class_level, subject_name, complete)
                warnings = (hit.get("warnings") or []) + notes
                if not _worked_failed(notes):
                    _save(key, {**hit, "plan": plan, "warnings": warnings, "worked_pass": WORKED_PASS})
                return plan, warnings
            # Saved before pictures (or before this checker): add and check them once, then save.
            lesson_progress.stage("pictures")
            plan, notes = add_scenes(_rebuild_scenes(hit["plan"], class_level), class_level, subject_name, complete)
            plan, vnotes = verify_plan(plan, class_level, complete)
            warnings = (hit.get("warnings") or []) + notes + vnotes
            if not any(n.startswith("scene pass failed") for n in notes):
                _save(key, {**hit, "plan": plan, "warnings": warnings, "scene_pass": SCENE_PASS})
            return plan, warnings
        if hit and hit.get("plan") and hit.get("polished", True):
            # Cached before copyable checks were rewritten: rewrite them once, then save.
            lesson_progress.stage("questions")
            plan, notes = deepen_checks(hit["plan"], source, class_level, complete)
            done = not any(n.startswith("deepen failed") for n in notes)
            plan, snotes = add_scenes(_rebuild_scenes(plan, class_level), class_level, subject_name, complete)
            notes = notes + snotes
            pictured = not any(n.startswith("scene pass failed") for n in snotes)
            plan, vnotes = verify_plan(plan, class_level, complete)
            notes = notes + vnotes
            warnings = (hit.get("warnings") or []) + notes
            if done:
                _save(key, {**hit, "plan": plan, "warnings": warnings, "deepened": True,
                            **({"scene_pass": SCENE_PASS} if pictured else {})})
            return plan, warnings
        if hit and hit.get("plan"):
            # Saved while the polish could not run (rate limit / provider down): try it again now.
            lesson_progress.stage("simplifying")
            plan, notes = polish_plan(hit["plan"], source, class_level, complete)
            ok = not _polish_failed(notes)
            plan, vnotes = verify_plan(plan, class_level, complete)
            notes = notes + vnotes
            warnings = (hit.get("warnings") or []) + notes
            if ok:
                _save(key, {"plan": plan, "warnings": warnings, "topic": topic_title, "polished": True})
            return plan, warnings
        system, head = _plan_prompt(class_level, subject_name, chapter_name, topic_title)
        # Long topics are cut to fit the provider's input limit (else HTTP 413 on every key).
        # Grounding checks below still use the full text.
        prompt_source = fit_plan_source(source, system + head)
        if len(prompt_source) < len(source):
            logger.info(
                "[LESSON] %r topic text cut %d -> %d chars to fit the input limit",
                topic_title, len(source), len(prompt_source),
            )
        user = head + prompt_source
        plan, warnings = None, []
        lesson_progress.stage("writing")
        for attempt in range(2):
            raw = complete(
                [
                    # No picture guide here: it made long topics exceed Groq's per-request limit
                    # (HTTP 413). add_scenes adds the pictures in its own smaller call.
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                # Own route: the primary provider (LLM_TOPIC_LESSON_PROVIDER overrides). The shared
                # "lesson" feature defaults to the secondary provider, which may have no credit.
                feature="topic_lesson",
                # Long topics write ~15k-char plans; 6000 cut them off mid-JSON (unreadable).
                # Groq's per-request limit counts input only, so a bigger reply cap is safe.
                max_tokens=8000,
                temperature=0.2,
            )
            plan, warnings = validate_plan(_parse_json(raw), source, figure_keys, class_level=class_level)
            if plan:
                break
            logger.warning("[LESSON] plan attempt %d for %r rejected: %s", attempt + 1, topic_title, warnings[-3:])
        if plan:
            lesson_progress.stage("simplifying")
            plan, polish_notes = polish_plan(plan, source, class_level, complete)
            lesson_progress.stage("questions")
            plan, deepen_notes = deepen_checks(plan, source, class_level, complete)
            # One focused call fills pictures the big plan left out (it often skips them).
            lesson_progress.stage("pictures")
            plan, scene_notes = add_scenes(plan, class_level, subject_name, complete)
            # Polish and deepen reword the steps: check the final words against the pictures.
            lesson_progress.stage("checking")
            plan, verify_notes = verify_plan(plan, class_level, complete)
            # Last, so the steps are written from the final wording of each problem.
            plan, worked_notes = add_worked(plan, class_level, subject_name, complete)
            verify_notes = verify_notes + worked_notes
            warnings = warnings + polish_notes + deepen_notes + scene_notes + verify_notes
            # A plan whose polish failed is still saved (so the slow plan call isn't repeated),
            # marked unpolished, and the polish is retried the next time the topic is opened.
            _save(
                key,
                {
                    "plan": plan,
                    "warnings": warnings,
                    "topic": topic_title,
                    "polished": not _polish_failed(polish_notes),
                    "deepened": not any(n.startswith("deepen failed") for n in deepen_notes),
                    "scene_pass": SCENE_PASS if not any(n.startswith("scene pass failed") for n in scene_notes) else 0,
                    **({} if _worked_failed(worked_notes) else {"worked_pass": WORKED_PASS}),
                },
            )
        return plan, warnings


# Words every caption has; they say nothing about which step a figure belongs to.
_FIG_GENERIC = frozenset({"figur", "shows", "showi", "pictu", "image", "photo", "below", "above", "given", "diagr"})
_PANEL_KEY_RE = re.compile(r"^(?P<base>.+)\((?P<n>\d+)\)$")


def _figure_words(fig: dict) -> set[str]:
    text = " ".join(str(fig.get(k) or "") for k in ("caption", "title", "visual_description"))
    return _content_words(text) - _FIG_GENERIC


def _step_words(step: dict) -> set[str]:
    check = step.get("check") or {}
    parts = [
        step.get("title"), step.get("explain"), step.get("example"), step.get("misconception"),
        check.get("question"), check.get("answer"),
        *(step.get("key_points") or []),
        *(f"{t.get('term', '')} {t.get('meaning', '')}" for t in step.get("key_terms") or [] if isinstance(t, dict)),
    ]
    return _content_words(" ".join(str(p or "") for p in parts))


def _panels_of(base: str, figures: dict[str, dict]) -> list[str]:
    keys = []
    for k in figures:
        m = _PANEL_KEY_RE.match(k)
        if m and m.group("base") == base:
            keys.append((int(m.group("n")), k))
    return [k for _, k in sorted(keys)]


def fit_step_figures(plan: dict, figures: dict[str, dict]) -> dict:
    """A copy of the plan whose steps show every panel of a cited figure ("1.2" -> 1.2 and
    1.2(2)) and drop a figure whose caption shares no word with the step: a caption that
    sits on a shared page but belongs to the next topic (Fig. 1.4, the blue whale, on a
    latitude-and-longitude step). The cached plan is never changed in place."""
    steps = []
    dropped: list[str] = []
    for st in plan.get("steps") or []:
        words = _step_words(st)
        shown: list[str] = []
        for f in st.get("figures") or []:
            for k in [f, *_panels_of(f, figures)]:
                fig = figures.get(k)
                if fig is None:
                    continue
                fw = _figure_words(fig)
                if fw and not fw & words:
                    dropped.append(k)
                    continue
                if k not in shown:
                    shown.append(k)
        steps.append({**st, "figures": shown})
    # A figure that does not fit the step it was put on is shown on the step it does fit
    # (the most caption words in common), never silently lost.
    for k in dict.fromkeys(dropped):
        if any(k in s["figures"] for s in steps):
            continue
        fw = _figure_words(figures[k])
        best = max(range(len(steps)), key=lambda i: len(fw & _step_words(steps[i])), default=None)
        if best is not None and fw & _step_words(steps[best]) and len(steps[best]["figures"]) < 4:
            steps[best]["figures"].append(k)
    return {**plan, "steps": steps}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def clear_plan(plan: dict, source: str, *, upload_id: str, topic_title: str, class_level: str, subject_name: str, complete=None, again: bool = True) -> dict:
    """The plan with every step in its understandable wording (lesson_clarity), rewritten once per
    saved lesson. When the AI is busy the steps done so far are kept and the rest wait for the next open."""
    key = _plan_key(upload_id, topic_title, source)
    if (_load(key) or {}).get("clarity_pass") == CLARITY_PASS:
        return plan
    with _lock_for(key):
        hit = _load(key) or {}
        if hit.get("clarity_pass") == CLARITY_PASS:
            return hit.get("plan") or plan
        if any(st.get("clear") for st in (hit.get("plan") or {}).get("steps") or []):
            plan = hit["plan"]  # part-done earlier
        if hit.get("clarity_pass"):  # written under older rules: do every step again
            plan = {**plan, "steps": [{k: v for k, v in st.items() if k not in ("clear", "clear_tried")} for st in plan["steps"]]}
        live = complete is None
        if live:
            from app.services.llm_client import complete_sync as complete
        lesson_progress.stage("clarity")
        plan, notes = clarify_plan(plan, source, class_level, subject_name, complete)
        logger.info("[LESSON] %r clarity: %s", topic_title, notes)
        if hit.get("plan") and any(n.startswith("clearer") for n in notes):
            _save(key, {**hit, "plan": plan, "warnings": (hit.get("warnings") or []) + notes,
                        "clarity_pass": 0 if clarity_failed(notes) else CLARITY_PASS})
    if live and again and clarity_failed(notes):
        # The AI hit its per-minute limit part-way: finish it for the next opening, not now.
        _finish_later(key, lambda: clear_plan(plan, source, again=False, upload_id=upload_id, topic_title=topic_title,
                                              class_level=class_level, subject_name=subject_name))
    return plan


_BOARD_WAIT_SEC = 8.0


def with_boards(plan: dict, source: str, *, upload_id: str, topic_title: str, class_level: str, subject_name: str) -> dict:
    """The plan with its screen boards (lesson_board), written once per saved lesson. Waits a few seconds at most:
    a slow AI finishes in the background, and the student sees the plain wording this time."""
    key = _plan_key(upload_id, topic_title, source)
    hit = _load(key) or {}
    saved = {i: st["board"] for i, st in enumerate((hit.get("plan") or {}).get("steps") or []) if st.get("board")}

    def merged(boards: dict[int, dict], base: dict) -> dict:
        return {**base, "steps": [{**st, **({"board": boards[i]} if i in boards else {})} for i, st in enumerate(base["steps"])]}

    plan = merged(saved, plan)
    with _locks_guard:
        if not boards_missing(plan, subject_name) or f"board:{key}" in _finishing:
            return plan
        _finishing.add(f"board:{key}")
    box: dict[int, dict] = {}

    def work() -> None:
        try:
            from app.services.llm_client import complete_sync

            boards, notes = write_boards(plan, class_level, subject_name, complete_sync)
            logger.info("[LESSON] %r boards: %d written, %s", topic_title, sum(bool(b["text"]) for b in boards.values()), notes)
            box.update(boards)
            with _lock_for(key):
                now = _load(key) or {}
                if boards and now.get("plan"):  # a board whose step was reworded meanwhile is dropped by its "of"
                    _save(key, {**now, "plan": merged(boards, now["plan"])})
        except Exception as exc:  # noqa: BLE001 - the plain wording still teaches
            logger.warning("[LESSON] boards skipped: %s", exc)
        finally:
            with _locks_guard:
                _finishing.discard(f"board:{key}")

    thread = threading.Thread(target=work, name="lesson-board", daemon=True)
    thread.start()
    if not saved:  # a few steps still without a board are not worth a wait at every opening
        thread.join(_BOARD_WAIT_SEC)
    return merged(dict(box), plan)


_finishing: set[str] = set()


def _finish_later(key: str, run, tries: int = 5, gap: float = 90.0) -> None:
    with _locks_guard:
        if key in _finishing:
            return
        _finishing.add(key)

    def work() -> None:
        try:
            for _ in range(tries):
                time.sleep(gap)
                run()
                if (_load(key) or {}).get("clarity_pass") == CLARITY_PASS:
                    return
        except Exception as exc:  # noqa: BLE001 - the next opening tries again
            logger.warning("[LESSON] clarity could not finish: %s", exc)
        finally:
            with _locks_guard:
                _finishing.discard(key)

    threading.Thread(target=work, name="lesson-clarity", daemon=True).start()


def _topic_source(
    topics: list[dict], titles: list[str], i: int, chunks: list[Any], outline: dict | None, cap: int = _MAX_TOPIC_CHARS
) -> tuple[str, list[int]] | None:
    """The topic's own text: from its heading to the next topic's heading; when the heading is
    not in the text, from its page to the next topic's page."""
    if not chunks:
        return None
    full = chapter_text(chunks)
    cut = topic_slice(full, locate_topics(titles, full), i, cap)
    if cut is None and all(t.get("page") is not None for t in topics):
        end_matter = (outline or {}).get("end_matter_page")
        start, stop = topic_page_range(topics, i, chunks, end_matter)
        cut = topic_text(chunks, start, stop, last_topic=i == len(topics) - 1, cap=cap)
    return cut


_MIN_EXTRA_CHARS = 2500  # a shorter rest is the closing exercises, not teaching text
_MAX_EXTRAS = 3
_PARTS_WAIT_SEC = 6.0
_parts_tried: dict[str, float] = {}
_extras_turn = threading.Lock()  # one add-on lesson at a time: live chat shares the AI's limits


def left_out_texts(source: str, full: str, class_level: str, subject_name: str, chapter_name: str, title: str) -> list[str]:
    """What the lesson could not be written from: a long topic is cut to the AI's input limit, and
    "Square Numbers" lost all of Square Roots that way. Returned in pieces that each fit."""
    system, head = _plan_prompt(class_level, subject_name, chapter_name, title)
    used = fit_plan_source(source, system + head).rstrip()
    at = full.find(used[-80:]) if len(used) > 200 else -1
    if at < 0:
        return []
    rest = full[at + 80 :].strip()
    out: list[str] = []
    while len(rest) >= _MIN_EXTRA_CHARS and len(out) < _MAX_EXTRAS:
        piece = fit_plan_source(rest, system + head + " (continued 9)")
        if not piece:
            break
        out.append(piece)
        rest = rest[len(piece) :].strip()
    return out


def merge_plans(base: dict, extras: list[dict]) -> dict:
    """One lesson out of a topic's lesson and its add-ons, in book order."""
    plan = {**base, "steps": list(base.get("steps") or [])}
    have = {(s.get("title") or "").strip().lower() for s in plan["steps"]}
    for n, x in enumerate(extras, 1):
        offset = len(plan["steps"])
        tag = lambda ids, n=n: [f"x{n}{i}" for i in ids or []]  # noqa: E731 - "c1" is in every plan
        new = [s for s in x.get("steps") or [] if (s.get("title") or "").strip().lower() not in have]
        have |= {(s.get("title") or "").strip().lower() for s in new}
        plan["steps"] += [{**s, **({"checklist_ids": tag(s["checklist_ids"])} if s.get("checklist_ids") else {}),
                           **({"goal_id": f"x{n}{s['goal_id']}"} if s.get("goal_id") else {})} for s in new]
        known = {(t.get("term") or "").lower() for t in plan.get("hard_terms") or []}
        plan["hard_terms"] = [*(plan.get("hard_terms") or []), *(
            {**t, "first_step": offset + int(t["first_step"]) if str(t.get("first_step", "")).isdigit() else offset}
            for t in x.get("hard_terms") or [] if (t.get("term") or "").lower() not in known)]
        plan["content_checklist"] = [*(plan.get("content_checklist") or []), *({**c, "id": f"x{n}{c.get('id')}"} for c in x.get("content_checklist") or [])]
        plan["goals"] = [*(plan.get("goals") or []), *({**g, "id": f"x{n}{g.get('id')}", "checklist_ids": tag(g.get("checklist_ids"))} for g in x.get("goals") or [])]
        plan["summary"] = [*(plan.get("summary") or []), *(x.get("summary") or [])[:3]]
        plan["exam_questions"] = [*(plan.get("exam_questions") or []), *({**q, **({"checklist_ids": tag(q["checklist_ids"])} if q.get("checklist_ids") else {})} for q in x.get("exam_questions") or [])]
        back = plan.get("explain_back") or {}
        plan["explain_back"] = {**back, "points": [*(back.get("points") or []), *((x.get("explain_back") or {}).get("points") or [])[:2]][:7]}
    return plan


def _whole_topic(
    plan: dict, source: str, figures: dict, pages: list[int], *, topics: list[dict], titles: list[str], i: int, chunks: list[Any],
    outline: dict | None, cid: str, chapter_name: str, subject_name: str, class_level: str, build_now: bool = False,
) -> tuple[dict, dict, list[int]]:
    """The plan with the add-on lessons that are ready, divided into parts. An add-on not written yet is
    written in the background for the next opening, so nobody waits for it. Never fails the lesson."""
    try:
        cap = 10**7
        slices = [(_topic_source(topics, titles, j, chunks, outline, cap) or ("", []))[0] for j in range(len(titles))]
        owners = figure_owners(slices)
        full = rehome_figure_captions(slices, i, owners, cap)
        texts = left_out_texts(source, full, class_level, subject_name, chapter_name, titles[i])
        segments, sources, extras = [len(plan["steps"])], [source], []
        for n, text in enumerate(texts, 1):
            own = sorted({int(p) for p in re.findall(r"\[page (\d+)\]", text)})
            # The page the text starts on is marked before it.
            before = re.findall(r"\[page (\d+)\]", full[: max(0, full.find(text[:80]))])
            own = sorted({*own, *([int(before[-1])] if before else [])})
            figs = {k: v for k, v in topic_figures([cid], own).items() if i in owners.get(re.sub(r"\(\d+\)$", "", k), {i})}
            name = f"{titles[i]} (continued {n})"
            key = _plan_key(cid, name, text)
            scope = dict(upload_id=cid, topic_title=name, class_level=class_level, subject_name=subject_name)

            def write(text=text, figs=figs, scope=scope) -> None:
                got, _ = plan_topic(text, chapter_name=chapter_name, figure_keys=set(figs), **scope)
                if got:
                    with_boards(clear_plan(got, text, **scope), text, **scope)

            hit = _load(key) or {}
            if not (hit.get("plan") and hit.get("clarity_pass") == CLARITY_PASS):
                if build_now:
                    write()
                    hit = _load(key) or {}
                else:
                    _write_extra_later(key, write)
            # In order: a later piece is not taught before one that is still missing.
            if not hit.get("plan") or hit.get("clarity_pass") != CLARITY_PASS:
                break
            x = drop_unmatched_interactives(fit_boards(fit_worked(fit_step_figures(hit["plan"], figs), subject_name)), titles[i], class_level, subject_name)
            extras.append(x)
            figures = {**figs, **figures}
            pages = sorted({*pages, *own})
            sources.append(text)
        for n, x in enumerate(extras, 1):
            before_n = len(plan["steps"])
            plan = merge_plans(plan, [x]) if n == 1 else merge_plans(plan, [{**x}])
            segments.append(len(plan["steps"]) - before_n)
        plan = _with_parts(plan, segments, sources, full, topics[i], titles[i], cid, wait=None if build_now else _PARTS_WAIT_SEC)
    except Exception as exc:  # noqa: BLE001 - the plain lesson still teaches
        logger.warning("[LESSON] %r parts skipped: %s", titles[i], exc)
    return plan, figures, pages


def _write_extra_later(key: str, write) -> None:
    """Write one add-on lesson in the background; the next opening of the topic includes it."""
    from app.services.llm_client import seconds_until_available

    if seconds_until_available("topic_lesson") > 0:
        return
    with _locks_guard:
        if f"extra:{key}" in _finishing:
            return
        _finishing.add(f"extra:{key}")

    def work() -> None:
        try:
            with _extras_turn:
                write()
        except Exception as exc:  # noqa: BLE001 - the next opening tries again
            logger.warning("[LESSON] add-on lesson not written: %s", exc)
        finally:
            with _locks_guard:
                _finishing.discard(f"extra:{key}")

    threading.Thread(target=work, name="lesson-extra", daemon=True).start()


def _with_parts(plan: dict, segments: list[int], sources: list[str], full: str, topic: dict, title: str, cid: str, wait: float | None) -> dict:
    subs = [s for s in topic.get("subtopics") or [] if s.get("key") and s.get("title")]
    sections: list[tuple[str, str, str]] = []
    spans = [(s, at) for s, at in zip(subs, locate_topics([s["title"] for s in subs], full)) if at is not None] if len(subs) >= 2 else []
    if len(spans) >= 2:
        tkey = str(topic.get("key") or "")
        if spans[0][1] >= 600:
            sections.append((f"{tkey}::getting started", "Getting started", full[: spans[0][1]]))
        ends = [at for _, at in spans[1:]] + [len(full)]
        sections += [(s["key"], s["title"], full[at:end]) for (s, at), end in zip(spans, ends)]
    args = dict(upload_id=cid, topic_key=str(topic.get("key") or ""), topic_title=title, segments=segments, sources=sources, sections=sections)
    done = divide(plan, **args)
    if done.get("parts") and (sections or "hook_setup" in done or wait is not None):
        return done
    if wait is not None:  # refused a moment ago: do not make every student wait for another try
        tried = _parts_tried.get(f"{cid}:{title}", 0.0)
        if time.monotonic() - tried < 600:
            return done
        _parts_tried[f"{cid}:{title}"] = time.monotonic()
    box: list[dict] = []

    def work() -> None:
        try:
            from app.services.llm_client import complete_sync

            box.append(divide(plan, **args, complete=complete_sync))
        except Exception as exc:  # noqa: BLE001 - the steps are listed without parts this time
            logger.warning("[LESSON] %r not divided into parts: %s", title, exc)

    thread = threading.Thread(target=work, name="lesson-parts", daemon=True)
    thread.start()
    thread.join(wait)
    return box[0] if box else done


def build_topic_lesson(
    *,
    board: str,
    class_level: str,
    subject_name: str,
    chapter_ids: list[str],
    chapter_name: str,
    topic_ref: str = "",
    topic_index: int | None = None,
    current_index: int | None = None,
    complete=None,
    extras_now: bool = False,
    resolve_only: bool = False,
    match_content: bool = False,
) -> dict | None:
    """Lesson for the topic the student named; None when the chapter or topic is not found.

    ``resolve_only`` returns just which topic it is (no LLM call), so the voice tutor can say
    "Let's open topic 4" while the plan is built. ``match_content`` (lesson mode) also finds the
    topic an ordinary question is about, by its title and text, when no topic is named.
    """
    from app.modules.student_learning.topic_progress import chapter_outline_and_chunks, list_chapter_topics

    if not chapter_ids or not str(chapter_ids[0]).isdigit():
        return None
    cid = int(chapter_ids[0])
    kw = dict(
        chapter_id=cid, board=board, class_level=class_level, subject_name=subject_name, chapter_name=chapter_name
    )
    topics = [t for t in list_chapter_topics(**kw) if t.get("title")]
    if not topics:
        return None
    titles = [str(t["title"]) for t in topics]
    if topic_index is None:
        topic_index = resolve_topic_index(topic_ref, titles, current_index)
    start_step: int | None = None
    if topic_index is None and (part := find_part(str(cid), topic_ref, [str(t.get("key") or "") for t in topics])):
        topic_index, start_step = part  # "teach me square roots": one part of a topic
    outline: dict | None = None
    chunks: list[Any] = []
    if topic_index is None and match_content and topic_ref.strip():
        outline, chunks = chapter_outline_and_chunks(**kw)
        texts = [(_topic_source(topics, titles, i, chunks, outline) or ("", []))[0] for i in range(len(titles))]
        topic_index = match_topic_by_content(topic_ref, titles, texts)
    if topic_index is None or not 0 <= topic_index < len(topics):
        return None
    if resolve_only:
        return {
            "topic_index": topic_index,
            "topic_title": titles[topic_index],
            "total_topics": len(titles),
            "next_topic_title": titles[topic_index + 1] if topic_index + 1 < len(titles) else "",
            **({"start_step": start_step} if start_step is not None else {}),
        }
    if not chunks:
        outline, chunks = chapter_outline_and_chunks(**kw)
    if not chunks:
        return None
    cut = _topic_source(topics, titles, topic_index, chunks, outline)
    if cut is None:
        logger.info("[LESSON] chapter %s topic %r: heading and pages not found", cid, titles[topic_index])
        return None
    source, pages = cut
    if len(source.split()) < 15:
        return None
    # Captions printed beside a topic boundary belong to the topic they illustrate, not to
    # whichever side of the heading they fall on in reading order.
    slices = [
        (_topic_source(topics, titles, j, chunks, outline) or ("", []))[0] if j != topic_index else source
        for j in range(len(titles))
    ]
    owners = figure_owners(slices)
    source = rehome_figure_captions(slices, topic_index, owners)
    own_pages = [p for n, js in owners.items() if topic_index in js and (p := figure_page_of(slices, n)) is not None]
    pages = sorted({*pages, *own_pages})
    figures = {
        k: v
        for k, v in topic_figures([str(cid)], pages).items()
        if topic_index in owners.get(re.sub(r"\(\d+\)$", "", k), {topic_index})
    }
    plan, warnings = plan_topic(
        source,
        upload_id=str(cid),
        topic_title=titles[topic_index],
        chapter_name=chapter_name,
        subject_name=subject_name,
        class_level=class_level,
        figure_keys=set(figures),
        complete=complete,
    )
    if not plan:
        return None
    if warnings:
        logger.info("[LESSON] %r plan warnings: %s", titles[topic_index], warnings[:5])
    plan = clear_plan(
        plan, source, upload_id=str(cid), topic_title=titles[topic_index],
        class_level=class_level, subject_name=subject_name, complete=complete,
    )
    if complete is None:
        plan = with_boards(
            plan, source, upload_id=str(cid), topic_title=titles[topic_index], class_level=class_level, subject_name=subject_name
        )
    plan = fit_boards(fit_worked(fit_step_figures(plan, figures), subject_name))
    plan = drop_unmatched_interactives(plan, titles[topic_index], class_level, subject_name)
    if complete is None:
        plan, figures, pages = _whole_topic(
            plan, source, figures, pages, topics=topics, titles=titles, i=topic_index, chunks=chunks, outline=outline,
            cid=str(cid), chapter_name=chapter_name, subject_name=subject_name, class_level=class_level, build_now=extras_now,
        )
    return {
        "topic_index": topic_index,
        "topic_title": titles[topic_index],
        "total_topics": len(titles),
        "next_topic_title": titles[topic_index + 1] if topic_index + 1 < len(titles) else "",
        "pages": [min(pages), max(pages)] if pages else [],
        "plan": plan,
        "figures": {k: v for k, v in figures.items() if any(k in s["figures"] for s in plan["steps"])},
    }


def ready_topics(
    *, board: str, class_level: str, subject_name: str, chapter_ids: list[str], chapter_name: str
) -> list[dict]:
    """Topics of the chapter whose lesson is already saved, so it opens without the AI."""
    from app.modules.student_learning.topic_progress import chapter_outline_and_chunks, list_chapter_topics

    if not chapter_ids or not str(chapter_ids[0]).isdigit():
        return []
    cid = int(chapter_ids[0])
    kw = dict(
        chapter_id=cid, board=board, class_level=class_level, subject_name=subject_name, chapter_name=chapter_name
    )
    topics = [t for t in list_chapter_topics(**kw) if t.get("title")]
    titles = [str(t["title"]) for t in topics]
    outline, chunks = chapter_outline_and_chunks(**kw)
    slices = [(_topic_source(topics, titles, j, chunks, outline) or ("", []))[0] for j in range(len(titles))]
    owners = figure_owners(slices)
    return [
        {"topic_index": j, "topic_title": title}
        for j, title in enumerate(titles)
        if slices[j]
        and (_load(_plan_key(str(cid), title, rehome_figure_captions(slices, j, owners))) or {}).get("plan")
    ]


def mark_topic_complete(
    db,
    user,
    *,
    board: str,
    class_level: str,
    subject_name: str,
    chapter_id: int,
    chapter_name: str,
    topic_index: int,
    parts: list[dict] | None = None,
    finished: bool = True,
) -> bool:
    """Count a topic as covered once its lesson was finished (all steps, explain-back, test).

    ``parts`` ({"key", "weak"}): the parts the student went through. With them only those are
    counted, and one whose questions were missed is kept as "needs practice". ``finished`` False:
    a part ended, the topic goes on."""
    from app.modules.student_learning.service import ensure_scope_or_reset
    from app.modules.student_learning.topic_progress import list_chapter_topics, mark_topic_keys_covered

    topics = list_chapter_topics(
        chapter_id=chapter_id, board=board, class_level=class_level, subject_name=subject_name, chapter_name=chapter_name
    )
    if not 0 <= topic_index < len(topics):
        return False
    t = topics[topic_index]
    subs = [s.get("key") for s in t.get("subtopics") or [] if s.get("key")]
    weak: dict[str, bool] = {}
    if parts is not None:
        allowed = {*subs, *(p["key"] for p in (chapter_parts(str(chapter_id)).get(t.get("key")) or {}).get("parts") or [])}
        weak = {p["key"]: bool(p.get("weak")) for p in parts if p.get("key") in allowed}
        keys = [*weak, *([t["key"]] if finished and t.get("key") else [])]
    else:
        keys = [k for k in [t.get("key") if finished else None, *(subs if finished else [])] if k]
    mark_topic_keys_covered(
        db,
        user_id=user.id,
        chapter_id=chapter_id,
        keys=keys,
        weak=weak,
        topics=topics,
        subject_name=subject_name,
        chapter_name=chapter_name,
        scope_key=ensure_scope_or_reset(db, user),
        board=board,
        class_level=class_level,
    )
    db.commit()
    return True


# ---------------------------------------------------------------------------
# Grading lesson answers (text chat; voice grades in the Nest server the same way)
# ---------------------------------------------------------------------------

_POINT_STOP = frozenset(
    "the and for with from that this they them their there were was are has have had been into than then "
    "also its which who when where what why how because due very more most such some many other others".split()
)


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z0-9]{3,}", (text or "").lower()) if w not in _POINT_STOP}


def point_covered(point: str, answer: str) -> bool:
    """Offline: the answer has >=40% (and >=2) of the point's content words."""
    want = _stems(point)
    if not want:
        return False
    hit = len(want & _stems(answer))
    return hit >= min(2, len(want)) and hit / len(want) >= 0.4


_GRADES = ("PARTIALLY_CORRECT", "NOT_AN_ANSWER", "INCORRECT", "CORRECT")

_CHECK_SYSTEM = """You check a school student's answer to a question asked right after a short lesson.
Work in this order:
1. says: what the student's words claim, in a few words.
2. conflict: true when that claim goes against the lesson or the expected answer (opens / closes, more / less, all / some, a wrong number, name or reason), else false.
3. grade:
- INCORRECT: a real try that is wrong. Whenever conflict is true, the grade is INCORRECT, even if many words match the expected answer.
- CORRECT: it gives the key idea of the expected answer and is true in the lesson. Simple or broken English, short words and spelling slips are fine. Do not ask for every detail. A true answer to the question that the lesson supports is also CORRECT, even if worded differently from the expected answer.
- PARTIALLY_CORRECT: true, but a needed part of the idea is missing.
- NOT_AN_ANSWER: a new question, a request or a remark, not a try at this question.
The same words as the expected answer do not make it right: judge what the student is claiming.
4. why: only when INCORRECT, else "". One sentence of at most 22 easy words, said to the student ("You ..."): name the exact slip in their thinking, using the lesson. Never say the expected answer, only what went wrong. No words like parity or partially. "Your answer is wrong" is useless.
JSON only: {"says":"...","conflict":true or false,"grade":"...","why":"..."}"""

_POINTS_SYSTEM = (
    "A school student answered a question. For each numbered point, decide if the answer states that idea, in any "
    "words. Be fair but do not give credit for a point the answer does not contain. "
    "Set attempt to false only when the student is not trying to answer: they ask something, talk about the "
    "conversation, clarify their own words, complain or make a request. Any try at answering, however wrong or short, "
    'is attempt true. JSON only: {"attempt":true or false,"covered":[numbers of the points the answer contains]}'
)


def _plain(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.]+", (text or "").lower())).strip(" .")


def _signs(text: str) -> str:
    """The maths signs _plain leaves out: "-2" was marked right for "2"."""
    return "".join(re.findall(r"[-+*/^<>=√%]|[²³]", (text or "").translate(str.maketrans("−–×÷", "--*/")))).lstrip("+")


async def grade_check(question: str, expected: str, answer: str, lesson: str = "") -> str:
    """The grade alone (see grade_answer)."""
    return (await grade_answer(question, expected, answer, lesson))[0]


async def grade_answer(question: str, expected: str, answer: str, lesson: str = "") -> tuple[str, str]:
    """(one of _GRADES, or UNCERTAIN when it could not be checked; what exactly went wrong, or "").

    ``lesson`` is what the student was just taught: without it "Person 2 opens all lockers" passed
    against "Toggles every 2nd locker"."""
    from app.services.llm_client import complete

    # "Write one expression using 1, 2, 3, 4": the saved answer is one of many right ones.
    if exact := grade_open_ask(question, answer):
        return exact, ""
    if _plain(expected) and _plain(expected) == _plain(answer) and _signs(expected) == _signs(answer):
        return "CORRECT", ""
    note = "\nThe expected answer is only one example: any answer that fits the question is CORRECT." if is_open_ask(question) else ""
    told = f"Lesson: {lesson}\n" if lesson else ""
    try:
        raw = await complete(
            [
                {"role": "system", "content": _CHECK_SYSTEM},
                {"role": "user", "content": f"{told}Question: {question}\nExpected: {expected}\nStudent: {answer}{note}"},
            ],
            feature="chat",
            max_tokens=260,
            temperature=0.0,
            timeout=20.0,
            mode="fast",
        )
    except Exception as exc:
        # Shared words cannot tell "opens" from "closes": say nothing about right or wrong.
        logger.warning("[LESSON] grade_check failed: %s", exc)
        return "UNCERTAIN", ""
    grade = _read_grade(raw)
    why = _read_why(raw, expected, f"{lesson} {question} {answer}") if grade == "INCORRECT" else ""
    # "64 is 4 cubed" as the reason tells the answer (4) before the second try.
    told = _numbers(why) & _numbers(expected) - _numbers(question) - _numbers(answer)
    return grade, "" if told else why


def _read_why(raw: str, expected: str, known: str) -> str:
    """The one-line reason, only when it is safe to say: short, no new numbers, answer not given away."""
    m = re.search(r'"why"\s*:\s*"((?:[^"\\]|\\.)*)"', re.sub(r"<think>[\s\S]*?</think>", "", raw or ""))
    if not m:
        return ""
    try:
        why = json.loads(f'"{m.group(1)}"').strip()
    except json.JSONDecodeError:
        return ""
    if not 4 <= len(why.split()) <= 32 or _numbers(why) - _numbers(known):
        return ""
    want, said = _plain(expected), _plain(why)
    if want and f" {want} " in f" {said} ":
        return ""
    key = _content_words(expected)
    # "Person 2 toggles every 2nd locker" as the reason is the answer itself.
    if len(key) >= 3 and len(key & _content_words(why)) / len(key) > 0.7:
        return ""
    return why if why[-1] in ".!?" else f"{why}."


_TEACH_AGAIN = """A student of {level} answered twice and is still wrong. Teach this one idea again in a NEW way.
- explain: 45 to 90 words. First find the student's mistake in your head and teach against it. Take one smaller or easier real case of the SAME idea (not a comparison with something else) and go through it completely: what we have, what happens, why, and what it shows. End with the idea in one line. Sentences of 8 to 15 everyday words joined by because and so, not a string of tiny facts. Speak to the student; no greeting, no praise, no symbols like * and #.
- question: ONE new question, at most 25 words, on the same idea but a different case from the first question and from your example. It must have one clear right answer that follows from your explanation. The answer must not be sitting in the question.
- answer: the right answer, at most 20 words.
Use only facts from the lesson. For sums, list every number and count them carefully.
Example of the way to explain: "Take the number 6 and look for numbers that multiply to give it. 1 times 6 makes 6, so 1 and 6 are partners. 2 times 3 also makes 6, so 2 and 3 are partners. That gives four factors, 1, 2, 3 and 6, and every one has a different partner. Partners always come in twos, so the count is even."
JSON only: {{"explain":"...","question":"...","answer":"..."}}"""

_TEACH_AGAIN_CHECK = """You check a teacher's short explanation, a question and its answer before a weak student sees them.
Go through the explanation one sentence at a time and work out every count, sum and claim yourself. Then answer the question yourself.
ok is false when any sentence is untrue or misleading, when "always", "never" or "all" is not really true, when the example does not show the idea, or when the given answer is wrong or not the only right one.
JSON only: {"ok": true or false, "problem": "..."}"""


async def teach_again(level: str, lesson: str, question: str, expected: str, answer: str) -> dict[str, str] | None:
    """Another way in after two wrong answers, with a new question. None when none could be trusted
    or the student would wait too long (the lesson then gives the answer and asks again at the end)."""
    try:
        async with asyncio.timeout(12.0):
            for _ in range(2):  # a refused draft usually has one slip: a second draft is often fine
                if got := await _teach_again(level, lesson, question, expected, answer):
                    return got
            return None
    except asyncio.TimeoutError:
        logger.info("[LESSON] teach_again took too long")
        return None


async def _teach_again(level: str, lesson: str, question: str, expected: str, answer: str) -> dict[str, str] | None:
    from app.services.answer_clarity import unclear
    from app.services.equation_check import check_equations
    from app.services.llm_client import complete

    asked = f"Lesson: {lesson}\nFirst question: {question}\nIts answer: {expected}\nStudent said: {answer or 'I do not know'}"
    try:
        raw = await complete(
            [{"role": "system", "content": _TEACH_AGAIN.format(level=level)}, {"role": "user", "content": asked}],
            feature="topic_lesson", max_tokens=500, temperature=0.3, timeout=12.0, mode="fast",
        )
        m = re.search(r"\{[\s\S]*\}", re.sub(r"<think>[\s\S]*?</think>", "", raw or ""))
        got = json.loads(m.group(0)) if m else {}
        out = {k: str(got.get(k) or "").strip() for k in ("explain", "question", "answer")}
        if not (35 <= len(out["explain"].split()) <= 120 and 3 <= len(out["question"].split()) <= 35):
            return None
        if not out["answer"] or len(out["answer"].split()) > 30 or _plain(out["question"]) == _plain(question):
            return None
        if not check_equations(f"{out['explain']}\n{out['answer']}").ok:
            return None
        if any("longer than" in w or "tiny facts" in w for w in unclear(out["explain"], level)):
            return None
        if unsupported_names(out["explain"], f"{asked} {lesson}"):
            return None
        # A second model answers the new question from the explanation: a wrong key would teach a wrong thing.
        solved = await complete(
            [
                {"role": "system", "content": _TEACH_AGAIN_CHECK},
                {"role": "user", "content": f"Text: {out['explain']}\nQuestion: {out['question']}\nGiven answer: {out['answer']}"},
            ],
            feature="lesson_clarity", max_tokens=1500, temperature=0.0, mode="reason",
        )
        if not re.search(r'"ok"\s*:\s*true', solved or "", re.I):
            logger.info("[LESSON] teach_again refused by the checker")
            return None
        return out
    except Exception as exc:
        logger.warning("[LESSON] teach_again failed: %s", exc)
        return None


def _read_grade(raw: str) -> str:
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw or "")
    m = re.search(r'"grade"\s*:\s*"?([A-Za-z_]+)', text)
    said = (m.group(1) if m else text).upper()
    grade = next((g for g in _GRADES if g in said), "UNCERTAIN")
    # It noticed a clash with the lesson: that answer is never praised.
    if grade in ("CORRECT", "PARTIALLY_CORRECT") and re.search(r'"conflict"\s*:\s*true', text, re.I):
        return "INCORRECT"
    return grade


async def grade_points(question: str, points: list[str], answer: str) -> tuple[list[int], bool]:
    """(indexes of the covered points, True when the reply was not an attempt to answer)."""
    from app.services.llm_client import complete

    if not points:
        return [], False
    fallback = [i for i, p in enumerate(points) if point_covered(p, answer)]
    listed = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(points))
    try:
        raw = await complete(
            [
                {"role": "system", "content": _POINTS_SYSTEM},
                {"role": "user", "content": f"Question: {question}\nPoints:\n{listed}\nStudent: {answer}"},
            ],
            feature="chat",
            max_tokens=200,
            temperature=0.0,
            timeout=20.0,
            mode="fast",
        )
    except Exception as exc:
        logger.warning("[LESSON] grade_points failed: %s", exc)
        return fallback, False
    m = re.search(r'\{[^{}]*"covered"[^{}]*\}', re.sub(r"<think>[\s\S]*?</think>", "", raw or ""))
    try:
        parsed = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        parsed = {}
    nums = parsed.get("covered")
    if not isinstance(nums, list):
        return fallback, False
    out: list[int] = []
    for n in nums:
        try:
            i = int(n) - 1
        except (TypeError, ValueError):
            continue
        if 0 <= i < len(points) and i not in out:
            out.append(i)
    return sorted(out), not out and parsed.get("attempt") is False
