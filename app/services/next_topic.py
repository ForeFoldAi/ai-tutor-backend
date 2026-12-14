"""'Next' / 'continue' moves the lesson to the next topic of the chapter, in book order.

Without this, a bare "ok, next" had no topic words: the search found the same passages and
the tutor taught the same topic again (live audit 2026-12-14, every subject).

The taught topics come from this chat's own tutor replies, so it works without a login and
without a database write. Env NEXT_TOPIC_ROUTING=0 switches it off.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any

logger = logging.getLogger(__name__)

_NEXT_RE = re.compile(
    r"^(?:(?:ok(?:ay)?|yes|yeah|yep|sure|alright|fine|good|great|cool|got\s+it|done|understood|thanks?|thank\s+you)"
    r"[\s,.!]*)*"
    r"(?:please\s+)?(?:"
    r"next(?:\s+(?:topic|one|part|section|lesson|concept|subtopic))?"
    r"|(?:let'?s\s+|can\s+we\s+|we\s+can\s+)?(?:move|go)\s+(?:on|ahead|forward)(?:\s+to\s+the\s+next(?:\s+topic)?)?"
    r"|(?:let'?s\s+)?(?:continue|carry\s+on|proceed)(?:\s+(?:the\s+)?(?:lesson|chapter|teaching))?"
    r"|(?:let'?s\s+)?continue\s+(?:from\s+)?where\s+(?:we|i|you)\s+(?:stopped|left(?:\s+off)?)(?:\s+last\s+time)?"
    r"|what(?:'?s|\s+is)?\s+next"
    r"|teach\s+me\s+(?:the\s+)?next(?:\s+topic)?"
    r")(?:\s+please)?[\s.!?]*$",
    re.I,
)


def enabled() -> bool:
    return (os.getenv("NEXT_TOPIC_ROUTING", "1").strip().lower() not in ("0", "false", "no", "off"))


def is_next_topic_request(query: str) -> bool:
    """'ok, next' / 'move on' / 'continue where we stopped' — no topic words of its own."""
    q = (query or "").strip()
    return bool(q) and len(q.split()) <= 12 and bool(_NEXT_RE.match(q))


_JUNK_UNIT_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s*)?(?:activity|activities|figure|fig\.?|table|exercises?|questions?|"
    r"group\s+activity|let\s+us\s+(?:do|think)|think\s+and\s+discuss|try\s+these|keywords?)"
    r"(?:\s*[\d.]+)?$",
    re.I,
)
_START_RE = re.compile(
    r"\b(?:start|begin|from\s+the\s+(?:beginning|start)|first\s+topic|teach\s+me\s+(?:this|the)\s+chapter)\b",
    re.I,
)
_WORD_RE = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "the and of to in on for with from into its it is are a an by at as or our their this that "
    "what how why some part".split()
)


def _units(topics: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """(topic title, unit title) in book order: subtopics, or the topic when it has none."""
    out: list[tuple[str, str]] = []
    for t in topics or []:
        title = (t.get("title") or "").strip()
        if not title or _JUNK_UNIT_RE.match(title):
            continue
        subs = [(s.get("title") or "").strip() for s in (t.get("subtopics") or [])]
        subs = [s for s in subs if s and not _JUNK_UNIT_RE.match(s)]
        if subs:
            out.extend((title, s) for s in subs)
        else:
            out.append((title, title))
    return out


def _words(text: str) -> set[str]:
    return {w for w in _WORD_RE.findall((text or "").lower()) if w not in _STOP}


def _unit_score(unit: str, reply_words: set[str]) -> float:
    """Share of the unit title's words the reply uses as whole words."""
    # Numbers ("10s", "1,000s") say little about which topic a reply taught.
    toks = [w for w in _WORD_RE.findall(unit.lower()) if w not in _STOP and len(w) >= 3 and not any(c.isdigit() for c in w)]
    if not toks:
        return 0.0
    return sum(1 for w in toks if w in reply_words) / len(toks)


def _taught_unit(units: list[tuple[str, str]], reply: str) -> int | None:
    """The one unit a tutor reply teaches: the best title match (whole words, >= 60%).

    A reply that matches three or more units fully is a topic list or chapter preview.
    """
    words = _words(reply)
    scores = [_unit_score(u, words) for _, u in units]
    if sum(1 for x in scores if x >= 0.99) >= 3:
        return None
    best = max(range(len(units)), key=lambda i: (scores[i], -i))
    return best if scores[best] >= 0.6 else None


def next_unit(topics: list[dict[str, Any]], history: list[dict] | None) -> tuple[str, str, str] | None:
    """(topic, unit, last taught unit or "") for the first untaught unit after the last taught one.

    A tutor reply to "start the chapter" taught the first unit. Wraps to the start;
    None when every unit is taught.
    """
    units = _units(topics)
    if not units:
        return None
    taught: list[int] = []  # study order
    last_user = ""
    for turn in history or []:
        role = (turn.get("role") or "").lower()
        text = turn.get("content") or ""
        if role == "user":
            last_user = text
            continue
        if role != "assistant":
            continue
        # "Start the chapter from the beginning" teaches the first unit, whatever words it used.
        hit = 0 if not taught and _START_RE.search(last_user) else _taught_unit(units, text)
        if hit is not None:
            if hit in taught:
                taught.remove(hit)
            taught.append(hit)
    if not taught:
        return units[0][0], units[0][1], ""
    last = taught[-1]
    done = set(taught)
    for i in list(range(last + 1, len(units))) + list(range(0, last)):
        if i not in done:
            return units[i][0], units[i][1], units[last][1]
    return None


def chapter_topics(
    chapter_ids: list[str] | None, *, board: str, class_level: str, subject_name: str, chapter: str
) -> list[dict[str, Any]]:
    from app.modules.student_learning.topic_progress import list_chapter_topics

    try:
        chapter_id = int(str((chapter_ids or [""])[0]).strip())
    except (TypeError, ValueError):
        return []
    try:
        return list_chapter_topics(
            chapter_id=chapter_id,
            board=board,
            class_level=class_level,
            subject_name=subject_name,
            chapter_name=chapter,
        )
    except Exception:
        logger.debug("next topic: chapter topics failed", exc_info=True)
        return []


def next_topic_query(
    query: str,
    history: list[dict] | None,
    *,
    chapter_ids: list[str] | None,
    board: str = "",
    class_level: str = "",
    subject_name: str = "",
    chapter: str = "",
    student_key: str = "",
) -> str | None:
    """The question to answer instead of a bare 'next': 'Now teach me X …'.

    Never word it "topics of this chapter": that is the topic-list shortcut, which would
    answer with the list instead of the lesson.

    In a new chat (no tutor reply yet) a logged-in student continues from saved progress.
    None when this is not a 'next' turn, the chapter has no topic list, or all are taught.
    """
    if not enabled() or not is_next_topic_request(query) or not chapter_ids:
        return None
    if student_key and str(student_key).isdigit() and not any(
        (t.get("role") or "").lower() == "assistant" for t in history or []
    ):
        saved = _saved_progress_query(
            student_key, chapter_ids, board=board, class_level=class_level,
            subject_name=subject_name, chapter=chapter,
        )
        if saved:
            return saved
    topics = chapter_topics(
        chapter_ids, board=board, class_level=class_level, subject_name=subject_name, chapter=chapter
    )
    pick = next_unit(topics, history)
    if not pick:
        return None
    topic, unit, last = pick
    name = unit if unit == topic else f"{unit} (part of {topic})"
    if last:
        return (
            f"Now teach me {name}. We already finished {last}, so do not repeat it."
        )
    return f"Teach me {name} first."


def _pointer_name(p: dict[str, Any] | None) -> str:
    if not p:
        return ""
    sub, top = (p.get("subtopic") or "").strip(), (p.get("topic") or "").strip()
    return f"{sub} (part of {top})" if sub and top and sub != top else (sub or top)


def _saved_progress_query(
    student_key: str, chapter_ids: list[str], *, board: str, class_level: str, subject_name: str, chapter: str
) -> str | None:
    """'Continue' in a new chat: the next topic after where saved progress says they stopped."""
    from app.modules.student_learning.topic_progress import resume_snapshot

    snap = resume_snapshot(
        student_user_id=student_key, chapter_ids=chapter_ids, subject_name=subject_name,
        chapter=chapter, board=board, class_level=class_level,
    )
    if not snap or not int(snap.get("topics_covered") or 0) and not snap.get("current"):
        return None
    nxt, cur = _pointer_name(snap.get("next")), _pointer_name(snap.get("current"))
    if not nxt:
        return None
    if cur:
        return f"Now teach me {nxt}. Last time we stopped after {cur}, so do not repeat it."
    return f"Now teach me {nxt}."
