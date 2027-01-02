"""The named parts of a topic lesson ("Part 3: Patterns in squares", steps 6-9).

A lesson used to be one flat list of steps, so a student could not tell which sub-topic they were on.
Where the textbook lists sub-topics, every step is put under the one whose text it teaches (no AI).
Most topics list none: there the steps are grouped and named by one small AI call, once per lesson.
Parts always follow book order and never overlap. They are kept in one small file per chapter, apart
from the saved lessons, which are not touched.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_PREFIX = "_topic_parts/v4"
_MIN_STEPS = 4  # a shorter lesson has nothing to divide
_MAX_PART_STEPS = 5

_SYSTEM = """You divide a school lesson into its parts, for the list a student sees before starting.
You get the topic, the lesson's steps in order, its opening question and the start of the textbook text.
- parts: group neighbouring steps that teach the same sub-topic. Keep the order; every step is in exactly one part. {count} A part has 2 to 4 steps (5 at most). A part of one single step is allowed only when that step fits neither neighbour.
- title: how a friendly teacher would name that sub-topic for a child of this class: 2 to 6 words that read as a natural phrase, true for ALL its steps. Good: "The locker puzzle", "What is a square number?", "Patterns in squares", "Finding square roots". Bad, because they are words pushed together: "Locker Puzzle Factors", "Square Number Definitions", "Odd Differences Squares". Use normal small letters after the first word. Not "Introduction", not "Part 1", not the topic's own name, no two alike.
- first, last: STEP numbers (1 to {steps}).
- remember: the label (like "2b") of the one note from that part's own steps that is most worth remembering: the main rule or idea as a full statement, not a detail of one example.
- setup: some opening questions ask about a story, puzzle or object the student has not been told about yet. Then tell it first in 2 or 3 short simple sentences (at most 45 words), only with facts from the textbook text, and without giving the answer to the question. When the question makes sense on its own, setup is "".
JSON only: {{"parts":[{{"title":"...","first":1,"last":3,"remember":"2b"}}],"setup":"..."}}"""


def _stems(text: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[a-z]{4,}", (text or "").lower())} - {"what", "which", "that", "this", "with", "from", "their", "these", "there", "when", "have", "does"}


def _step_text(st: dict) -> str:
    return " ".join([st.get("title") or "", st.get("explain") or "", st.get("example") or "", *(st.get("key_points") or [])])


def _finish(rows: list[dict], steps: list[dict], topic_key: str) -> list[dict]:
    """Give each part its key and the line to remember: a checked note of its own steps, never new words."""
    out = []
    for r in rows:
        own = steps[r["first"] : r["first"] + r["count"]]
        notes = [k.strip() for st in own for k in st.get("key_points") or [] if 3 <= len(k.split()) <= 25]
        want = _stems(r["title"])
        best = max(notes, key=lambda k: len(want & _stems(k)), default="")
        slug = re.sub(r"[^a-z0-9]+", " ", r["title"].lower()).strip()
        out.append({"title": r["title"], "key": r.get("key") or f"{topic_key}::{slug}"[:160], "first": r["first"], "count": r["count"], "remember": r.get("remember") or best})
    return out


def book_parts(steps: list[dict], sections: list[tuple[str, str, str]]) -> list[dict]:
    """Steps under the textbook's own sub-topics. ``sections``: (key, title, text) in book order.

    Each step goes to the section whose words it shares most, with the order kept (a later step is
    never in an earlier section). A section no step teaches is simply absent.
    """
    if len(sections) < 2 or not steps:
        return []
    words = [_stems(text) | _stems(title) for _, title, text in sections]
    spread: dict[str, int] = {}
    for w in words:
        for x in w:
            spread[x] = spread.get(x, 0) + 1

    def score(i: int, j: int) -> float:
        own = _stems(_step_text(steps[i]))
        total = sum(1 / spread.get(x, 1) for x in own) or 1.0
        named = len(_stems(steps[i].get("title") or "") & _stems(sections[j][1]))
        return sum(1 / spread[x] for x in own & words[j]) / total + 0.3 * named

    n, m = len(steps), len(sections)
    best = [[0.0] * m for _ in range(n)]
    back = [[0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            k = max(range(j + 1), key=lambda a: best[i - 1][a]) if i else 0
            best[i][j] = score(i, j) + (best[i - 1][k] if i else 0.0)
            back[i][j] = k
    j = max(range(m), key=lambda a: best[n - 1][a])
    at = [0] * n
    for i in range(n - 1, -1, -1):
        at[i] = j
        j = back[i][j]
    rows: list[dict] = []
    for i, j in enumerate(at):
        if rows and rows[-1]["j"] == j:
            rows[-1]["count"] += 1
        else:
            rows.append({"j": j, "key": sections[j][0], "title": sections[j][1], "first": i, "count": 1})
    return rows


def read_parts(raw: str, steps: list[dict], topic_title: str) -> list[dict]:
    """The AI's grouping, only when it covers every step once, in order, with usable names."""
    return check_parts(raw, steps, topic_title)[0]


def check_parts(raw: str, steps: list[dict], topic_title: str) -> tuple[list[dict], str]:
    """(the grouping, "") or ([], what is wrong with it, said so that the AI can put it right)."""
    m = re.search(r"\{[\s\S]*\}", re.sub(r"<think>[\s\S]*?</think>", "", raw or ""))
    try:
        got = json.loads(m.group(0)).get("parts") if m else None
    except (json.JSONDecodeError, AttributeError):
        got = None
    if not isinstance(got, list) or not got:
        return [], "The reply was not the JSON asked for."
    rows: list[dict] = []
    at = 0
    seen = {topic_title.strip().lower()}
    known = _stems(" ".join(_step_text(s) for s in steps))
    for p in got:
        try:
            first, last, title = int(p["first"]) - 1, int(p["last"]) - 1, re.sub(r"[*_#`]+|\s+", " ", str(p["title"])).strip(" .:")
        except (KeyError, TypeError, ValueError):
            return [], "Every part needs title, first and last."
        if first != at or last < first or last >= len(steps):
            return [], f"first and last are STEP numbers: the parts must cover STEP 1 to STEP {len(steps)} in order, each step once."
        if last - first + 1 > _MAX_PART_STEPS:
            return [], f'"{title}" has {last - first + 1} steps; split it, 5 is the most.'
        if title.lower() == topic_title.strip().lower():
            return [], f'"{title}" is the topic\'s own name; say what this part of it teaches.'
        if title.lower() in seen:
            return [], f'"{title}" is used twice.'
        if not 1 <= len(title.split()) <= 8:
            return [], f'"{title}" is too long; use 2 to 6 words.'
        if _stems(title) and not _stems(title) & known:
            return [], f'"{title}" uses no word of its steps.'
        seen.add(title.lower())
        pick = re.fullmatch(r"(?:note )?(\d+)([a-t])", str(p.get("remember") or "").strip().lower())
        i, j = (int(pick[1]) - 1, ord(pick[2]) - 97) if pick else (-1, 0)
        notes = (steps[i].get("key_points") or []) if first <= i <= last else []
        rows.append({"title": title, "first": first, "count": last - first + 1, **({"remember": notes[j]} if j < len(notes) else {})})
        at = last + 1
    if at != len(steps):
        return [], f"STEP {at + 1} to STEP {len(steps)} are in no part."
    alone = [r["title"] for r in rows if r["count"] == 1]
    if len(alone) > max(1, len(steps) // 4) and len(steps) >= 4:
        return [], f"Too many parts have one step ({', '.join(alone)}). Join them with a neighbour and name the whole."
    return rows, ""


def read_setup(raw: str, source: str) -> str:
    """The story told before the opening question, only with names and numbers the textbook has."""
    from app.services.topic_lesson import _numbers, unsupported_names

    m = re.search(r"\{[\s\S]*\}", re.sub(r"<think>[\s\S]*?</think>", "", raw or ""))
    try:
        text = re.sub(r"\s+", " ", str(json.loads(m.group(0)).get("setup") or "")).strip() if m else ""
    except (json.JSONDecodeError, AttributeError):
        return ""
    if not 6 <= len(text.split()) <= 60 or "?" in text:
        return ""
    if _numbers(text) - _numbers(source) or unsupported_names(text, source.lower()):
        return ""
    return text if text[-1] in ".!" else f"{text}."


def _key(upload_id: str) -> str:
    return f"{_PREFIX}/{upload_id}.json"


def chapter_parts(upload_id: str) -> dict[str, dict]:
    """{topic key: {"parts": [...], "segments": {...}}} of every lesson of the chapter divided so far."""
    from app.services.topic_lesson import _load

    return _load(_key(upload_id)) or {}


def _segment_id(steps: list[dict]) -> str:
    return hashlib.sha1("\n".join(s.get("title") or "" for s in steps).encode()).hexdigest()[:12]


def _name_segment(steps: list[dict], *, topic_title: str, hook: str, source: str, complete, count: str) -> tuple[list[dict], str]:
    listed = "\n".join(
        f"STEP {i + 1}: {s.get('title')}\n" + "\n".join(f"   note {i + 1}{chr(97 + j)}: {k}" for j, k in enumerate((s.get("key_points") or [])[:20]))
        for i, s in enumerate(steps)
    )
    user = f"TOPIC: {topic_title}\nSTEPS:\n{listed}\n\nOPENING QUESTION: {hook or 'none'}\nTEXTBOOK TEXT:\n{source[:2200]}"
    messages = [{"role": "system", "content": _SYSTEM.format(count=count, steps=len(steps))}, {"role": "user", "content": user}]
    for _ in range(3):
        raw = complete(messages, feature="topic_lesson", max_tokens=900, temperature=0.1)
        rows, wrong = check_parts(raw, steps, topic_title)
        if rows:
            return rows, read_setup(raw, source) if hook else ""
        logger.info("[LESSON] %r grouping refused: %s", topic_title, wrong)
        messages = [*messages[:2], {"role": "assistant", "content": (raw or "")[-1500:]}, {"role": "user", "content": f"That cannot be used. {wrong} Send the whole JSON again."}]
    return [], ""


def divide(
    plan: dict,
    *,
    upload_id: str,
    topic_key: str,
    topic_title: str,
    segments: list[int],
    sources: list[str],
    sections: list[tuple[str, str, str]] | None = None,
    complete=None,
) -> dict:
    """The plan with ``parts`` (and ``hook_setup``). ``segments``: how many steps each lesson text gave
    (a long topic is taught from several): each is named on its own, so adding one later never renames
    the parts a student has already finished. ``complete`` None: only what is already saved."""
    from app.services.topic_lesson import _lock_for, _load, _save

    steps = plan.get("steps") or []
    if len(steps) < _MIN_STEPS and len(segments) < 2:
        return plan
    saved = (chapter_parts(upload_id).get(topic_key) or {}).get("segments") or {}
    named = dict(saved)
    rows: list[dict] = []
    at = 0
    for n, source in zip(segments, sources):
        own = steps[at : at + n]
        sid = _segment_id(own)
        hit = named.get(sid)
        if hit is None and complete is not None:
            few = "Make 1 part, or 2 when they clearly teach different things." if n < _MIN_STEPS else f"Make {max(2, n // 4)} to {min(4, (n + 1) // 2)} parts."
            got, setup = _name_segment(own, topic_title=topic_title, hook=plan.get("hook") or "" if at == 0 else "", source=source, complete=complete, count=few)
            if got:
                hit = named[sid] = {"parts": got, "setup": setup}
        if hit:
            rows += [{**p, "first": p["first"] + at} for p in hit["parts"]]
        at += n
    setup = (named.get(_segment_id(steps[: segments[0]])) or {}).get("setup") or ""
    by_book = book_parts(steps, sections or [])
    if len(by_book) >= 2:
        rows = by_book
    if sum(r["count"] for r in rows) != len(steps) or len(rows) < 2:
        return {**plan, "hook_setup": setup} if setup else plan
    parts = _finish(rows, steps, topic_key)
    entry = {"segments": named, "parts": [{k: p[k] for k in ("title", "key", "first", "count")} for p in parts]}
    if (chapter_parts(upload_id).get(topic_key) or {}) != entry:
        key = _key(upload_id)
        with _lock_for(key):
            _save(key, {**(_load(key) or {}), topic_key: entry})
    return {**plan, "parts": parts, **({"hook_setup": setup} if setup else {})}


def find_part(upload_id: str, ref: str, topic_keys: list[str]) -> tuple[int, int] | None:
    """(topic index, first step) of the part the student named: "teach me square roots"."""
    from app.services.topic_lesson import _NEXT_RE, _NUM_RE, _fold, _words, resolve_topic_index

    if _NUM_RE.search(ref or "") or _NEXT_RE.search(ref or ""):
        return None  # "topic 50" names a topic, never the 50th part
    saved = chapter_parts(upload_id)
    rows: list[tuple[int, dict[str, Any]]] = [
        (i, p) for i, k in enumerate(topic_keys) for p in (saved.get(k) or {}).get("parts") or []
    ]
    hit = resolve_topic_index(ref, [p["title"] for _, p in rows]) if rows else None
    if hit is None:  # "square roots" names "Understanding square roots"; one word alone is too little
        want = {_fold(w) for w in _words(ref)}
        hit = next((n for n, (_, p) in enumerate(rows) if len(want) >= 2 and want <= {_fold(w) for w in _words(p["title"])}), None)
    return (rows[hit][0], int(rows[hit][1]["first"])) if hit is not None else None
