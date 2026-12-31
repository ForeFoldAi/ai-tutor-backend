"""A written "board" for maths answers: given values, the formula, each substitution step.

Voice answers are spoken prose ("The formula is P equals 4 times s… if s is 7, you multiply 4 by
7"), and a student who asked "explain me with the formula" could not see the formula at all. The
board shows what a teacher would write:

    Given   side s = 7 m
    Formula P = 4 × s
    Step    P = 4 × 7 = 28 m

A short LLM call sets the problem up (the formula and each step as an arithmetic expression);
Python computes every result, so the board never shows wrong arithmetic. If the tutor's reply
holds the final answer back ("try plugging in 7 now"), the last result shows "?" instead.

The board also says which shape and values the problem uses, so the panel opens on *this*
problem (a square with s = 7) rather than a generic default.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any

from app.services.practice_check import _fmt, safe_eval

logger = logging.getLogger(__name__)

_ASKS_FOR_WORKING_RE = re.compile(
    r"\b(?:formula|equation|how\s+(?:do|did|to|can)|solve|solution|working|step|explain|"
    r"calculate|find|work\s+(?:it\s+)?out|don'?t\s+(?:get|understand)|couldn'?t|can'?t|not\s+able|"
    r"confus|stuck|show\s+me|why)\b",
    re.I,
)
_ANSWER_HAS_MATH_RE = re.compile(
    r"\b(?:formula|equals?|times|multipl|divid|plus|minus|subtract|add)\b|[=×÷+]|\d\s*[x*/-]\s*\d",
    re.I,
)

_SYSTEM = """You turn a maths tutor's answer into what a teacher would write on the board.
Read the recent conversation (to find the problem being solved), the student's message and the
tutor's reply. Reply with ONLY JSON:
{"title": "short name of the idea, e.g. Perimeter of a square",
 "given": [{"label": "side s", "value": "7 m"}],
 "formula": "P = 4 × s",
 "steps": [{"text": "Put s = 7 in the formula", "show": "P = 4 × 7", "expression": "4*7", "unit": "m"}],
 "reveal_answer": true,
 "shape": {"type": "square", "s": 7}}
Rules:
- Use the numbers of the problem actually being solved in the conversation.
- "expression" uses only numbers and + - * / ** ( ) sqrt(); do NOT compute it yourself.
- reveal_answer is false if the tutor's reply asks the student to finish the last step instead of stating the result.
- shape: one of square, rectangle, triangle, circle, cube, cuboid with its measures (s, length, width, height, r), or null.
- At most 4 steps. If there is no formula or calculation to show, reply {"title": ""}."""

_SHAPES = {"square", "rectangle", "triangle", "circle", "cube", "cuboid"}


def wants_worked_solution(query: str, answer: str, conversation_history: list[dict] | None) -> bool:
    """A formula/calculation is in play and the student is asking how, or the answer works one."""
    if not answer or not re.search(r"\d", answer + " " + _last_assistant(conversation_history)):
        return False
    return bool(_ASKS_FOR_WORKING_RE.search(query or "") or _ANSWER_HAS_MATH_RE.search(answer))


def _last_assistant(history: list[dict] | None) -> str:
    for turn in reversed(history or []):
        if (turn.get("role") or "") == "assistant":
            return str(turn.get("content") or "")
    return ""


def _parse(raw: str) -> dict:
    text = (raw or "").strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        data = json.loads(text[start : end + 1])
    except (ValueError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}


def _clip(v: Any, n: int) -> str:
    return re.sub(r"\s+", " ", str(v or "")).strip()[:n]


def normalize_worked_solution(data: dict) -> dict | None:
    """Validate the model's board and compute every step result in Python."""
    title = _clip(data.get("title"), 80)
    formula = _clip(data.get("formula"), 120)
    if not title or not formula:
        return None
    reveal = bool(data.get("reveal_answer", True))
    steps_in = [s for s in (data.get("steps") or []) if isinstance(s, dict)][:4]
    steps: list[dict[str, str]] = []
    for i, s in enumerate(steps_in):
        value = safe_eval(str(s.get("expression") or ""))
        unit = _clip(s.get("unit"), 12)
        last = i == len(steps_in) - 1
        if value is None:
            result = ""
        elif last and not reveal:
            result = "?"
        else:
            result = f"{_fmt(value)}{(' ' + unit) if unit and unit not in ('°',) else unit}"
        steps.append({"text": _clip(s.get("text"), 120), "show": _clip(s.get("show"), 120), "result": result})
    given = [
        {"label": _clip(g.get("label"), 40), "value": _clip(g.get("value"), 30)}
        for g in (data.get("given") or [])[:5]
        if isinstance(g, dict) and g.get("label")
    ]
    out: dict[str, Any] = {"title": title, "given": given, "formula": formula, "steps": steps, "revealAnswer": reveal}
    shape = data.get("shape")
    if isinstance(shape, dict) and str(shape.get("type") or "").lower() in _SHAPES:
        dims = {}
        for k in ("s", "length", "width", "height", "r"):
            v = shape.get(k)
            if isinstance(v, (int, float)) and 0 < float(v) <= 10000:
                dims[k] = float(v)
        out["shape"] = {"type": str(shape["type"]).lower(), **dims}
    return out


async def build_worked_solution(
    query: str, answer: str, conversation_history: list[dict] | None, *, timeout: float = 8.0
) -> dict | None:
    if not wants_worked_solution(query, answer, conversation_history):
        return None
    convo = "\n".join(
        f"{(t.get('role') or '').upper()}: {_clip(t.get('content'), 600)}"
        for t in (conversation_history or [])[-4:]
        if t.get("content")
    )
    user = f"RECENT CONVERSATION:\n{convo or '(none)'}\n\nSTUDENT: {query}\n\nTUTOR REPLY: {answer[:1500]}"
    from app.services.llm_client import complete

    raw = ""
    # One retry: under load the primary provider 429s and the fallback can return nothing.
    for attempt in (0, 1):
        try:
            raw = await complete(
                [{"role": "system", "content": _SYSTEM}, {"role": "user", "content": user}],
                feature="lesson",
                max_tokens=800,
                temperature=0,
                timeout=timeout,
            )
        except Exception as exc:
            logger.info("[WORKED] board failed: %s", exc)
            raw = ""
        if (raw or "").strip():
            break
        if attempt == 0:
            await asyncio.sleep(1.5)
    board = normalize_worked_solution(_parse(raw))
    if board is None:
        logger.info("[WORKED] no board from %r", (raw or "")[:2000])
    logger.info("[WORKED] %r -> %s", query[:60], (board or {}).get("title"))
    return board


def apply_worked_solution(lesson: dict | None, board: dict, *, class_level: str = "") -> dict | None:
    """Attach the board, and open the panel on the problem's own shape and numbers."""
    from app.services.math_lesson.visual_catalog import match_query_topic_visualization

    shape = board.get("shape") or {}
    topic_q = f"{board.get('title', '')} {shape.get('type', '')}".strip()
    asked = match_query_topic_visualization(topic_q, class_level) if topic_q else None
    asked_type = ((asked or {}).get("visualization") or {}).get("visualizationType")
    have_type = ((lesson or {}).get("visualization") or {}).get("visualizationType")
    # The student's follow-up ("explain with the formula") names no topic; the board's title
    # does ("Perimeter of a square"), so it decides the panel.
    if asked and asked_type and asked_type != have_type:
        lesson = asked
    if lesson is None:
        return None
    lesson = json.loads(json.dumps(lesson, default=str))
    viz = lesson.setdefault("visualization", {})
    if viz.get("visualizationType") == "shape-lab" and shape.get("type") in ("square", "rectangle", "triangle", "cuboid"):
        viz["interactiveObjects"] = [{"id": shape["type"], "type": shape["type"], "properties": {"lock": True}}]
    for slider in viz.get("sliders") or []:
        sid = str(slider.get("id") or "")
        if sid in shape:
            v = shape[sid]
            slider["default"] = v
            if float(slider.get("max") or 0) < v:
                slider["max"] = v * 2
    lesson["workedSolution"] = board
    return lesson


_NEW_PROBLEM_RE = re.compile(
    r"\b(?:give\s+me|another|new|next|more|one\s+more|ask\s+me|quiz\s+me|test\s+me)\b.{0,40}"
    r"\b(?:problems?|questions?|sums?|exercises?|one)\b|\bword\s+problem\b",
    re.I,
)


# "What is a cube exactly, please explain" wants the idea. Its explanation was replaced on screen
# by Formula / Given / Answer, so the student saw a calculation they never asked for.
_ASKS_FOR_IDEA_RE = re.compile(
    r"\bwhat\s+(?:exactly\s+)?(?:is|are|does|do)\b|\bwhat\b.{0,60}\b(?:is|are|means?)\b|"
    r"\b(?:meaning|define|definition|concepts?|connect\w*|relat(?:e|es|ed|ion|ionship)|differen(?:t|ce)|exactly)\b",
    re.I,
)
_ASKS_TO_CALCULATE_RE = re.compile(
    r"\b(?:formula|equation|solve|solution|working|steps?|calculate|find|work\s+(?:it\s+)?out)\b|"
    r"\d\s*(?:[x×*+/÷^=]|times\b|plus\b|minus\b|divided\b|squared\b|cubed\b|(?:cm|mm|km|m|kg|g)\b|(?:centi|milli|kilo)?met(?:er|re)s?\b)",
    re.I,
)


def wants_layout(query: str) -> bool:
    """Lay the answer out only when the student asked how to solve something — not when they
    asked for a new problem (laying that out dropped the problem statement itself)."""
    q = query or ""
    if _ASKS_FOR_IDEA_RE.search(q) and not _ASKS_TO_CALCULATE_RE.search(q):
        return False
    return bool(_ASKS_FOR_WORKING_RE.search(q)) and not _NEW_PROBLEM_RE.search(q)


_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_MATHY_RE = re.compile(r"\d|equals?|times|multipl|divid|plus|minus|=", re.I)


def display_text(answer: str, board: dict) -> str:
    """The transcript version of a spoken maths answer, laid out like a worked example.

    The voice speaks "Perimeter equals 4 times the side… 4 times 5 is 20", which is right for
    the ear but reads as a wall of words. On screen the student gets:

        No worries, let's use the formula.
        **Formula:** P = 4 × s
        **Given:** side s = 5 m
        **Step 1:** Put s = 5 in the formula → P = 4 × 5 = **20 m**
        **Answer:** The fencing needed is **20 m**.
        Simple, right?
    """
    sents = [s.strip() for s in _SENT_RE.split((answer or "").strip()) if s.strip()]
    if not sents or not board.get("formula"):
        return ""
    intro = []
    for s in sents:
        if _MATHY_RE.search(s):
            break
        intro.append(s)
    closing = sents[-1] if sents[-1].endswith("?") and sents[-1] not in intro else ""
    lines = [" ".join(intro)] if intro else []
    lines.append(f"**Formula:** {board['formula']}")
    given = board.get("given") or []
    if given:
        lines.append("**Given:** " + ", ".join(f"{g['label']} = {g['value']}" for g in given))
    steps = board.get("steps") or []
    for i, st in enumerate(steps, 1):
        work = st.get("show") or ""
        res = st.get("result") or ""
        if res == "?":
            work = f"{work} = **?** (your turn)"
        elif res:
            work = f"{work} = **{res}**"
        label = f"**Step {i}:** " if len(steps) > 1 else "**Working:** "
        lines.append(label + (f"{st['text']} → {work}" if st.get("text") and work else work or st.get("text", "")))
    final = next((s.get("result") for s in reversed(steps) if s.get("result")), "")
    if board.get("revealAnswer", True) and final and final != "?":
        num = re.match(r"-?\d+(?:\.\d+)?", final)
        said = ""
        if num:
            said = next(
                (s for s in reversed(sents) if re.search(rf"(?<![\d.]){re.escape(num.group(0))}(?![\d.])", s) and s != closing),
                "",
            )
        if said:
            said = re.sub(rf"(?<![\d.*]){re.escape(num.group(0))}(\s*(?:[a-zA-Z°²³]+)?)", lambda m: f"**{m.group(0).strip()}**", said, count=1)
            lines.append(f"**Answer:** {said}")
        else:
            lines.append(f"**Answer:** {final}")
    if closing:
        lines.append(closing)
    return "\n\n".join(lines)
