"""The clear screen version of a maths lesson step: numbered steps, sums on their own line, small tables.

A step is written to be heard ("4 plus 4 is 8"), and on screen that became a wall of loose sentences
(student's screenshot 2027-01-01). One small AI call per few steps writes the board; code checks every
number and sum in it. It is made in the background, so opening a lesson never waits for it: until then,
or when a board fails the check, the student sees the old layout.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from typing import Any

from app.services.lesson_scene import scene_subject
from app.services.lesson_scene_verify import arith_issues
from app.services.lesson_worked import _COMMON, _checked_numbers, _numbers

logger = logging.getLogger(__name__)

# Raised when the rules change, so saved boards are written again on the next open.
BOARD_PASS = 1
_PER_CALL = 4

_SYSTEM = """You write on the board for a {level} student whose English is simple. The teacher says the explanation aloud; you show the SAME idea on the screen so that the student understands it at one look, the way a very clear maths answer is laid out. A student who only reads the board, with no sound, must be able to follow it.

For each step return "board": text with real line breaks, in this order:
1. Two or three short sentences (at most 14 words each) that set the scene: what we have, what happens, what we want to know. Put in every fact that the question needs, such as the rule of a puzzle.
2. One or two worked cases. A case starts with a bold label on its own line, such as **Cube with side 2 cm**, then numbered lines "1. ...", "2. ...". Each numbered line is a few plain words, a colon, then ONE sum: "1. Blocks in one layer: 2 × 2 = 4".
3. When there are three or more cases of the same kind, use one small table instead of repeating cases: lines like "| Side | Sum | Blocks |" with a row "|---|---|---|" under the heading. At most 4 columns and 6 rows, a few words or one sum in a box.
4. **Why:** one short sentence with the reason it works, in everyday words.
5. Last line: **Rule:** and the rule in one short sentence, with the formula if there is one.

Rules:
- Use only the numbers, cases and facts of the explanation and example. Never a new case. Every sum is complete and exactly right, written with signs: 9 × 3 = 27, 3³ = 27, √16 = 4. Never "times", "plus" or "squared" in words.
- Every result must come from a sum you show.
- At most 120 words in all. Whole, friendly sentences in parts 1 and 4, never notes like "Count: 4 (odd)" without saying of what. No long sentences. Say a unit's meaning once if the step uses one: "cm (centimetre, a small length on your ruler)".
- "question" is asked right after. Never show its answer or work it out.
- Plain text, **bold** labels, numbered lines and tables only. No headings with #, no LaTeX, no dollar signs, no emojis.
Return ONLY JSON: {{"boards": [{{"step": <step number>, "board": "..."}}]}}"""

_EQUATION = re.compile(r"\d[^=\n]*=\s*[-−]?\d")


def _of(step: dict) -> str:
    return hashlib.sha1(f"{BOARD_PASS}|{step.get('explain')}|{step.get('example')}".encode("utf-8")).hexdigest()[:12]


def _wants(step: dict) -> bool:
    return len(re.findall(r"\d", f"{step.get('explain')} {step.get('example')}")) >= 3


def check_board(text: Any, step: dict) -> tuple[str, str]:
    """(board, "") when its layout, numbers and sums hold, else ("", reason)."""
    board = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+\n", "\n", str(text or "").replace("\\n", "\n"))).strip()
    if not 40 <= len(board) <= 1100 or len(board.split()) > 190:
        return "", "too short or too long"
    if re.search(r"[\\$`#]", board):
        return "", "only plain text, bold, numbered lines and tables"
    lines = [ln for ln in board.splitlines() if ln.strip()]
    if not any(re.match(r"\s*(\d+\.\s|\|)", ln) or _EQUATION.search(ln) for ln in lines):
        return "", "no numbered lines, sums or table"
    said = " ".join(str(step.get(k) or "") for k in ("title", "explain", "example"))
    known = _numbers(said) | _numbers((step.get("check") or {}).get("question") or "") | _COMMON | {"3"}  # "multiply it 3 times"
    for ln in lines:
        ln = re.sub(r"^\s*\d+\.\s+", "", ln)
        for part in [c for c in ln.split("|") if c.strip()]:
            if issues := arith_issues(part):
                return "", f"wrong sum: {issues[0].expr} = {issues[0].stated or '?'}"
        # The superscript signs are numbers too: 2³ must not hide a wrong power.
        extra = _numbers(ln) - known - _checked_numbers(ln)
        if extra:
            return "", f"numbers that are not in the lesson or worked out: {sorted(extra)}. Show the full sum beside each (5³ = 125), or leave it out"
        known |= _numbers(ln)
    check = step.get("check") or {}
    answer = _numbers(check.get("answer") or "") - _numbers(said) - _numbers(check.get("question") or "") - _COMMON
    if answer & _numbers(board):
        return "", "it gives away the answer to the question"
    # "Is 64 a perfect cube?" right under a worked 4 x 4 x 4 = 64 asks for nothing.
    asked = re.match(r"\s*is (\d{2,})\b", check.get("question") or "", re.I)
    if asked and re.search(rf"(?<!\d){asked[1]}(?!\d)", board):
        return "", f"it works out {asked[1]}, the number the question asks about: work out a different number the lesson uses"
    return board, ""


def missing(plan: dict, subject_name: str | None) -> list[int]:
    if scene_subject(subject_name) != "math":
        return []
    return [i for i, st in enumerate(plan.get("steps") or []) if _wants(st) and (st.get("board") or {}).get("of") != _of(st)]


def _parse(raw: str) -> list:
    m = re.search(r"\{[\s\S]*\}", re.sub(r"<think>[\s\S]*?</think>", "", raw or ""))
    try:
        rows = json.loads(m.group(0), strict=False).get("boards") if m else None
    except (json.JSONDecodeError, AttributeError):
        return []
    return rows if isinstance(rows, list) else []


def write_boards(plan: dict, class_level: str, subject_name: str | None, complete) -> tuple[dict[int, dict], list[str]]:
    """{step index: {"text", "of"}}. Refused boards go back once with the reason; after that the step keeps none."""
    steps, done, notes = plan.get("steps") or [], {}, []
    todo = {i: "" for i in missing(plan, subject_name)}
    level = f"Class {class_level}".replace("CLASS_", "") if class_level else "school"
    for attempt in range(3):
        refused: dict[int, str] = {}
        ids = list(todo)
        for at in range(0, len(ids), _PER_CALL):
            part = ids[at : at + _PER_CALL]
            view = [
                {"step": i + 1, "title": steps[i].get("title"), "explanation": steps[i].get("explain"), "example": steps[i].get("example"),
                 "question": (steps[i].get("check") or {}).get("question"), **({"refused_before": todo[i]} if todo[i] else {})}
                for i in part
            ]
            try:
                raw = complete(
                    [{"role": "system", "content": _SYSTEM.format(level=level)}, {"role": "user", "content": json.dumps(view, ensure_ascii=False)}],
                    feature="topic_lesson", max_tokens=3000, temperature=0.1,
                )
            except Exception as exc:  # noqa: BLE001 - provider down or out of quota: the next open tries again
                notes.append(f"board call failed: {type(exc).__name__}")
                continue
            for row in _parse(raw):
                try:
                    i = int(row.get("step")) - 1
                except (TypeError, ValueError, AttributeError):
                    continue
                if i not in part:
                    continue
                board, why = check_board(row.get("board"), steps[i])
                if why.startswith("it works out") and attempt == 2:
                    board = str(row.get("board")).strip()  # right, only easy: clearer than no board at all
                if board:
                    done[i] = {"text": board, "of": _of(steps[i])}
                else:
                    refused[i] = why
                    notes.append(f"board refused: {why} (step {i + 1})")
        todo = {i: w for i, w in refused.items() if i not in done}
        if not todo:
            break
    for i in todo:
        done[i] = {"text": "", "of": _of(steps[i])}  # tried enough: do not ask again at every opening
    return done, notes


def fit_boards(plan: dict) -> dict:
    """A copy for the student: each step's board as plain text, stale ones dropped."""
    out = []
    for st in plan.get("steps") or []:
        st = dict(st)
        board = st.pop("board", None) or {}
        if board.get("text") and board.get("of") == _of(st):
            st["board"] = board["text"]
        out.append(st)
    return {**plan, "steps": out}
