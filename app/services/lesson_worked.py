"""Worked problems laid out as Given / Find / Step 1, 2, 3 / Answer.

A lesson step keeps its example as one line ("If m=4, q=-9, 4(4) + 2(-9) = 16 - 18 = -2 (even)."),
and the tutor read it out as it was (live test 2026-12-23). One small AI call writes the steps; code
checks every number and sum in them. When the AI is not available, or its steps fail the check, the
line itself is split by code. The layout is dropped if the example later changes ("of").
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.services.lesson_scene import scene_subject
from app.services.lesson_scene_verify import _clean_num_text, _evals, _tol, arith_issues

logger = logging.getLogger(__name__)

# Raised when the rules change, so saved lessons get their steps written again on the next open.
WORKED_PASS = 1

_MAX_STEPS = 6
# "Multiply by 2", "move 1 place", "divide by 100": ordinary words of a method, not new facts.
_COMMON = {"1", "2", "10", "100"}
_NUM = re.compile(r"\d+(?:\.\d+)?")

_SYSTEM = """You lay out worked problems for {level} students, the way a good teacher writes them on the board.
For each problem below return:
- given: the facts we start with, each a short string ("m = 4", "Cost price = ₹1500"). Only facts from the problem or its explanation.
- find: what we must work out or show, in one short plain sentence, no question mark needed.
- steps: 2 to 5 short steps in order. Each does ONE thing: say it in a few plain words, then the working ("Multiply: 4m = 4 × 4 = 16"). Do not number them.
- answer: the final result in one short sentence, with the reason if the problem has one ("-2, which is even because it divides by 2").
Rules: use the problem's own numbers and method. Never invent a number, a name or a new problem. Every sum must be exactly right.
When you solve an equation, show the sum that gives each new number: "Add 48 to both sides: 12x = 3 + 48 = 51", then "Divide by 12: x = 51 / 12 = 17/4".
If the problem stops before the end, finish it. If it is only a fact or a list with nothing to work out, leave that problem out.
Plain text only: no markdown, no LaTeX.
Return JSON {{"worked": [{{"step": <step number>, "given": ["..."], "find": "...", "steps": ["..."], "answer": "..."}}]}}."""


def is_worked(step: dict, subject_name: str | None) -> bool:
    ex = step.get("example") or ""
    return (
        step.get("move") == "worked_example"
        and scene_subject(subject_name) is not None
        and bool(re.search(r"\d", ex))
    )


def _numbers(text: str) -> set[str]:
    t = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", text or "")
    return {(n.rstrip("0").rstrip(".") if "." in n else n) for n in _NUM.findall(t)}


def _checked_numbers(line: str) -> set[str]:
    """Numbers inside a sum on this line that code worked out and found right."""
    ok: set[str] = set()
    parts = [re.sub(r"[^\d.+\-×÷*/^²³√()\s%₹°]", "|", p).strip() for p in re.split(r"[=≈]", _clean_num_text(line).replace("−", "-"))]
    for a, b in zip(parts, parts[1:]):
        left, right = a.split("|")[-1].strip(" ."), re.split(r"\||\.\s", b)[0].strip(" .")
        lv, rv = _evals(left), _evals(right)
        if lv and rv and any(abs(float(x) - float(y)) <= max(_tol(right), 1e-6) for x in lv for y in rv):
            ok |= _numbers(left) | _numbers(right)
    return ok


def _line(v: Any, cap: int) -> str:
    s = re.sub(r"\s+", " ", str(v or "")).strip().replace("**", "").replace("`", "")
    s = re.sub(r"^(?:step\s*\d+|given|find|answer)\s*[:.)-]\s*", "", s, flags=re.I)
    return s if len(s) <= cap else ""


def check_worked(raw: Any, step: dict) -> tuple[dict | None, str]:
    """The AI's layout if every number and sum in it holds, else None and the reason."""
    if not isinstance(raw, dict):
        return None, "not readable"
    given = [g for g in (_line(x, 90) for x in raw.get("given") or []) if g]
    find = _line(raw.get("find"), 140)
    steps = [_line(x, 200) for x in raw.get("steps") or []]
    answer = _line(raw.get("answer"), 180)
    if not find or not answer or not 2 <= len(steps) <= _MAX_STEPS or not all(steps) or len(given) > 6:
        return None, "a part is missing or too long"
    if any("\\" in x or "$" in x for x in [*given, find, *steps, answer]):
        return None, "not plain text"
    example = step.get("example") or ""
    source = _numbers(" ".join((step.get("title") or "", step.get("explain") or "", example)))
    if extra := _numbers(" ".join([*given, find])) - source - _COMMON:
        return None, f"new numbers in given: {sorted(extra)}"
    for line in [*steps, answer]:
        if issues := arith_issues(line):
            return None, f"wrong sum: {issues[0].expr} = {issues[0].stated or '?'}"
    known = set(source)
    for line in steps:
        if extra := _numbers(line) - known - _COMMON - _checked_numbers(line):
            return None, f"number not worked out: {sorted(extra)}"
        known |= _numbers(line)
    if extra := _numbers(answer) - known - _checked_numbers(answer):
        return None, f"answer not worked out: {sorted(extra)}"
    # The result the lesson itself states must be the one we reach.
    results = _numbers(re.split(r"[=≈]", example)[-1]) if re.search(r"[=≈]", example) else set()
    if results and not results & _numbers(" ".join([*steps, answer])):
        return None, "does not reach the lesson's own result"
    return {"given": given, "find": find, "steps": steps, "answer": answer, "of": example}, ""


_ASSIGN = r"[A-Za-z][A-Za-z.]{0,14}\s*=\s*[₹-]?\s?\d[\d,.]*\d?\s?(?:%|cm|m|km|kg|g|°)?"
_GIVEN = re.compile(rf"^(?:If|When|For|Given|Let)?\s*({_ASSIGN}(?:\s*(?:,|and)\s*(?:{_ASSIGN}))*)\s*(?:,|:|\.(?=\s)|gives\b)\s*", re.I)


def split_example(example: str) -> dict | None:
    """The same layout from the line alone, only when its shape is clear: "If a=…, b=…, sum = … = …" or "Solve …. Then …."."""
    text = re.sub(r"\s+", " ", example or "").strip()
    given: list[str] = []
    m = _GIVEN.match(text)
    if m:
        given = [re.sub(r"\s*=\s*", " = ", g.strip()) for g in re.split(r",\s+|\s+and\s+|,(?=[A-Za-z])", m.group(1)) if g.strip()]
        text = text[m.end():].strip()
    sentences = [s.strip().rstrip(".") for s in re.split(r"(?<=[.!?])\s+(?=[^a-z\s])", text) if s.strip(" .")]
    find, answer = "", ""
    if len(sentences) == 1:
        note = re.search(r"\s*\(([a-z][^()]*)\)$", sentences[0])  # "= -2 (even)"
        body = sentences[0][: note.start()] if note else sentences[0]
        links = [p.strip() for p in body.split("=")]
        if len(links) < 3 or not all(links) or re.search(r"[A-Za-z]{3,}|,\s", body):
            return None
        steps = [f"{a} = {b}" for a, b in zip(links, links[1:])]
        answer = links[-1] + (f", which is {note.group(1)}" if note else "")
    else:
        if not sentences or not re.match(r"(?:Solve|Find)\s+\S", sentences[0], re.I):
            return None  # may be facts or two separate sums: left as one line
        find, sentences = sentences[0], sentences[1:]
        steps = sentences
    if not 2 <= len(steps) <= _MAX_STEPS or any(len(s) > 200 for s in steps):
        return None
    return {"given": given, "find": find, "steps": steps, "answer": answer, "of": example}


def needs_worked(plan: dict, subject_name: str | None) -> bool:
    return any(is_worked(st, subject_name) and (st.get("worked") or {}).get("of") != st.get("example") for st in plan.get("steps") or [])


def _parse(raw: str) -> list:
    text = re.sub(r"<think>[\s\S]*?</think>", "", raw or "")
    m = re.search(r"\{[\s\S]*\}", text)
    try:
        rows = json.loads(m.group(0)).get("worked") if m else None
    except (json.JSONDecodeError, AttributeError):
        return []
    return rows if isinstance(rows, list) else []


def add_worked(plan: dict, class_level: str, subject_name: str | None, complete) -> tuple[dict, list[str]]:
    """One call for all worked problems still without steps. Refused ones go back once with the reason."""
    steps = [dict(st) for st in plan.get("steps") or []]
    todo = {i: "" for i, st in enumerate(steps) if is_worked(st, subject_name) and (st.get("worked") or {}).get("of") != st.get("example")}
    notes: list[str] = []
    level = f"Class {class_level}" if class_level else "school"
    for attempt in range(2):
        if not todo:
            break
        view = [
            {"step": i + 1, "title": steps[i].get("title", ""), "explanation": steps[i].get("explain", ""),
             "problem": steps[i].get("example", ""), **({"refused_before": why} if why else {})}
            for i, why in todo.items()
        ]
        try:
            raw = complete(
                [{"role": "system", "content": _SYSTEM.format(level=level)},
                 {"role": "user", "content": json.dumps(view, ensure_ascii=False)}],
                feature="topic_lesson", max_tokens=3000, temperature=0.1,
            )
        except Exception as exc:  # noqa: BLE001 - provider down or out of quota: try again next open
            notes.append(f"worked pass failed: {type(exc).__name__}")
            break
        refused: dict[int, str] = {}
        rows: dict[int, list] = {}
        for row in _parse(raw):
            try:
                rows.setdefault(int(row.get("step")) - 1, []).append(row)
            except (TypeError, ValueError, AttributeError):
                continue
        for i, found in rows.items():
            if i not in todo:
                continue
            # "Park … Ages …" came back as three entries: keeping one would lose the other problems.
            worked, why = check_worked(found[0], steps[i]) if len(found) == 1 else (None, "give ONE entry for this step number, covering all of it")
            if worked:
                steps[i]["worked"] = worked
                notes.append(f"worked steps added to step {i + 1}")
            else:
                refused[i] = why
                notes.append(f"worked steps refused: {why} (step {i + 1})")
        todo = refused
    return {**plan, "steps": steps}, notes


def fit_worked(plan: dict, subject_name: str | None) -> dict:
    """A copy of the plan for the student: stale layouts dropped, missing ones split from the line by code."""
    out = []
    for st in plan.get("steps") or []:
        st = dict(st)
        worked = st.pop("worked", None)
        if is_worked(st, subject_name):
            if not worked or worked.get("of") != st.get("example"):
                worked = split_example(st.get("example") or "")
            if worked:
                st["worked"] = {k: worked[k] for k in ("given", "find", "steps", "answer")}
        out.append(st)
    return {**plan, "steps": out}
