"""Makes each lesson step understandable the first time it is heard.

The planner writes steps as short summaries that must fit every fact in: "Person 2 toggles every 2nd
locker… We need to find which lockers stay open" and then "What does Person 2 do to the lockers?".
A student who has not met the idea cannot picture it, and the question does not test whether they did
(live chat 2026-12-29). Here a small AI call rewrites a few steps at a time: the situation first, one
worked case followed from start to end, the reason, then one question about the main idea with a full
answer. Code checks the facts, numbers and sums; a second AI read looks for anything false. A step
that fails goes back once with the reason, and after that keeps its old wording.
"""

from __future__ import annotations

import json
import logging
import re
from copy import deepcopy
from typing import Any

from app.services.lesson_scene import scene_subject
from app.services.lesson_worked import is_worked

logger = logging.getLogger(__name__)

# Raised when the rules change, so saved lessons are rewritten once more.
CLARITY_PASS = 1

_BATCH = 3
_TRIES = 3
_SOURCE_CHARS = 5000

_WRITE = """You are a patient teacher rewriting lesson steps for an average {level} student whose English is simple. The current steps are too short and packed: the student hears facts but cannot picture what happens or why. Rewrite each step so a student who has never met the idea understands it the FIRST time.

For each step return:
- explain (70-120 words): teach the ONE main idea of this step, in this order: (1) the situation or question, in plain words; (2) what happens or what it means, one small thing per sentence, with who does it and to what; (3) WHY it is so. Explain a new word in its own short sentence BEFORE you use it. Every "it", "this" and "they" must be clear. Join sentences with "so", "because", "but", "then" so the reasoning can be followed; do not write a list of facts.
- walk (30-90 words): follow ONE small, concrete case from start to end, showing what changes at each point and what we end up with. Maths: real small numbers, every line worked. Science: one thing the student can picture. Stories, poems, history, civics, geography: one moment, person or place from the text and what it shows. It must add something, never repeat a case explain already followed.
- reteach (40-70 words): the same idea for a student who got it wrong, using the REAL thing in the lesson, not a comparison: take the smallest or most familiar case and go through it slowly, one change or one reason at a time, then say the idea again in one sentence.
- mistake: the most likely wrong idea and the right one, starting with "Don't" or "Remember"; "" if there is none.
- question: ONE clear question on the main idea of explain that shows whether the student understood. Best is a new small case of the same idea that asks for the result and the reason ("After Persons 1 and 2 have finished, is locker 4 open or closed, and why?"). It must have one definite answer that the lesson makes clear. Not yes/no. Never vague ("What does X do?"): say exactly what is asked.
- answer: the right answer as a full, clear sentence of at most 25 words, that makes sense on its own: the result, then the reason. Do not write only a fragment.
- easier_question, easier_answer: a smaller question on the same idea for a second try.

Rules:
- Short sentences (at most about 15 words), everyday words, said to the student ("you"). No markdown, no lists, no emojis.
- Keep every fact, name, date, number, rule and formula of the current step. If the step holds several facts, connect them to the main idea.
- Use the TEXTBOOK. Never add a name, date, place or event it does not have. {numbers}
- Always say how things START before you say what changes, and keep the same start in explain, walk and reteach. Do not invent comparisons ("it is like shaking hands", "imagine a row of chairs"): they confuse more than they help.
- If a line in the current step is wrong, correct it from the textbook.
- If a step has "keep_example", explain must lead into that worked problem; return walk as "".
- If a step has "picture", the student sees it beside your words: use exactly the numbers it "draws" for the main case in explain or walk.
- If a step has "refused_before", fix exactly that.
Return JSON only: {{"steps":[{{"id":N,"explain":"...","walk":"...","reteach":"...","mistake":"...","question":"...","answer":"...","easier_question":"...","easier_answer":"..."}}]}}"""

_OWN_NUMBERS = "You may choose small numbers of your own for a case, but every result must be exactly right: work it out before you write it."
_BOOK_NUMBERS = "Never make up a person or an amount as if it were real. If a small count helps in walk or reteach, start that field with \"Imagine\"."

_CHECK = """You check lesson lines for a {level} class. Students will believe every word, so one false line does harm. Most lines are right; some are wrong.
Each step comes as numbered lines. Judge EVERY line on its own by working it out again from the rules in the TEXTBOOK:
- who changes what, and in which direction (is A a factor of B, or B of A?);
- what state things start in, then each change in turn, then the final state (count them: a door that starts open and flips 4 times ends OPEN);
- every number, name, cause and date. The TEXTBOOK may be shortened ("…"): a detail it does not show is not wrong, only one that goes against it. A case that says "Imagine" or "Suppose" may use its own numbers.
Lines that compare the idea with something else must give the same result as the real idea. Lines of one step must not disagree. An example must really show what the line before it says. The answer must be right and complete for its question, and the ONLY right one ("Which locker is touched twice?" has many): report a question with several right answers. The lesson must make it answerable.
Do not report style, simplification or missing detail.
Return JSON only: {{"steps":[{{"id":N,"wrong":[{{"line":N,"why":"what is false and the right fact, in one sentence"}}]}}]}}, one entry for every step, with an empty list when every line is right."""


def needs_clarity(plan: dict) -> bool:
    return any(not st.get("clear") for st in plan.get("steps") or [])


def _json(raw: str) -> Any:
    m = re.search(r"\{[\s\S]*\}", re.sub(r"<think>[\s\S]*?</think>", "", raw or ""))
    try:
        return json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        return None


def relevant_source(source: str, steps: list[dict], cap: int = _SOURCE_CHARS) -> str:
    """The parts of the topic text these steps are about, in book order, within the size limit."""
    if len(source) <= cap:
        return source
    from app.services.topic_lesson import _content_words

    want = set().union(*(_content_words(" ".join((s.get("title", ""), s.get("explain", ""), s.get("example", "")))) for s in steps))
    parts = [source[i:i + 700] for i in range(0, len(source), 700)]
    ranked = sorted(range(len(parts)), key=lambda i: -len(want & _content_words(parts[i])))
    keep = sorted(ranked[: cap // 700])
    return "\n…\n".join(parts[i] for i in keep)


def _numbered(step: dict) -> list[str]:
    """The step as numbered lines: judged one by one, a false line is not lost among true ones."""
    out: list[str] = []
    for field in ("explain", "example", "reteach", "misconception"):
        for line in re.split(r"(?<=[.!?])\s+", step.get(field) or ""):
            if line:
                out.append(f"{len(out) + 1}. [{field}] {line}")
    check = step["check"]
    for q in (check, check.get("easier") or {}):
        if q.get("question"):
            out.append(f"{len(out) + 1}. [question] {q['question']} [answer] {q['answer']}")
    return out


def _quoted(lines: list[str], wrong: dict) -> str:
    n = str(wrong.get("line") or "")
    line = lines[int(n) - 1] if n.isdigit() and 0 < int(n) <= len(lines) else ""
    return f'WRONG LINE: "{line}" BECAUSE: {wrong["why"]}'


def _line(v: Any, cap: int) -> str:
    s = re.sub(r"\s+", " ", str(v or "")).strip().replace("**", "").replace("`", "")
    return s if len(s) <= cap else ""


def apply_row(step: dict, row: dict, source: str, *, maths: bool, worked: bool) -> tuple[dict | None, str]:
    """The step with the new wording, or None and what is wrong with it."""
    from app.services.lesson_scene_verify import arith_issues, thinking_aloud
    from app.services.topic_lesson import _content_words, _norm_text, _numbers, unsupported_names

    new = {k: _line(row.get(k), cap) for k, cap in (
        ("explain", 1100), ("walk", 800), ("reteach", 650), ("mistake", 300),
        ("question", 260), ("answer", 240), ("easier_question", 260), ("easier_answer", 240))}
    if worked:
        new["walk"] = ""
    for k in ("explain", "reteach", "question", "answer") + (() if worked else ("walk",)):
        if not new[k]:
            return None, f"{k} is missing or too long"
    words = len(new["explain"].split())
    if not 45 <= words <= 170:
        return None, f"explain has {words} words; write 70 to 120"
    longest = max(len(x.split()) for x in re.split(r"(?<=[.!?])\s+", new["explain"]))
    if longest > 28:
        return None, f"explain has a sentence of {longest} words; split it"
    for k, text in list(new.items()):
        # Sent back, not patched: one wrong number usually means the lines after it are wrong too.
        if bad := arith_issues(text):
            return None, f"wrong sum in {k}: {bad[0].expr} is not {bad[0].stated}"
        if thinking_aloud(text):
            return None, f"{k} contains your own thinking; give only the final wording"
        if "\\" in text or "$" in text and "$" not in source:
            return None, f"{k} is not plain text"
    before = " ".join((step.get("explain", ""), step.get("example", ""), step.get("reteach", ""), step.get("title", "")))
    known = _norm_text(source + " " + before)
    # "Persons 1 and 2" when the book says "Person 1" is not a new name.
    known += " " + " ".join({w + "s" for w in re.findall(r"[a-z]{3,}", known)})
    everything = " ".join(new.values())
    if names := unsupported_names(everything, known):
        return None, f"not in the textbook: {names[:3]}"
    # "Imagine a village of 100 people" is openly a made-up case; anywhere else a new number is a claim.
    claims = " ".join(v for k, v in new.items() if not (k in ("walk", "reteach") and re.match(r"(?i)(?:imagine|suppose)\b", v)))
    if not maths and (extra := {n for n in _numbers(claims) - _numbers(known) if len(n) > 1}):
        return None, f"numbers not in the textbook: {sorted(extra)[:4]}"
    old = _content_words(step.get("explain", ""))
    taught = " ".join((new["explain"], new["walk"], step.get("example", "") if worked else ""))
    if old and len(old & _content_words(taught)) / len(old) < 0.5:
        return None, "facts of the current step were left out"
    # 1-digit numbers are mostly small examples; years, amounts and sizes are facts.
    facts = {n for n in _numbers(step.get("explain", "")) if len(n) > 1}
    lost = facts - _numbers(taught)
    if len(lost) > (max(2, len(facts) // 2) if maths else max(1, len(facts) // 3)):
        return None, f"numbers of the current step were left out: {sorted(lost)[:6]}"
    if re.match(r"(?i)(?:is|are|was|were|do|does|did|can|will|has|have)\b", new["question"]) and not re.search(r"(?i)\b(why|how|which|what|show|explain|give|prove)\b", new["question"]):
        return None, "the question can be answered with yes or no"
    out = deepcopy(step)
    out.update(explain=new["explain"], reteach=new["reteach"], misconception=new["mistake"], connect="", clear=True)
    if not worked:
        out["example"] = new["walk"]
    out["check"] = {"type": (step.get("check") or {}).get("type") or "understand", "question": new["question"], "answer": new["answer"]}
    if new["easier_question"] and new["easier_answer"]:
        out["check"]["easier"] = {"question": new["easier_question"], "answer": new["easier_answer"]}
    return out, ""


def _picture_trouble(old: dict, new: dict, class_level: str) -> str:
    """Why the step's picture no longer fits the new words ("" when it does)."""
    if not old.get("scene"):
        return ""
    from app.services.lesson_scene_verify import verify_plan

    trial, notes = verify_plan({"steps": [deepcopy(new)]}, class_level)
    if trial["steps"][0].get("scene"):
        return ""
    return "the words no longer match the picture: " + "; ".join(notes)[:200]


def _view(i: int, step: dict, worked: bool, why: str) -> dict:
    chk = step.get("check") or {}
    view = {"id": i + 1, "title": step.get("title", ""), "explain": step.get("explain", ""), "example": step.get("example", ""),
            "key_points": step.get("key_points") or [], "words": step.get("key_terms") or [],
            "question": chk.get("question", ""), "answer": chk.get("answer", "")}
    if worked:
        view["keep_example"] = True
    scene = step.get("scene") or {}
    if scene:
        view["picture"] = {"title": scene.get("title", ""), "shows": [str(x)[:120] for x in (scene.get("steps") or [])[:4]],
                           "draws": json.dumps(scene.get("params") or {}, ensure_ascii=False)[:300]}
    if why:
        view["refused_before"] = why
    return view


def _ask(system: str, payload: str, complete, max_tokens: int, review: bool = False) -> Any:
    from app.config import ANSWER_MODE

    # The chat model writes the simpler sentences; the larger one (feature "lesson_clarity") reasons
    # and finds the mistakes. Checking its own work, the chat model missed 3 of 4 (2026-12-29).
    token = ANSWER_MODE.set("reason") if review else None
    try:
        return _json(complete(
            [{"role": "system", "content": system}, {"role": "user", "content": payload}],
            feature="lesson_clarity" if review else "topic_lesson", max_tokens=max_tokens, temperature=0.2,
        ))
    finally:
        if token is not None:
            ANSWER_MODE.reset(token)


def clarify_plan(plan: dict, source: str, class_level: str, subject_name: str | None, complete) -> tuple[dict, list[str]]:
    """Rewrite every step not yet marked clear. Notes start "clarity failed" when the AI could not
    run, so the rest is tried again on the next open."""
    from app.services.topic_lesson import _level

    steps = list(plan.get("steps") or [])
    notes: list[str] = []
    level = _level(class_level)
    maths = scene_subject(subject_name) == "math"
    write = _WRITE.format(level=level, numbers=_OWN_NUMBERS if maths else _BOOK_NUMBERS)
    titles = [f"{i + 1}. {s.get('title', '')}" for i, s in enumerate(steps)]
    todo = [i for i, st in enumerate(steps) if not st.get("clear") and not st.get("clear_tried")]
    for at in range(0, len(todo), _BATCH):
        batch = {i: "" for i in todo[at:at + _BATCH]}
        text = relevant_source(source, [steps[i] for i in batch])
        for attempt in range(_TRIES):
            view = [_view(i, steps[i], is_worked(steps[i], subject_name), why) for i, why in batch.items()]
            payload = f"SUBJECT: {subject_name}\nALL STEPS OF THE LESSON: {'; '.join(titles)}\n\nTEXTBOOK:\n{text}\n\nREWRITE THESE STEPS:\n{json.dumps(view, ensure_ascii=False)}"
            try:
                data = _ask(write, payload, complete, 4000)
                rows = {}
                for r in (data or {}).get("steps") or [] if isinstance(data, dict) else []:
                    if isinstance(r, dict) and str(r.get("id", "")).isdigit():
                        rows[int(r["id"]) - 1] = r
                good: dict[int, dict] = {}
                refused: dict[int, str] = {}
                for i in batch:
                    new, why = apply_row(steps[i], rows[i], source, maths=maths, worked=is_worked(steps[i], subject_name)) if i in rows else (None, "no reply for this step")
                    if new and not why:
                        why = _picture_trouble(steps[i], new, class_level)
                        if why and not is_worked(steps[i], subject_name) and steps[i].get("example"):
                            # The picture draws the old example: with that line kept in, it fits again.
                            both = {**new, "example": f"{steps[i]['example'].rstrip()} {new['example']}"}
                            if not _picture_trouble(steps[i], both, class_level):
                                new, why = both, ""
                    if why:
                        refused[i] = why
                    else:
                        good[i] = new
                if good:
                    check = [{"id": i + 1, "lines": _numbered(g)} for i, g in good.items()]
                    found = _ask(_CHECK.format(level=level), f"SUBJECT: {subject_name}\n\nTEXTBOOK:\n{text}\n\nSTEPS:\n{json.dumps(check, ensure_ascii=False)}", complete, 6000, review=True)
                    said = {int(p["id"]) - 1: p for p in (found.get("steps") if isinstance(found, dict) else None) or []
                            if isinstance(p, dict) and str(p.get("id", "")).isdigit()}
                    for i in list(good):
                        if i not in said:  # not checked = not shown
                            refused[i] = "could not be checked"
                            good.pop(i)
                        elif wrong := [w for w in said[i].get("wrong") or [] if isinstance(w, dict) and w.get("why")]:
                            lines = _numbered(good.pop(i))
                            refused[i] = " ".join(_quoted(lines, w) for w in wrong[:4])[:700]
            except Exception as exc:  # noqa: BLE001 - AI down or out of quota: the old wording still teaches
                notes.append(f"clarity failed: {type(exc).__name__}: {str(exc)[:80]}")
                return {**plan, "steps": steps}, notes
            for i, g in good.items():
                steps[i] = g
                notes.append(f"clearer step {i + 1}")
            for i, why in refused.items():
                notes.append(f"clearer wording refused: {why} (step {i + 1})")
            batch = refused
            if not batch:
                break
        for i in batch:
            steps[i] = {**steps[i], "clear_tried": True}
    return {**plan, "steps": steps}, notes


def clarity_failed(notes: list[str]) -> bool:
    return any(n.startswith("clarity failed") for n in notes)
