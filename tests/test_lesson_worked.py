"""Worked problems as Given / Find / Steps / Answer (live voice test 2026-12-23), and open questions."""

import json

import pytest

import app.services.topic_lesson as tl
from app.services.lesson_worked import add_worked, check_worked, fit_worked, split_example
from app.services.open_ask import grade_open_ask, is_open_ask

EXAMPLE = "If m=4, q=-9, 4(4) + 2(-9) = 16 - 18 = -2 (even)."
STEP = {"title": "Breaking Even", "move": "worked_example", "explain": "4m + 2q is always even.", "example": EXAMPLE,
        "check": {"question": "Is 6x + 4 always even?", "answer": "Yes"}}
GOOD = {"step": 1, "given": ["m = 4", "q = -9"], "find": "Is 4m + 2q even",
        "steps": ["Multiply: 4m = 4 × 4 = 16", "Multiply: 2q = 2 × (-9) = -18", "Add: 16 + (-18) = -2"],
        "answer": "-2, which is even because it divides by 2"}


def test_good_layout_is_kept():
    worked, why = check_worked(GOOD, STEP)
    assert worked and worked["steps"] == GOOD["steps"], why


@pytest.mark.parametrize("change", [
    {"steps": ["Multiply: 4 × 4 = 18", "Add: 18 + (-18) = -2"]},  # wrong sum
    {"given": ["m = 5", "q = -9"]},  # a number the lesson never gave
    {"steps": ["Take 37 from it", "Add: 16 + (-18) = -2"]},  # number from nowhere
    {"answer": "The answer is 14"},
    {"steps": ["Add: 16 + (-18) = -2"]},  # one step is not a layout
    {"steps": ["Multiply: 4 × 4 = 16", "$\\frac{1}{2}$"]},
])
def test_wrong_layout_is_refused(change):
    assert check_worked({**GOOD, **change}, STEP)[0] is None


def test_line_is_split_by_code_when_there_is_no_ai():
    w = split_example(EXAMPLE)
    assert w["given"] == ["m = 4", "q = -9"]
    assert w["steps"] == ["4(4) + 2(-9) = 16 - 18", "16 - 18 = -2"]
    assert w["answer"] == "-2, which is even"
    for line in ("12 × 8 = 96.", "169 = 13². So, √169 = 13.", "Ex 13: A=1102.50. Ex 14: A=13891.50.",
                 "484 = (2 × 2) × (11 × 11), so √484 = 2 × 11 = 22."):
        assert split_example(line) is None, line


def test_refused_layout_goes_back_once_with_the_reason():
    seen = []

    def fake(messages, **kw):
        seen.append(messages[1]["content"])
        bad = {**GOOD, "steps": ["4 × 4 = 18", "18 - 18 = -2"]}
        return json.dumps({"worked": [bad if len(seen) == 1 else GOOD]})

    plan, notes = add_worked({"steps": [STEP]}, "8", "Mathematics", fake)
    assert plan["steps"][0]["worked"]["steps"] == GOOD["steps"], notes
    assert len(seen) == 2 and "wrong sum" in seen[1]


def test_student_never_gets_steps_of_an_older_example():
    worked, _ = check_worked(GOOD, STEP)
    fresh = fit_worked({"steps": [{**STEP, "worked": worked}]}, "Mathematics")["steps"][0]
    assert fresh["worked"]["steps"] == GOOD["steps"] and "of" not in fresh["worked"]
    stale = fit_worked({"steps": [{**STEP, "example": "12 × 8 = 96.", "worked": worked}]}, "Mathematics")["steps"][0]
    assert "worked" not in stale
    assert "worked" not in fit_worked({"steps": [STEP]}, "English")["steps"][0]


def _saved(monkeypatch):
    monkeypatch.setattr(tl, "_load", lambda key: store.get(key))
    monkeypatch.setattr(tl, "_save", lambda key, data: store.__setitem__(key, data))
    key = tl._plan_key("u1", "T", "src")
    store = {key: {"plan": {"steps": [dict(STEP)]}, "warnings": [], "polished": True, "deepened": True, "scene_pass": tl.SCENE_PASS}}
    return store, key


ARGS = dict(upload_id="u1", topic_title="T", chapter_name="c", subject_name="Mathematics", class_level="8", figure_keys=set())


def test_saved_lesson_gets_steps_once(monkeypatch):
    store, key = _saved(monkeypatch)
    calls = []

    def fake(*a, **k):
        calls.append(1)
        return json.dumps({"worked": [GOOD]})

    plan, _ = tl.plan_topic("src", **ARGS, complete=fake)
    assert plan["steps"][0]["worked"] and store[key]["worked_pass"]
    tl.plan_topic("src", **ARGS, complete=fake)
    assert len(calls) == 1


def test_busy_ai_keeps_the_lesson_and_tries_again_later(monkeypatch):
    store, key = _saved(monkeypatch)

    def down(*a, **k):
        raise RuntimeError("429")

    plan, _ = tl.plan_topic("src", **ARGS, complete=down)
    assert plan and "worked_pass" not in store[key]


Q = "Write one expression using 1, 2, 3, 4 with a minus sign."


@pytest.mark.parametrize("answer,grade", [
    ("1, - 2, - 3, 4", "CORRECT"), ("- 1, - 2, - 3, - 4.", "CORRECT"), ("1 - 2 - 3 + 4", "CORRECT"),
    ("1 minus 2 plus 3 plus 4", "CORRECT"), ("1 + 2 - 3 + 4", "CORRECT"), ("1 + 2 + 3 + 4", "INCORRECT"),
    ("1 - 2", None), ("1 2 3 4", None), ("I don't know", None),
])
def test_open_question(answer, grade):
    assert grade_open_ask(Q, answer) == grade


def test_ordinary_questions_are_not_open():
    for q in ("Write an expression for 5 more than x.", "What is 3 + 4?", "Find a number which when added to 5 gives 12."):
        assert not is_open_ask(q), q
    assert grade_open_ask("Write an expression using 4 and 5 that equals 20.", "4 + 5") is None
