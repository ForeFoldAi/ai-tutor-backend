"""Steps rewritten to be understood the first time, and answers checked against what was taught."""

import json

import pytest

import app.services.lesson_clarity as lc
import app.services.topic_lesson as tl

SOURCE = (
    "Queen Ratnamanjuri left a puzzle. There are 100 lockers and all of them are closed. Person 1 opens every locker. "
    "Person 2 toggles every 2nd locker. Person 3 toggles every 3rd locker. Which lockers stay open?"
)
STEP = {
    "title": "The Locker Puzzle", "move": "case_compare", "pages": [1], "figures": [],
    "explain": "Queen Ratnamanjuri left a puzzle. There are 100 lockers. Person 1 opens every locker. Person 2 toggles every 2nd locker.",
    "example": "Person 2 closes locker 2, 4, 6.", "connect": "Like a game.", "key_points": ["Toggle means change."],
    "key_terms": [], "misconception": "", "reteach": "Doors.",
    "check": {"type": "recall", "question": "What does Person 2 do to the lockers?", "answer": "Toggles every 2nd locker."},
}
ROW = {
    "id": 1,
    "explain": "Queen Ratnamanjuri left a puzzle about 100 lockers. At the start, every locker is closed. Person 1 goes first and opens "
               "every locker. Then Person 2 toggles every 2nd locker. To toggle means to change it, so an open locker is closed and a "
               "closed locker is opened. Person 2 finds lockers 2, 4 and 6 open, so they get closed.",
    "walk": "Follow locker 4. It starts closed. Person 1 opens it. Person 2 closes it. So after two people it is closed.",
    "reteach": "Look at locker 2 only. It starts closed. Person 1 opens it. Person 2 closes it. It was changed two times.",
    "mistake": "Don't think Person 2 opens lockers here. They were open, so Person 2 closes them.",
    "question": "After Persons 1 and 2 have finished, is locker 4 open or closed, and why?",
    "answer": "Closed, because Person 1 opened it and then Person 2 closed it.",
    "easier_question": "What does Person 1 do to every locker?", "easier_answer": "Person 1 opens every locker.",
}


def ai(writes, reviews):
    writes, reviews, seen = iter(writes), iter(reviews), []

    def complete(messages, *, feature, **_kw):
        seen.append((feature, messages[-1]["content"]))
        out = next(reviews if feature == "lesson_clarity" else writes)
        if isinstance(out, Exception):
            raise out
        return json.dumps(out)

    return complete, seen


OK = {"steps": [{"id": 1, "wrong": []}]}


def run(writes, reviews, step=STEP, subject="Mathematics"):
    complete, seen = ai(writes, reviews)
    plan, notes = lc.clarify_plan({"steps": [step]}, SOURCE, "CLASS_8", subject, complete)
    return plan["steps"][0], notes, seen


def test_step_gets_a_worked_case_and_a_question_with_a_full_answer():
    step, notes, _ = run([{"steps": [ROW]}], [OK])
    assert step["clear"] and step["example"] == ROW["walk"] and step["connect"] == ""
    assert step["check"]["question"] == ROW["question"] and step["check"]["easier"]["answer"] == ROW["easier_answer"]
    assert step["key_points"] == STEP["key_points"] and not lc.clarity_failed(notes)


def test_a_false_line_goes_back_with_the_reason_and_is_never_kept():
    bad = {**ROW, "walk": "Follow locker 4. It starts closed. Person 1 opens it. Person 2 closes it. So it ends open."}
    wrong = {"steps": [{"id": 1, "wrong": [{"line": 7, "why": "It ends closed."}]}]}
    step, _, seen = run([{"steps": [bad]}, {"steps": [ROW]}], [wrong, OK])
    assert step["example"] == ROW["walk"]
    assert "It ends closed." in seen[2][1]
    # Never put right: the old wording stays.
    step, notes, _ = run([{"steps": [bad]}] * 3, [wrong] * 3)
    assert step["explain"] == STEP["explain"] and "clear" not in step and not lc.clarity_failed(notes)


@pytest.mark.parametrize("change,why", [
    ({"walk": "Then Ramesh Kumar opens it."}, "not in the textbook"),
    ({"walk": "We get 3 x 4 = 15 here."}, "wrong sum"),
    ({"question": "Is locker 4 closed?"}, "yes or no"),
    ({"answer": ""}, "answer is missing"),
    ({"explain": "Person 2 closes lockers."}, "words"),
])
def test_code_refuses_bad_wording(change, why):
    new, reason = lc.apply_row(STEP, {**ROW, **change}, SOURCE, maths=True, worked=False)
    assert why in reason, reason


def test_made_up_numbers_only_in_an_openly_imagined_case():
    said = {**ROW, "walk": "About 5000 people opened lockers in this place."}
    assert "numbers not in the textbook" in lc.apply_row(STEP, said, SOURCE, maths=False, worked=False)[1]
    imagined = {**ROW, "walk": "Imagine 5000 people in a line. Each one changes a locker."}
    assert lc.apply_row(STEP, imagined, SOURCE, maths=False, worked=False)[1] == ""


def test_unchecked_wording_is_not_used_and_ai_down_is_tried_again():
    step, _, _ = run([{"steps": [ROW]}] * 3, [{"nope": 1}] * 3)
    assert "clear" not in step
    step, notes, _ = run([RuntimeError("429")], [])
    assert step == STEP and lc.clarity_failed(notes)


def test_saved_lesson_is_rewritten_once(monkeypatch):
    store = {}
    monkeypatch.setattr(tl, "_load", store.get)
    monkeypatch.setattr(tl, "_save", store.__setitem__)
    args = dict(upload_id="1", topic_title="T", class_level="CLASS_8", subject_name="Mathematics")
    key = tl._plan_key("1", "T", SOURCE)
    store[key] = {"plan": {"steps": [STEP]}, "warnings": []}
    down, _ = ai([RuntimeError("429")], [])
    tl.clear_plan(store[key]["plan"], SOURCE, **args, complete=down)
    assert not store[key].get("clarity_pass")
    complete, seen = ai([{"steps": [ROW]}], [OK])
    tl.clear_plan(store[key]["plan"], SOURCE, **args, complete=complete)
    assert store[key]["clarity_pass"] == lc.CLARITY_PASS and store[key]["plan"]["steps"][0]["clear"]
    again = tl.clear_plan(store[key]["plan"], SOURCE, **args, complete=complete)
    assert again["steps"][0]["clear"] and len(seen) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("raw,grade", [
    ('{"says":"opens all","conflict":true,"grade":"CORRECT"}', "INCORRECT"),
    ('{"says":"closes 2, 4, 6","conflict":false,"grade":"CORRECT"}', "CORRECT"),
    ('{"says":"a question","conflict":false,"grade":"NOT_AN_ANSWER"}', "NOT_AN_ANSWER"),
    ("", "UNCERTAIN"),
])
async def test_an_answer_that_goes_against_the_lesson_is_never_praised(monkeypatch, raw, grade):
    import app.services.llm_client as llm

    sent = []

    async def fake(messages, **_kw):
        sent.append(messages[-1]["content"])
        return raw

    monkeypatch.setattr(llm, "complete", fake)
    got = await tl.grade_check("What does Person 2 do?", "Toggles every 2nd locker.", "Person 2 opens all lockers", "Person 1 opens every locker.")
    assert got == grade and sent[0].startswith("Lesson: Person 1 opens every locker.")
