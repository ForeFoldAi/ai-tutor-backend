"""Interactive lab must fit the class and the problem (screenshot 2026-12-15: Counting for a Class 8 speed problem)."""

from app.services.math_lesson.service import finalize_math_answer

SPEED = (
    "Alright, let's find the time. A car travels 120 kilometers at 40 kilometers per hour. "
    "How many hours does it take? Remember, time is distance divided by speed. Give it a try."
)


def _lab(answer, query, cl):
    _, lesson = finalize_math_answer(
        answer, query, class_level=cl, subject_name="Mathematics - II", allow_llm_pass2=False
    )
    return lesson or {}


def test_speed_problem_gets_speed_lab_on_its_own_numbers():
    lesson = _lab(SPEED, "Yes?", "CLASS_8")
    assert lesson["conceptName"] == "Speed, Distance and Time"
    sliders = {s["id"]: s["default"] for s in lesson["visualization"]["sliders"]}
    assert sliders == {"distance": 120.0, "speed": 40.0}


def test_train_speed_question():
    lesson = _lab("Speed = 300 ÷ 5 = 60 km/h.", "A train goes 300 km in 5 hours. What is its speed?", "CLASS_7")
    assert lesson["conceptName"] == "Speed, Distance and Time"


def test_counting_never_above_class_3():
    for q, a in [
        ("How many apples are left if I eat 2 of 5?", "You have 3 apples left."),
        ("How many hours does it take?", "It takes 3 hours."),
        ("Count the objects", "There are 5 objects."),
    ]:
        assert _lab(a, q, "CLASS_8").get("visualization", {}).get("visualizationType") != "counting"


def test_counting_still_for_young_students():
    lesson = _lab("You have 3 apples left.", "How many apples are left if I eat 2 of 5?", "CLASS_2")
    assert lesson["visualization"]["visualizationType"] == "counting"


# ---- Class 1-10 lab regression sets (tests/lab_cases.py, tests/lab_cases_holdout.py) ----
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from lab_cases import CASES as _TUNED  # noqa: E402
from lab_cases_holdout import CASES as _HOLDOUT  # noqa: E402


@pytest.mark.parametrize("cl,query,answer,want", _TUNED + _HOLDOUT, ids=lambda v: v[:40] if isinstance(v, str) else None)
def test_lab_matches_class_and_problem(cl, query, answer, want):
    got = (_lab(answer, query, cl).get("visualization") or {}).get("visualizationType")
    if got is None:
        assert not want or "" in want, f"no lab, wanted one of {sorted(want)}"
    else:
        assert got in want, f"got {got}, wanted {sorted(want) or 'no lab'}"
