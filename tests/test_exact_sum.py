"""Plain sums are worked out by the computer, and correct maths is never "corrected"."""
import pytest

from app.services.arithmetic_check import fix_arithmetic_claims
from app.services.equation_check import check_equations
from app.services.exact_sum import ResultLast, exact_note


@pytest.mark.parametrize("asked,has", [
    ("999999999999 + 1", "10,00,00,00,00,000 (1 lakh crore)"), ("what is 3/4 + 5/6", "19/12"), ("-8 - (-12)", "= 4."), ("-3 x -3", "= 9."),
    ("5+", "not finished"), ("5 divided by 0", "zero"), ("write 5023405 in words", "50,23,405 (50 lakh 23 thousand 405)"), ("2^10", "1024"), ("12 plus 30 ?", "= 42."),
])
def test_exact(asked, has):
    assert has in exact_note(asked)


@pytest.mark.parametrize("asked", ["3x - 7 = 20", "class 0-10 10-20 freq 5 8", "x + 5", "what is photosynthesis", "9**9**9", "2^9999", "1857-58 revolt", "a=3 d=4 find 15th term", ""])
def test_anything_else_gets_no_note(asked):
    assert exact_note(asked) == ""


@pytest.mark.parametrize("line", ["5⁰ = 5¹ ÷ 5¹ = 1", "49³ = 7⁶", "49² = (7²)² = 7⁴", "7 1/2 = 15/2", "2³ = 2¹ × 2² = 2 × 4 = 8", "5⁻² = 1/5² = 1/25", "2⁵ ÷ 2⁻¹ = 2⁶ = 64"])
def test_correct_maths_is_left_alone(line):
    assert fix_arithmetic_claims(line) == line and check_equations(line).text == line and check_equations(line).ok


def say(pieces):
    r = ResultLast()
    return "".join([r.feed(p) for p in pieces] + [r.flush()])


def test_a_result_before_the_steps_is_dropped():
    assert say(["The mean is **14.5**.\n\n", "**Steps:**\n", "320 ÷ 20 = **16**"]) == "**Steps:**\n320 ÷ 20 = **16**"
    assert say(["The mean is 15.\n\n", "Steps:\n", "320 ÷ 20 = 16"]) == "Steps:\n320 ÷ 20 = 16"


@pytest.mark.parametrize("answer", [["The square root of 81 is **9**.\n", "9 × 9 = 81."], ["Not quite. It is **30**.\n", "Steps:\n", "1. ..."], ["**102**"], ["Friction slows things.\n", "First, rub.\n"]])
def test_other_openings_stay(answer):
    assert say(answer) == "".join(answer)


def test_a_minus_sign_is_part_of_the_answer():
    from app.services.topic_lesson import _signs

    assert _signs("-2") != _signs("2") and _signs("−2") == _signs("-2") and _signs("+2") == _signs("2")


def test_a_frequency_table_is_not_averaged_as_a_list():
    from app.services.math_engine import _try_statistics

    assert _try_statistics("find mean: class 0-10 10-20 20-30 freq 5 8 7", "") is None
    assert "Mean = 4" in _try_statistics("find the mean of 2, 4, 6", "").final_answer
