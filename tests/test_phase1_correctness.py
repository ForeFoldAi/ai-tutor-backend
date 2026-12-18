"""Phase 1: answer mode, equation checking, exact grading, answer guard."""

from app.services.answer_guard import check_in_verdict, scrub_false_praise
from app.services.answer_match import exact_verdict
from app.services.answer_policy import choose_policy
from app.services.equation_check import check_equations
from app.services.llm_client import ThinkFilter
from app.services.quiz_grading import exact_override, new_quiz_state


def test_policy_modes():
    assert choose_policy("hi", subject_name="Mathematics", answer_type="greeting").mode == "fast"
    # Every academic question thinks first now (like ChatGPT / Claude); social turns stay instant.
    assert choose_policy("who was akbar", subject_name="History").mode == "reason"
    assert choose_policy("thanks", subject_name="History", answer_type="affirmation").mode == "fast"
    p = choose_policy("what is 4 plus 5 plus 6", subject_name="Mathematics")
    assert p.mode == "reason" and p.temperature == 0.0 and p.extra_tokens > 0
    assert choose_policy("prove that the angles of a quadrilateral add to 360", subject_name="Mathematics").mode == "hard"
    assert choose_policy("why does ice float", subject_name="Science").mode == "reason"
    # voice keeps hard questions on the primary model by default
    assert choose_policy("prove that 2 + 2 = 4", subject_name="Mathematics", voice=True).mode == "reason"


def test_science_numericals_are_exact(monkeypatch):
    p = choose_policy("a car moves at 20 m/s for 15 s, find the distance", subject_name="Science")
    assert p.thinks and p.temperature == 0.0
    p = choose_policy("calculate the moles in 36 g of water", subject_name="Chemistry")
    assert p.thinks and p.temperature == 0.0
    # Concept questions think too, but keep the caller's temperature.
    p = choose_policy("what is democracy", subject_name="Civics")
    assert p.thinks and p.temperature is None


def test_always_reason_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("ANSWER_REASONING_ALWAYS", "0")
    assert choose_policy("who was akbar", subject_name="History").mode == "fast"
    assert choose_policy("why does ice float", subject_name="Science").mode == "reason"


def test_think_filter_strips_inline_reasoning():
    f = ThinkFilter()
    out = "".join(f.feed(t) for t in ["Hi <thi", "nk>secret", "</th", "ink> answer"]) + f.flush()
    assert out == "Hi answer"


def test_equation_fixes_and_flags():
    assert check_equations("So 4 + 5 + 6 = 14.").text == "So 4 + 5 + 6 = 15."
    assert check_equations(r"\( \frac{3}{4} + \frac{1}{2} = \frac{6}{4} \)").text.count(r"\frac{5}{4}") == 1
    assert check_equations("3/4 + 1/2 = 6/8 + 4/8 = 9/8").text.endswith("= 5/4")
    assert check_equations("Area = 5 cm × 4 cm = 24 cm²").text == "Area = 5 cm × 4 cm = 20 cm²"
    assert check_equations("1,00,000 + 50,000 = 1,40,000").text.endswith("1,50,000")
    assert check_equations("22/7 = 3.14").ok
    assert not check_equations("2x + 3 = 11, so 2x = 8 and x = 5.").ok
    assert check_equations("2x + 3 = 11, so 2x = 8 and x = 4.").ok
    assert check_equations("(a + b)^2 = a^2 + 2ab + b^2").ok
    assert not check_equations("(a - b)^2 = a^2 - ab + b^2").ok
    assert not check_equations("Step 1: 7 × 8 = 54. Step 2: 54 + 6 = 60").ok
    assert check_equations("In 1947, India became free.").ok


def test_exact_verdicts():
    assert exact_verdict("15", "14") == "INCORRECT"
    assert exact_verdict("15", "fifteen") == "CORRECT"
    assert exact_verdict("3/4", "0.75") == "CORRECT"
    assert exact_verdict("1.25", "1 1/4") == "CORRECT"
    assert exact_verdict("x = 4", "4") == "CORRECT"
    assert exact_verdict("2x + 3", "3 + 2x") == "CORRECT"
    assert exact_verdict("-3", "minus 3") == "CORRECT"
    assert exact_verdict("15", "15. We get 15 when we add 4 + 5 + 6") == "CORRECT"
    assert exact_verdict("15", "I don't know") is None
    assert exact_verdict("x = -2 or x = 2", "2") is None


def test_quiz_exact_override():
    st = new_quiz_state("1. What is 3/4 + 1/2?\n2. Name the process plants use to make food?")
    assert st["items"][0]["expected"] in ("1.25", "5/4")
    graded = exact_override(st, "1) 1.5 2) photosynthesis", [{"index": 0, "grade": "CORRECT"}, {"index": 1, "grade": "CORRECT"}])
    assert graded[0]["grade"] == "INCORRECT" and graded[1]["grade"] == "CORRECT"


def test_answer_guard_blocks_false_praise():
    h = [{"role": "assistant", "content": "Let's try adding 4 plus 5 plus 6. What do you get?"}]
    v = check_in_verdict("14", h)
    assert v and v.verdict == "INCORRECT" and v.expected == "15"
    assert check_in_verdict("fifteen", h).verdict == "CORRECT"
    assert check_in_verdict("why do we add?", h) is None
    out = scrub_false_praise("That's correct! 4 plus 5 is 9, and 9 plus 6 gives 14. Want another?", v, "14")
    assert "correct" not in out.lower() and "14" not in out


def test_answer_guard_ignores_new_arithmetic_questions():
    """Live bug: after a practice Q, '1+2+3+4+5=?' was graded as wrong (last digit 5) and the
    tutor opened with 'Not quite' instead of solving the student's sum."""
    h = [{"role": "assistant", "content": "**Practice Question**\nWhat is the sum of 4 + 5 + 6?\n\nTry it!"}]
    assert check_in_verdict("1+2+3+4+5=?", h) is None
    assert check_in_verdict("1 + 2 + 3 + 4 + 5 = ?", h) is None
    assert check_in_verdict("what is 1+2+3+4+5?", h) is None
    # A bare wrong number is still graded.
    assert check_in_verdict("14", h) and check_in_verdict("14", h).verdict == "INCORRECT"
    from app.services.answer_match import exact_verdict

    assert exact_verdict("15", "1+2+3+4+5=?") is None
