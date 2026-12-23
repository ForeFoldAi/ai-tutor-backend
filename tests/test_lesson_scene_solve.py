"""Worked-problem pictures: the answers are right, and a picture that does not match its step is refused."""
from fractions import Fraction as F

import pytest

from app.services import lesson_scene as ls
from app.services.lesson_scene_verify import scene_problems


def make(template, cls="8", text="", **params):
    return ls.build_scene_verbose({"template": template, "params": params}, cls, text)


@pytest.mark.parametrize("eq,x", [
    ("(x+7)/4 = (3x+16)/7", "-3"), ("2x + 3 = 11", "4"), ("5x - 3 = 3x + 7", "5"), ("3 = x", "3"), ("7 - x = 2", "5"),
    ("2(y - 1) = 3(y + 2) - 10", "2"), ("x/2 + x/3 = 10", "12"), ("0.5x = 4", "8"), ("−3m = 12", "-4"), ("4x = 6", "3/2"),
    ("x + 7 - 8x/3 = 17/6 - 5x/2", "-5"),
])
def test_equations_are_solved_exactly(eq, x):
    s, why = make("solve_equation", equation=eq)
    assert s, why
    assert s["values"]["x"] == x
    for sl in s["sliders"]:
        assert sl["min"] <= F(x) <= sl["max"]
        again, why = make("solve_equation", **{**s["params"], "try": int(x)})
        assert again and again["values"]["balanced"], why
        assert not s["values"]["balanced"]  # the answer is not given away at the start


@pytest.mark.parametrize("eq", ["x*x = 4", "x + y = 3", "2x = 2x + 1", "3/x = 2", "1/2x = 3", "x^2 = 9", "2x + 3", "(x + 1 = 2", "x = __import__"])
def test_unreadable_equations_are_refused(eq):
    assert make("solve_equation", equation=eq)[0] is None


def test_equation_must_be_the_steps_own():
    text = "Solve 5x - 3 = 3x + 7. We get x = 5."
    assert make("solve_equation", text=text, equation="5x − 3 = 3x + 7")[0]
    assert make("solve_equation", text=text, equation="5x + 3 = 3x + 7")[0] is None
    s, _ = make("solve_equation", equation="5x - 3 = 3x + 7")
    assert not scene_problems(s, text)[0]
    assert scene_problems(s, "Solve 5x - 3 = 3x + 7. We get x = 4.")[0]
    assert scene_problems(s, "Move terms to the other side.")[0]


@pytest.mark.parametrize("kind,amount,pc,result", [
    ("of", 95, 35, "33.25"), ("decrease", 500, 24, "380"), ("before_decrease", 380, 24, "500"), ("before_decrease", 301, 14, "350"),
    ("increase", 5000, 20, "6000"), ("before_increase", 118, 18, "100"),
])
def test_percent_answers(kind, amount, pc, result):
    s, why = make("percent_change", kind=kind, amount=amount, percent=pc)
    assert s and s["values"]["result"] == result, why
    for sl in s["sliders"]:
        assert (sl["default"] - sl["min"]) % sl["step"] == 0 and sl["min"] <= sl["default"] <= sl["max"]


def test_percent_start_and_end_are_not_mixed_up():
    text = "A frock has a 24% discount. Rehana paid ₹380, so the marked price was ₹500."
    right, _ = make("percent_change", text=text, kind="before_decrease", amount=380, percent=24)
    wrong, _ = make("percent_change", text=text, kind="decrease", amount=380, percent=24)
    assert not scene_problems(right, text)[0] and scene_problems(wrong, text)[0]


@pytest.mark.parametrize("n,to,ans", [(2346, 100, 2300), (2350, 100, 2400), (2346, 1000, 2000), (45, 10, 50), (1478, 10, 1480), (300, 100, 300)])
def test_rounding(n, to, ans):
    s, why = make("round_number", "5", number=n, to=to)
    assert s and s["values"]["rounded"] == ans, why


@pytest.mark.parametrize("num,form", [("0.00005", "5 × 10⁻⁵"), ("149600000000", "1.496 × 10¹¹"), ("300,000,000", "3 × 10⁸"), ("7", "7 × 10⁰"), ("0.0305", "3.05 × 10⁻²")])
def test_standard_form(num, form):
    s, why = make("standard_form", number=num)
    assert s and s["values"]["form"] == form, why


@pytest.mark.parametrize("w,f,r,frac", [(0, "", "4", "4/9"), (0, "", "54", "6/11"), (0, "1", "6", "1/6"), (2, "", "3", "7/3"), (0, "", "9", "1"), (0, "", "09", "1/11")])
def test_recurring(w, f, r, frac):
    s, why = make("recurring_decimal", whole=w, fixed=f, repeat=r)
    assert s and s["values"]["fraction"] == frac, why


def test_compare_numbers_and_commas():
    s, why = make("compare_numbers", "5", "9,990 and 49,014: which is bigger?", a=9990, b=49014)
    assert s and s["values"]["bigger"] == 49014, why
    assert make("compare_numbers", "5", a=52, b=57)[0]["values"]["bigger"] == 57


def test_small_label_slips_do_not_lose_the_picture():
    text = "First multiply across. Then add the terms."
    s, why = make("process_steps", text=text, title="Unrelated heading", nodes=[{"label": "multiply across", "note": "banana"}, {"label": "add the terms"}])
    assert s and s["values"]["nodes"][0]["note"] == "", why
    s, why = make("compare_two", text="A square has 4 equal sides. A rectangle has equal opposite sides.", left="square", right="rectangle",
                  rows=[{"aspect": "Rule", "left": "4 equal sides", "right": "equal opposite sides"}])
    assert s, why
    # A heading that states a fact must still come from the step.
    assert make("compare_two", text="A square and a rectangle have sides.", left="square", right="rectangle",
                rows=[{"aspect": "Colour", "left": "sides", "right": "sides"}])[0] is None


@pytest.mark.parametrize("text,cls,template,key,val", [
    ("Examples are 0.444... or 0.5454... These are pure recurring decimals.", "8", "recurring_decimal", "fraction", "4/9"),
    ("Change 0.1666... The 6 repeats.", "8", "recurring_decimal", "fraction", "1/6"),
    ("Let's solve (x+7)/4 = (3x+16)/7. Cross multiply to get 7(x+7) = 4(3x+16). So x = -3.", "8", "solve_equation", "x", "-3"),
    ("So x + (x + 5) = 29. 2x + 5 = 29. 2x = 24. x = 12.", "8", "solve_equation", "equation", "x + (x + 5) = 29"),
    ("This gives (16x - 15x)/20 = 4. So x/20 = 4, and x = 80.", "8", "solve_equation", "x", "80"),
    ("The rabbit wants the nearest hundred. The choices are 2,300 and 2,400. Look at the tens digit, which is 4. The distance is 46 steps. So 2,300 is the nearest hundred.", "5", "round_number", "distance", 46),
    ("Can it be over 100? The target is ₹5000. He made ₹6000. That is 100% + 20% = 120%. He made 20% more.", "8", "percent_change", "result", "6000"),
    ("Rehana got a 24% discount and paid 380 rupees. The marked price was 500 rupees.", "8", "percent_change", "result", "500"),
    ("A shirt costs ₹500. With a 24% discount you pay ₹380.", "8", "percent_change", "result", "380"),
    ("25% of 120 = (25/100) × 120 = 30.", "8", "percent_change", "result", "30"),
])
def test_code_finds_the_picture(text, cls, template, key, val):
    from app.services.lesson_scene_solve import auto_scene

    s = auto_scene(text, cls)
    assert s and s["template"] == template and {**s["params"], **s["values"]}[key] == val, s


@pytest.mark.parametrize("text", [
    "Area = l × b, so A = 5 × 4 = 20.", "The perimeter is 2(l + b).", "Rounding makes numbers easy.", "Take 3 x 3 = 9 and 2 x 2 = 4.", "The nearest hundred to a number. The choices are 2,300 and 2,400. The digit is 4.", "x = 5 is the answer.",
    "10% of students like tea.", "Solve 2x + 3 = 11. So x = 7.", "In class 8 there are 40 students and 60% are girls.",
])
def test_code_adds_nothing_when_unsure(text):
    from app.services.lesson_scene_solve import auto_scene

    assert auto_scene(text, "8") is None


def test_true_sums_are_not_called_wrong():
    from app.services.lesson_scene_verify import arith_issues

    for ok in ("25% of 120 = (25/100) × 120 = 30.", "50% of 24 = 0.5 × 24 = 12.", "1/2 of 24 = 12.", "But 2-5 = -3. -3 is not whole.",
               "0.0000456 = 4.56 × 10⁻⁵", "The square of 5 = 5 × 5 = 25."):
        assert not arith_issues(ok), ok
    for bad in ("25% of 120 = 40.", "1/2 of 24 = 13.", "2-5 = -2. -2 is not whole.", "3 × 4 = 13."):
        assert arith_issues(bad), bad


@pytest.mark.parametrize("text,template,key,val", [
    ("Break it down: 484 is 2 times 2 times 11 times 11. So the square root of 484 is 22.", "factor_tree", "factors", [2, 2, 11, 11]),
    ("Now try 1296. Its factors are 2, 2, 2, 2, 3, 3, 3, 3.", "factor_tree", "factors", [2, 2, 2, 2, 3, 3, 3, 3]),
    ("A cycle is marked ₹3600 and sold for ₹3312. Discount is ₹288. Percent is 288/3600 × 100 = 8%. The discount is ₹288.", "percent_change", "result", None),
])
def test_code_finds_roots_and_percent_share(text, template, key, val):
    from app.services.lesson_scene_solve import auto_scene

    s = auto_scene(text, "8")
    assert s and s["template"] == template
    assert val is None or s["values"][key] == val


def test_wrong_factors_get_no_tree():
    from app.services.lesson_scene_solve import auto_scene

    assert auto_scene("The prime factors: 484 is 2 times 2 times 11.", "8") is None


def test_pictures_are_added_even_when_the_provider_refuses():
    from app.services.topic_lesson import add_scenes

    def down(*_a, **_k):
        raise RuntimeError("429")

    plan = {"steps": [{"title": "Pay", "explain": "The book costs ₹80. The discount is 15%. That is ₹12. Ravi pays ₹68.", "example": "", "check": {}}]}
    new, notes = add_scenes(plan, "CLASS_8", "Mathematics", down)
    assert new["steps"][0]["scene"]["template"] == "percent_change"
    assert notes[0].startswith("scene pass failed")  # so the full pass is tried again next time


@pytest.mark.parametrize("text", ["25 (0.9)^2 = 20.25 m.", "Solve x² - 3x = 10.", "Here 3x = 2x² for some x.", "Solve x^2 + 5x = 14.", "2 × 10 = 20 m"])
def test_part_of_a_longer_equation_is_never_solved(text):
    from app.services.lesson_scene_solve import auto_scene

    assert auto_scene(text, "8") is None
