"""Interactives for ideas and puzzles: they fit the step, and every slider position is right."""
import math

import pytest

from app.services import lesson_scene as ls
from app.services.lesson_scene_solve import auto_scene

LOCKER = ("Queen Ratnamanjuri left a puzzle. There are 100 people and 100 lockers. Person 1 opens every locker. "
          "Person 2 toggles every 2nd locker. Person 3 toggles every 3rd locker. This goes on until Person 100. "
          "Toggling means changing the state. We need to find which lockers stay open at the end.")


def make(t, cls="8", **p):
    s, why = ls.build_scene_verbose({"template": t, "params": p}, cls)
    assert s, why
    return s


def test_locker_puzzle_every_person():
    state = [False] * 101
    for person in range(1, 101):
        for i in range(person, 101, person):
            state[i] = not state[i]
        assert make("toggle_lockers", count=100, person=person)["values"]["open"] == [i for i in range(1, 101) if state[i]]


def test_locker_puzzle_does_not_give_the_answer_away():
    s = auto_scene(LOCKER, "CLASS_8")
    assert s["template"] == "toggle_lockers" and s["params"] == {"count": 100, "person": 4}
    assert not any("square" in c for c in s["steps"])


@pytest.mark.parametrize("text,template,key,val", [
    ("Who toggles locker 6? Person 1, 2, 3, and 6. These are the factors of 6.", "factor_pairs", "howMany", 4),
    ("Is 42 a square number? 6 squared is 36 and 7 squared is 49. 42 is between 36 and 49.", "square_between", "low", 36),
    ("Look at the units digit of a square. 39 ends in 9. 9 squared is 81.", "last_digit", "ends", 1),
    ("Adding consecutive odd numbers gives squares: 1 + 3 + 5 + 7 = 16.", "square_tiles", "square", 16),
    ("The population is 6250. It grows by 8% every year. After 2 years it is 7290.", "repeated_percent", "result", "7290"),
    ("A ball drops from 25 m and loses 10% of its height each bounce. After 2 bounces it reaches 20.25 m.", "repeated_percent", "result", "20.25"),
    ("The marks are 20, 11, 21, 25, 23. Their mean is 20.", "mean_level", "mean", "20"),
    ("Divide by 2 each time: 2^2 = 4, 2^1 = 2, 2^0 = 1, 2^-1 = 1/2. A negative power is a fraction.", "power_ladder", "value", "1/2"),
])
def test_ideas_get_the_matching_interactive(text, template, key, val):
    s = auto_scene(text, "8")
    assert s and s["template"] == template and s["values"][key] == val, s
    assert s["sliders"] and 0 <= s["values"]["sliderStep"] < len(s["steps"])


@pytest.mark.parametrize("text", [
    "Squares of even numbers are even. Squares of odd numbers are odd. 3 squared is 9.",
    "If a number has 1 digit, its square has 1 or 2 digits. 4 and 9 and 5.",
    "Pick an assumed mean. The numbers 7, 10, 15, 21, 27 have mean 16.",
    "The lockers in school are blue.",
])
def test_no_interactive_when_it_does_not_fit(text):
    assert auto_scene(text, "8") is None


def test_diagonals_name_the_right_shape():
    for d1, d2, a, name in ((8, 8, 90, "square"), (8, 8, 60, "rectangle"), (8, 6, 90, "rhombus"), (8, 6, 60, "parallelogram")):
        assert make("diagonal_shapes", d1=d1, d2=d2, angle=a)["values"]["shape"] == name


def test_powers_and_factors():
    assert make("power_ladder", base=10, power=-3)["values"]["value"] == "1/1000"
    for n in range(2, 101):
        v = make("factor_pairs", number=n)["values"]
        assert (v["howMany"] % 2 == 1) == (math.isqrt(n) ** 2 == n)


def test_an_interactive_replaces_a_fixed_word_chart():
    from app.services.topic_lesson import add_scenes

    def step(text):
        chart = ls.build_scene({"template": "process_steps", "params": {"nodes": [{"label": "Person 1"}, {"label": "Person 2"}]}}, "8", text)
        return {"title": "Puzzle", "explain": text, "example": "", "check": {}, "scene": chart}

    plan = {"steps": [step(LOCKER), step("Person 1 and Person 2 talk about school.")]}
    new, _ = add_scenes(plan, "CLASS_8", "Mathematics", lambda *_a, **_k: '{"scenes": []}')
    assert [s["scene"]["template"] for s in new["steps"]] == ["toggle_lockers", "process_steps"]
    # The planner may replace a chart too, but not with something that does not fit the step.
    bad = '{"scenes": [{"step": 2, "scene": {"template": "factor_pairs", "params": {"number": 12}}}]}'
    new, notes = add_scenes(plan, "CLASS_8", "Mathematics", lambda *_a, **_k: bad)
    assert new["steps"][1]["scene"]["template"] == "process_steps" and any("kept the word chart" in n for n in notes)


@pytest.mark.parametrize("text,want", [
    ("42/50 = 84%, 70/80 = 87.5%. Science is better.", None),
    ("42/50 = 0.84%, 70/80 = 0.88%.", "42/50 = 84%, 70/80 = 87.5%."),
    ("Shoes: 450 + 6% tax (27) = 477 total bill.", None),
    ("(1.4 × 10^9) / (1.275 × 10^7) ≈ 1.1 × 10^2 = 100.", None),
    ("(1.4 × 10^9) / (1.275 × 10^7) ≈ 1.1 × 10^2, which is about 100.", None),
    ("A square number: 1x1=1, 2x2=4, 3x2=9, 4x4=16.", "A square number: 1x1=1, 2x2=4, 3x3=9, 4x4=16."),
    ("A square number: 2x3=9.", "A square number: 3x3=9."),
    ("(2/3) (5/7) = 10/21. (-10/21) (14/25) = -4/15.", None),
    ("5 × 6 = 32.", "5 × 6 = 30."),
])
def test_sums_are_corrected_only_where_they_are_wrong(text, want):
    from app.services.lesson_scene_verify import fix_arith

    assert fix_arith(text)[0] == (want or text)


def test_between_squares_needs_the_step_to_ask_it():
    s, _ = ls.build_scene_verbose({"template": "square_between", "params": {"number": 27}}, "8")
    from app.services.lesson_scene_verify import scene_problems

    assert scene_problems(s, "27 is between 20 and 30, so 27^2 is between 400 and 900. This helps estimate a square.")[0]


def test_the_writers_own_thinking_is_rewritten_never_kept_silently():
    import json

    from app.services.lesson_scene_verify import verify_plan

    def plan():
        return {"steps": [{"title": "T", "explain": "Look at 4 squared plus 5 squared.", "example": "", "reteach": "",
                           "check": {"question": "4^2 + 5^2 + ( )^2 = 21^2", "answer": "18. No, wait. Let's re-read. So it is 20."}}]}

    good, notes = verify_plan(plan(), "8", lambda *_a, **_k: json.dumps({"answer": "20, because 16 + 25 + 400 = 441."}))
    assert good["steps"][0]["check"]["answer"].startswith("20,") and "unverified" not in good["steps"][0]
    bad, notes = verify_plan(plan(), "8", lambda *_a, **_k: "{}")
    assert bad["steps"][0]["unverified"]
    from app.services.lesson_scene_verify import thinking_aloud
    assert not thinking_aloud("The text says the lotus changes. Wait for the rain. Pre-reading about waiting.")


@pytest.mark.parametrize("raw,want", [
    ("19 (2*10 - 1 = 19)", "19 (2 × 10 - 1 = 19)"), ("(1400/5600) * 100 = 25%", "(1400/5600) × 100 = 25%"),
    ("5/6 * 3/2", "5/6 × 3/2"), ("(2 * correct)", "(2 × correct)"), ("**Bold** and *five* 5 *six*", "Bold and five 5 six"),
    ("use **2** apples and a **5** b", "use 2 apples and a 5 b"),
])
def test_times_stars_are_kept_and_markdown_stars_go(raw, want):
    from app.services.topic_lesson import _clean_str

    assert _clean_str(raw, 200) == want
