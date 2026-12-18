"""Checked lesson scenes: every number computed in code, every claim verified, wrong scenes dropped."""

import random

import pytest

from app.services import lesson_scene as ls
from app.services import topic_lesson as tl


def scene(template, class_level="Class 7", text="", **params):
    return ls.build_scene_verbose({"template": template, "params": params}, class_level, text)


def test_path_area_matches_the_transcript_example():
    s, why = scene("path_area", text="Outer 12 by 10, inner 8 by 6.", outer_length=12, outer_width=10, inner_length=8, inner_width=6)
    assert s, why
    assert s["values"]["outer"] == 120 and s["values"]["inner"] == 48 and s["values"]["path"] == 72


def test_scene_numbers_must_match_step_text():
    # Step says 10 x 8 but the scene asks for 12 x 10: the picture would contradict the words.
    s, why = scene("path_area", text="Outer 10x8, inner 6x4.", outer_length=12, outer_width=10, inner_length=8, inner_width=6)
    assert s is None and "step text" in why


def test_idea_step_without_numbers_may_pick_numbers():
    s, _ = scene("square_dissection", text="Cut a square into four pieces and move them.", side=6, angle=22)
    assert s and s["values"]["pieces"] == "36"


@pytest.mark.parametrize("angle", range(8, 36))
def test_square_dissection_big_minus_hole_is_pieces(angle):
    s, why = scene("square_dissection", side=6, angle=angle)
    assert s, why
    v = s["values"]
    assert abs(float(v["big"]) - float(v["hole"]) - 36) < 0.02


def test_triangle_is_half_rectangle_for_any_apex():
    for apex in range(0, 11):
        s, why = scene("triangle_half_rect", base=10, height=4, apex=apex)
        assert s, why
        assert s["values"]["area"] == "20"


def test_parallelogram_area_and_bad_slant():
    s, _ = scene("parallelogram_to_rect", base=8, height=4, slant=2)
    assert s["values"]["area"] == 32
    assert scene("parallelogram_to_rect", base=3, height=4, slant=4)[0] is None


def test_number_line_multi_step_lands_on_full_sum():
    # The old lab showed 10 + 5 = 15 for 2+3+4+5; this must land on 14 with every hop shown.
    s, why = scene("number_line_jumps", class_level="Class 2", start=2, jumps=[3, 4, 5])
    assert s, why
    assert s["values"]["stops"] == [2, 5, 9, 14]
    assert s["steps"][-1] == "You land on {end}. So 2 + 3 + 4 + 5 = {end}."


def test_number_line_no_negatives_before_class_6():
    assert scene("number_line_jumps", class_level="Class 3", start=2, jumps=[-5])[0] is None
    assert scene("number_line_jumps", class_level="Class 7", start=2, jumps=[-5])[0]


def test_class_gating_and_bands():
    assert scene("parallelogram_to_rect", class_level="Class 3", base=8, height=4)[0] is None
    early, _ = scene("rect_area_grid", class_level="Class 2", length=5, width=6)
    upper, _ = scene("rect_area_grid", class_level="Class 9", length=5, width=6)
    assert early["band"] == "early" and "box" in " ".join(early["steps"])
    assert upper["band"] == "upper" and "×" in upper["steps"][-1]


@pytest.mark.parametrize(
    "template,params",
    [
        ("rect_area_grid", {"length": 0, "width": 4}),
        ("rect_area_grid", {"length": 2.5, "width": 4}),
        ("rect_area_grid", {"length": True, "width": 4}),
        ("path_area", {"outer_length": 10, "outer_width": 8, "inner_length": 7, "inner_width": 6}),
        ("path_area", {"outer_length": 10, "outer_width": 8, "inner_length": 12, "inner_width": 6}),
        ("same_perimeter", {"perimeter": 15}),
        ("fraction_bar", {"numerator": 5, "denominator": 4}),
        ("number_line_jumps", {"start": 1, "jumps": []}),
        ("number_line_jumps", {"start": 1, "jumps": [0]}),
        ("no_such_template", {}),
    ],
)
def test_bad_requests_are_dropped(template, params):
    assert scene(template, **params)[0] is None


def test_random_in_range_requests_always_pass_their_claims():
    rnd = random.Random(7)
    for _ in range(300):
        L, W = rnd.randint(1, 12), rnd.randint(1, 10)
        assert scene("rect_area_grid", length=L, width=W)[0]["values"]["area"] == L * W
        b, h = rnd.randint(3, 12), rnd.randint(2, 8)
        assert scene("parallelogram_to_rect", base=b, height=h, slant=rnd.randint(1, min(4, b - 1)))[0]
        d = rnd.randint(1, 12)
        assert scene("fraction_bar", numerator=rnd.randint(0, d), denominator=d)[0]
        P = rnd.randrange(8, 41, 2)
        assert scene("same_perimeter", perimeter=P, length=rnd.randint(1, P // 2 - 1))[0]


def test_every_caption_placeholder_has_a_value():
    import re

    cases = {
        "rect_area_grid": {"length": 5, "width": 6},
        "triangle_half_rect": {"base": 8, "height": 5},
        "parallelogram_to_rect": {"base": 8, "height": 4},
        "path_area": {"outer_length": 12, "outer_width": 10, "inner_length": 8, "inner_width": 6},
        "square_dissection": {"side": 6, "angle": 22},
        "number_line_jumps": {"start": 3, "jumps": [4, -2]},
        "same_perimeter": {"perimeter": 20, "length": 6},
        "fraction_bar": {"numerator": 3, "denominator": 4},
    }
    assert set(cases) == set(ls.CLIENT_COMPUTED)
    for cls in ("Class 2", "Class 6", "Class 9"):
        for name, params in cases.items():
            s, why = scene(name, class_level=cls, **params)
            if s is None:
                assert "Classes" in why  # only class gating may drop these
                continue
            for cap in s["steps"]:
                for key in re.findall(r"\{(\w+)\}", cap):
                    assert key in s["values"], (name, cap)
                assert len(cap.split()) <= 20, cap  # short sentences for young readers


def test_validate_plan_keeps_good_scene_and_drops_bad_one():
    source = "A park 12 m by 10 m has a park inside 8 m by 6 m. Find the area of the path."
    good = {
        "title": "Area of paths",
        "explain": "The park is 12 m by 10 m. Inside is 8 m by 6 m.",
        "check": {"question": "What is the path area?", "answer": "72 square m"},
        "scene": {"template": "path_area", "params": {"outer_length": 12, "outer_width": 10, "inner_length": 8, "inner_width": 6, "unit": "m"}},
    }
    bad = {**good, "title": "Bad", "scene": {"template": "path_area", "params": {"outer_length": 20, "outer_width": 10, "inner_length": 8, "inner_width": 6}}}
    plan, warnings = tl.validate_plan({"steps": [good, bad]}, source, set(), class_level="Class 7")
    assert plan["steps"][0]["scene"]["values"]["path"] == 72
    assert "scene" not in plan["steps"][1]
    assert any("scene dropped" in w for w in warnings)


def test_scene_math_lesson_wraps_for_lab_dock():
    s, _ = scene("fraction_bar", numerator=3, denominator=4)
    panel = ls.scene_math_lesson(s, "Class 5")
    assert panel["visualization"]["visualizationType"] == "lesson-scene"
    assert panel["visualization"]["lessonScene"]["template"] == "fraction_bar"
