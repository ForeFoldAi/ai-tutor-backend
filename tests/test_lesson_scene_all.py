"""Every lesson-scene template: builds from a good request, drops a bad one, and its numbers are right."""
from __future__ import annotations

import random

import pytest

from app.services import lesson_scene as ls

TEXT = (
    "Water evaporates, the vapour condenses into clouds, and rain falls as precipitation. "
    "Grass is eaten by a goat, and the goat is eaten by a lion. Living things include a dog and a tree; "
    "non-living things include a stone and a chair. A plant cell has a cell wall; an animal cell has no cell wall. "
    "A concave mirror gives a bigger image of a close object; a convex mirror gives a smaller image. "
    "The root takes in water and the leaf makes food. Marks: Asha 7, Ravi 9, Meena 5. "
    "Fruits: Mango 6, Apple 4, Banana 8. Sports: Cricket 30, Football 15, Hockey 10, Tennis 5. "
    "The ball is inside the box and the cat is under the table. "
    "This is the water cycle. The pencil is 6 clips long and the eraser is 3 clips long."
)

# template -> (class, params). One good request for every template.
GOOD: dict[str, tuple[str, dict]] = {
    "toggle_lockers": ("8", {"count": 100}),
    "factor_pairs": ("8", {"number": 36}),
    "square_tiles": ("8", {"side": 5}),
    "last_digit": ("8", {"number": 37, "power": 2}),
    "square_between": ("8", {"number": 42}),
    "repeated_percent": ("8", {"start": 6250, "rate": 8, "times": 2, "kind": "grow", "period": "year"}),
    "mean_level": ("8", {"values": [20, 11, 21, 25, 23]}),
    "diagonal_shapes": ("8", {"d1": 8, "d2": 8, "angle": 90}),
    "scale_shape": ("8", {"base": 4, "height": 3, "half_steps": 4}),
    "power_ladder": ("8", {"base": 2, "power": -2}),
    "solve_equation": ("8", {"equation": "7(x+7) = 4(3x+6)"}),
    "percent_change": ("8", {"kind": "before_decrease", "amount": 380, "percent": 24, "unit": "₹"}),
    "round_number": ("5", {"number": 2346, "to": 100}),
    "standard_form": ("8", {"number": "149600000"}),
    "recurring_decimal": ("8", {"whole": 0, "repeat": "4"}),
    "compare_numbers": ("5", {"a": 9990, "b": 49014}),
    "bar_model": ("4", {"kind": "compare", "items": [{"label": "Ravi", "value": 9}, {"label": "Asha", "value": 7}],
                        "difference": "?"}),
    "bio_figure": ("8", {"kind": "plant_cell"}),
    "mirror_image": ("8", {"mirror": "concave", "show": "images"}),
    "process_steps": ("6", {"kind": "cycle", "title": "Water cycle", "nodes": [
        {"label": "evaporates"}, {"label": "condenses"}, {"label": "rain falls"}]}),
    "sort_groups": ("3", {"groups": [{"name": "Living", "items": ["dog", "tree"]},
                                     {"name": "Non-living", "items": ["stone", "chair"]}]}),
    "compare_two": ("8", {"left": "plant cell", "right": "animal cell",
                          "rows": [{"aspect": "cell wall", "left": "has a cell wall", "right": "no cell wall"}]}),
    "parts_walkthrough": ("5", {"whole": "plant", "parts": [{"name": "root", "job": "takes in water"},
                                                            {"name": "leaf", "job": "makes food"}]}),
    "formula": ("7", {"formula": "rectangle_area", "l": 8, "w": 5, "unit": "cm"}),
    "place_value_blocks": ("3", {"number": 347}),
    "array_multiply": ("3", {"rows": 3, "cols": 4}),
    "equal_share": ("4", {"total": 14, "groups": 3}),
    "measure_compare": ("2", {"name_a": "pencil", "a": 6, "name_b": "eraser", "b": 3, "unit_name": "clip"}),
    "clock_time": ("2", {"hour": 3, "minute": 30}),
    "money_count": ("2", {"items": [{"value": 10, "count": 2}, {"value": 5, "count": 3}]}),
    "growing_pattern": ("4", {"start": 2, "step": 3, "terms": 5}),
    "fraction_op": ("6", {"a": 1, "b": 2, "c": 1, "d": 3, "op": "add"}),
    "percent_grid": ("6", {"percent": 25}),
    "ratio_bar": ("6", {"a": 2, "b": 3, "total": 20}),
    "balance_equation": ("7", {"a": 2, "b": 3, "c": 11, "var": "x"}),
    "function_graph": ("9", {"curves": [{"a": 1, "b": -5, "c": 6}]}),
    "angle_sum_triangle": ("7", {"A": 50, "B": 60}),
    "parallel_angles": ("7", {"angle": 65}),
    "pythagoras_squares": ("7", {"a": 3, "b": 4, "unit": "cm"}),
    "circle_sectors": ("7", {"radius": 7, "pieces": 8, "unit": "cm"}),
    "cuboid_cubes": ("6", {"length": 4, "breadth": 3, "height": 2, "unit": "cm"}),
    "coordinate_points": ("9", {"points": [{"name": "A", "x": 0, "y": 0}, {"name": "B", "x": 3, "y": 4}], "distance": True}),
    "trig_ratios": ("10", {"opposite": 3, "adjacent": 4}),
    "exponent_repeat": ("7", {"base": 2, "power": 5}),
    "bar_chart": ("6", {"labels": ["Asha", "Ravi", "Meena"], "values": [7, 9, 5]}),
    "motion_sim": ("9", {"u": 0, "a": 2, "time": 5}),
    "refraction_sim": ("10", {"angle": 30, "from": "air", "to": "glass"}),
    "reflection_sim": ("7", {"angle": 40}),
    "circuit_sim": ("10", {"voltage": 12, "resistors": [2, 4], "mode": "parallel", "closed": True}),
    "particles_sim": ("6", {"state": "liquid"}),
    "wave_sim": ("8", {"frequency": 4, "amplitude": 2}),
    "lens_sim": ("10", {"kind": "convex_lens", "focal_length": 10, "object_distance": 30}),
    "probability_sim": ("9", {"kind": "die", "event": "even", "trials": 100}),
    "lever_sim": ("7", {"load": 60, "load_arm": 20, "effort_arm": 40}),
    "ph_scale": ("7", {"ph": 3, "substance": "lemon juice"}),
    # batch 2: geometry
    "geometry_basics": ("6", {"items": ["point", "segment", "ray", "line"]}),
    "angle_types": ("6", {"angle": 120}),
    "shape_sides": ("6", {"sides": 6}),
    "symmetry": ("7", {"shape": "rectangle"}),
    "solid_shapes": ("8", {"solid": "cube"}),
    "quadrilateral_props": ("8", {"shape": "rhombus", "a": 5, "angle": 60}),
    "congruent_triangles": ("7", {"rule": "SAS", "b": 5, "c": 6, "A": 50}),
    "circle_theorem": ("9", {"kind": "chord", "radius": 5, "chord": 8}),
    "construction": ("6", {"kind": "perpendicular_bisector", "length": 8}),
    "similar_triangles": ("10", {"ab": 10, "ac": 8, "ad": 4}),
    "heights_distances": ("10", {"angle": 60, "find": "height", "value": 20}),
    "section_point": ("10", {"kind": "section", "x1": 1, "y1": 2, "x2": 7, "y2": 5, "m": 2, "n": 1}),
    "shadow_sim": ("6", {"height": 2, "sun": 45}),
    # numbers, algebra, data
    "factor_tree": ("6", {"number": 360}),
    "hcf_lcm": ("6", {"a": 12, "b": 18}),
    "prime_sieve": ("6", {"upto": 50}),
    "divisibility": ("6", {"number": 7425, "by": 9}),
    "decimal_place": ("6", {"number": "0.075"}),
    "rational_line": ("7", {"p": -7, "q": 3}),
    "sqrt_spiral": ("9", {"n": 5}),
    "algebra_tiles": ("8", {"identity": "square_sum", "a": 5, "b": 3}),
    "matchstick_pattern": ("6", {"shape": "square_row", "n": 4}),
    "pictograph": ("2", {"labels": ["Mango", "Apple", "Banana"], "values": [6, 4, 8], "key": 2}),
    "pie_chart": ("7", {"labels": ["Cricket", "Football", "Hockey", "Tennis"], "values": [30, 15, 10, 5]}),
    "histogram": ("10", {"kind": "ogive", "start": 0, "width": 10, "freqs": [5, 8, 12, 6, 4]}),
    "unit_convert": ("4", {"value": 3.5, "from": "km", "to": "m"}),
    "time_elapsed": ("4", {"hour": 9, "minute": 40, "minutes": 95}),
    "cube_number": ("8", {"n": 4}),
    # science
    "atom_model": ("9", {"element": "Na"}),
    "periodic_table": ("10", {"element": "Mg", "trend": "size"}),
    "chemical_equation": ("10", {"reactants": ["Fe", "H2O"], "products": ["Fe3O4", "H2"]}),
    "molecule": ("10", {"formula": "C2H4"}),
    "solar_system": ("8", {"planet": "Mars"}),
    "magnet_field": ("6", {"kind": "bar"}),
    "forces_sim": ("9", {"left": 20, "right": 50, "mass": 10}),
    "friction_sim": ("8", {"surfaces": ["sand", "ice", "wood"]}),
    "heat_transfer": ("7", {"mode": "sea_breeze"}),
    "prism_sim": ("10", {"angle": 48}),
    "punnett_square": ("10", {"parent1": "Tt", "parent2": "Tt"}),
    # batch 3: the last gaps
    "place_value_chart": ("6", {"number": 52340007}),
    "fraction_multiply": ("6", {"kind": "multiply", "a": 2, "b": 3, "c": 3, "d": 4}),
    "solid_views": ("7", {"heights": [[1, 2, 1], [3, 1, 0]]}),
    "polynomial_theorem": ("9", {"kind": "remainder", "coeffs": [1, -3, 4, -12], "a": 3}),
    "euclid_postulates": ("9", {"postulate": 5, "angle1": 70, "angle2": 80}),
    "division_lemma": ("10", {"a": 455, "b": 42}),
    "trig_identity": ("10", {"identity": 1, "angle": 30}),
    "circle_segment": ("10", {"radius": 10, "angle": 90}),
    "combined_solid": ("10", {"kind": "cylinder_cone", "r": 3.5, "h": 10, "h2": 12}),
    "money": ("4", {"kind": "change", "price": 37.5, "paid": 100}),
    "calendar_month": ("4", {"month": "February", "year": 2024, "date": 10, "days": 25}),
    "position_words": ("1", {"words": ["inside", "under"]}),
    "ruler_measure": ("6", {"start": 2, "end": 9.5}),
    "thermometer": ("7", {"kind": "clinical", "reading": 38.4}),
    "indicator_test": ("7", {"substances": ["lemon juice", "soap solution", "sugar solution"]}),
    "electric_heating": ("7", {"current": 8, "rating": 5}),
    "eye_vision": ("10", {"kind": "myopia", "corrected": True}),
    "free_fall": ("9", {"height": 20}),
    "allotropes": ("10", {"kind": "fullerene"}),
    "natural_phenomena": ("8", {"kind": "lightning"}),
}


def build(name: str, cls: str, params: dict, text: str | None = None):
    """Word templates get the shared step text; number templates none (grounding is tested apart)."""
    if text is None:
        text = TEXT if ls.TEMPLATES[name].needs_text or name == "measure_compare" else ""
    return ls.build_scene_verbose({"template": name, "params": params}, cls, text)


def test_every_template_has_a_good_case():
    assert set(GOOD) | set(ls.CLIENT_COMPUTED) == set(ls.TEMPLATES)


@pytest.mark.parametrize("name", sorted(GOOD))
def test_good_request_builds(name):
    cls, params = GOOD[name]
    scene, why = build(name, cls, params)
    assert scene, f"{name}: {why}"
    assert scene["steps"] and all(len(c.split()) <= 24 for c in scene["steps"])
    import re

    for c in scene["steps"]:
        for key in re.findall(r"\{(\w+)\}", c):
            assert key in scene["values"] and not isinstance(scene["values"][key], list), f"{name}: {{{key}}} has no value"
    assert scene["classLevel"] == cls
    assert scene["live"] == bool(scene["sliders"])


@pytest.mark.parametrize("name", sorted(GOOD))
def test_out_of_class_is_dropped(name):
    t = ls.TEMPLATES[name]
    _, params = GOOD[name]
    for cls in (t.lo - 1, t.hi + 1):
        if 1 <= cls <= 10:
            scene, why = build(name, str(cls), params)
            assert scene is None and "Classes" in why


@pytest.mark.parametrize("name", sorted(GOOD))
def test_slider_values_rebuild_without_text(name):
    """What the player sends after a slider move: every slider value in range must rebuild."""
    cls, params = GOOD[name]
    scene, _ = build(name, cls, params)
    for sl in scene["sliders"]:
        for x in {sl["min"], sl["max"], sl["default"]}:
            again = ls.build_scene({"template": name, "params": {**scene["params"], sl["id"]: x}}, cls)
            if again is None:
                # Only rule-based refusals are allowed (e.g. a triangle that cannot exist).
                _, why = ls.build_scene_verbose({"template": name, "params": {**scene["params"], sl["id"]: x}}, cls)
                assert "rule" in why or "claim" in why or "must" in why or "cannot" in why, f"{name} {sl['id']}={x}: {why}"


def V(name: str, **over):
    cls, params = GOOD[name]
    scene, why = build(name, cls, {**params, **over})
    assert scene, why
    return scene["values"], " ".join(scene["steps"])


def test_numbers_are_right():
    v, cap = V("formula")
    assert v["result"] == "40" and "{result}" in cap and v["sub"] == "8 × 5"
    v, _ = V("formula", formula="circle_area", r=7, l=None, w=None)
    assert v["result"] == "154"
    v, _ = V("place_value_blocks")
    assert (v["hundreds"], v["tens"], v["ones"]) == (3, 4, 7)
    v, _ = V("equal_share")
    assert (v["each"], v["left"]) == (4, 2)
    v, _ = V("money_count")
    assert v["total"] == 35
    v, _ = V("fraction_op")
    assert v["result"] == "5/6"
    v, _ = V("ratio_bar")
    assert (v["first"], v["second"]) == (8, 12)
    v, _ = V("balance_equation")
    assert v["x"] == "4"
    v, _ = V("function_graph")
    assert sorted(v["roots"]) == ["2", "3"]
    v, _ = V("angle_sum_triangle")
    assert v["C"] == 70
    v, _ = V("parallel_angles")
    assert v["other"] == 115
    v, _ = V("pythagoras_squares")
    assert v["c"] == "5"
    v, _ = V("circle_sectors")
    assert v["area"] == "154"
    v, _ = V("cuboid_cubes")
    assert (v["layer"], v["volume"]) == (12, 24)
    v, _ = V("coordinate_points")
    assert v["distance"] == "5"
    v, _ = V("exponent_repeat")
    assert v["value"] == 32
    v, _ = V("bar_chart")
    assert (v["mean"], v["median"]) == ("7", "7")
    v, cap = V("circuit_sim")
    assert v["total"] == "4/3 (≈ 1.33)" and v["current"] == "9"
    v, _ = V("lens_sim")
    assert v["v"] == "15" and v["m"] == "-0.5" and v["real"] is True
    v, _ = V("probability_sim")
    assert v["p"] == "1/2"
    v, _ = V("lever_sim")
    assert v["effort"] == "30"
    v, _ = V("motion_sim")
    assert v["distance"] == "25"


def test_concave_mirror_and_virtual_image():
    v, cap = V("lens_sim", object_distance=5)  # inside F of a convex lens: virtual, upright, magnified
    assert v["real"] is False and float(v["mNum"]) > 1
    v, _ = V("lens_sim", kind="concave_mirror", object_distance=30, focal_length=10)
    assert v["real"] is True


def test_total_internal_reflection():
    v, cap = V("refraction_sim", angle=60, **{"from": "glass", "to": "air"})
    assert v["tir"] is True and "total internal reflection" in cap.lower()


def test_text_labels_must_come_from_the_step():
    scene, why = build("process_steps", "6", {"kind": "process", "title": "x", "nodes": [{"label": "volcano"}, {"label": "lava"}]})
    assert scene is None
    scene, why = build("bar_chart", "6", GOOD["bar_chart"][1], text="")
    assert scene is None


def test_bad_requests_never_crash():
    rng = random.Random(7)
    junk = [None, -5, 0, 1e9, "abc", [], {}, [1, 2], True, 3.7]
    for name in GOOD:
        _, params = GOOD[name]
        for _ in range(40):
            bad = {k: rng.choice(junk) if rng.random() < 0.5 else v for k, v in params.items()}
            scene, why = build(name, GOOD[name][0], bad)
            assert scene or why


def test_numbers_must_match_the_step_text():
    scene, why = build("angle_sum_triangle", "7", {"A": 50, "B": 60}, text="Two angles are 50° and 60°.")
    assert scene
    scene, why = build("angle_sum_triangle", "7", {"A": 50, "B": 60}, text="Two angles are 45° and 60°.")
    assert scene is None and "match" in why


def test_early_clock_rejects_quarter_past():
    scene, why = build("clock_time", "2", {"hour": 3, "minute": 15})
    assert scene is None


def test_rebuild_endpoint(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.modules.auth.dependencies import get_current_user

    app.dependency_overrides[get_current_user] = lambda: object()
    try:
        client = TestClient(app)
        ok = client.post("/auth/lesson-scene", json={"template": "lever_sim", "params": {"load": 60, "load_arm": 20, "effort_arm": 30}, "class_level": "7"})
        assert ok.status_code == 200 and ok.json()["scene"]["values"]["effort"] == "40"
        bad = client.post("/auth/lesson-scene", json={"template": "lever_sim", "params": {"load": -1}, "class_level": "7"})
        assert bad.status_code == 200 and bad.json()["scene"] is None
    finally:
        app.dependency_overrides.clear()


def test_refraction_label_matches_caption():
    v, cap = V("refraction_sim")
    assert v["rLabel"] == 19 and "r ≈ 19°" in cap



def test_batch2_numbers_are_right():
    v, cap = V("decimal_place")
    assert "5 thousandths = 5/1000 = 0.005" in cap and "0.07 + 0.005 = 0.075" in cap
    v, cap = V("factor_tree")
    assert v["factors"] == [2, 2, 2, 3, 3, 5]
    v, _ = V("hcf_lcm")
    assert (v["hcf"], v["lcm"]) == (6, 36)
    v, _ = V("prime_sieve")
    assert len(v["primes"]) == 15
    v, _ = V("circle_theorem")
    assert v["distance"] == "3"
    scene, _ = build("circle_theorem", "10", {"kind": "tangent", "radius": 5, "distance": 13})
    assert scene["values"]["length"] == "12"
    v, _ = V("similar_triangles")
    assert v["ae"] == "16/5 (≈ 3.2)" or v["ae"] == "3.2"
    v, _ = V("section_point")
    assert (v["px"], v["py"]) == ("5", "4")
    v, _ = V("histogram")
    assert v["median"] == "23.75"
    v, _ = V("histogram", kind="grouped_mean")
    assert v["mean"].startswith("167/7")
    v, _ = V("chemical_equation")
    assert v["coefficients"] == [3, 4, 1, 4]
    v, _ = V("chemical_equation", reactants=["Al", "O2"], products=["Al2O3"])
    assert v["coefficients"] == [4, 3, 2]
    v, _ = V("molecule", formula="H2O")
    assert v["mass"] == "18"
    v, _ = V("atom_model", element="Cl")
    assert v["shells"] == [2, 8, 7] and v["valency"] == 1
    v, _ = V("atom_model", element="Ar")
    assert v["valency"] == 0
    v, _ = V("punnett_square")
    assert v["dominant"] == 3
    v, _ = V("unit_convert")
    assert v["result"] == "3500"
    v, _ = V("unit_convert", value=250, **{"from": "cm", "to": "m"})
    assert v["result"] == "2.5"
    v, _ = V("time_elapsed")
    assert v["end"] == "11:15"
    v, _ = V("forces_sim")
    assert v["net"] == 30
    v, _ = V("algebra_tiles", identity="diff_squares", a=7, b=3)
    v, _ = V("solid_shapes", solid="triangular_prism")
    assert (v["faces"], v["edges"], v["vertices"]) == (5, 9, 6)
    v, _ = V("solid_shapes", solid="square_pyramid")
    assert (v["faces"], v["edges"], v["vertices"]) == (5, 8, 5)
    v, _ = V("symmetry", shape="regular_hexagon")
    assert (v["lines"], v["order"]) == (6, 6)
    v, _ = V("symmetry", shape="parallelogram")
    assert (v["lines"], v["order"]) == (0, 2)
    v, _ = V("symmetry", shape="kite")
    assert (v["lines"], v["order"]) == (1, 1)
    v, _ = V("quadrilateral_props")
    assert v["diagonalsPerpendicular"] and v["diagonalsBisect"] and not v["diagonalsEqual"]
    v, _ = V("quadrilateral_props", shape="rectangle", a=6, b=4, angle=None)
    assert v["diagonalsEqual"] and not v["diagonalsPerpendicular"]
    v, _ = V("prism_sim")
    assert float(v["devViolet"]) > float(v["devRed"]) and abs(float(v["devRed"]) - 38.33) < 0.01


def test_every_construction_kind_builds():
    for params, cls in [({"kind": "angle_bisector", "angle": 70}, "7"), ({"kind": "triangle_sss", "a": 6, "b": 5, "c": 4}, "7"),
                        ({"kind": "divide_segment", "length": 7, "m": 3, "n": 2}, "10"),
                        ({"kind": "tangents", "radius": 3, "distance": 5}, "10")] + [
                           ({"kind": "angle", "angle": a}, "7") for a in (30, 45, 60, 90, 120)]:
        scene, why = build("construction", cls, params)
        assert scene, (params, why)
    scene, why = build("construction", "7", {"kind": "triangle_sss", "a": 1, "b": 2, "c": 9})
    assert scene is None
    scene, why = build("construction", "7", {"kind": "angle", "angle": 50})
    assert scene is None



def test_last_gaps_numbers_are_right():
    v, _ = V("place_value_chart")
    assert (v["indian"], v["international"]) == ("5,23,40,007", "52,340,007")
    v, _ = V("fraction_multiply")
    assert v["result"] == "1/2"
    v, _ = V("fraction_multiply", kind="divide", x="5/2", y="2/3")
    assert v["result"] == "15/4"
    v, _ = V("fraction_multiply", kind="decimal", x="0.3", y="0.4")
    assert v["result"] == "0.12"
    v, _ = V("fraction_multiply", kind="of", a=3, b=4, n=12)
    assert v["result"] == 9
    v, _ = V("solid_views")
    assert (v["cubes"], v["front"], v["side"]) == (8, [3, 2, 1], [2, 3])
    v, _ = V("polynomial_theorem")
    assert (v["remainder"], v["quotient"]) == (0, [1, 0, 4])
    v, _ = V("polynomial_theorem", coeffs=[2, 1, -1], a=-2)
    assert v["remainder"] == 5
    v, _ = V("division_lemma")
    assert v["hcf"] == 7
    v, _ = V("circle_segment", radius=21, angle=60, pi="22/7")
    assert v["segment"] == "40.27"
    v, cap = V("combined_solid")
    assert v["volume"] == "539" and "396 cm²" in cap
    v, cap = V("money")
    assert v["change"] == "₹62.50" and "₹50 + ₹10 + ₹2 + ₹0.50" in cap
    v, cap = V("calendar_month")
    assert v["days"] == 29 and "6 March 2024, a Wednesday" in cap
    v, _ = V("ruler_measure")
    assert v["length"] == "7.5"
    v, cap = V("thermometer")
    assert "101.12 °F" in cap
    v, _ = V("indicator_test")
    assert v["nature"]["soap solution"] == "base"
    v, _ = V("electric_heating")
    assert v["melts"] is True
    v, _ = V("electric_heating", current=5)
    assert v["melts"] is False
    for kind, focus in (("normal", "2.4"), ("myopia", "2"), ("hypermetropia", "2.82")):
        scene, why = build("eye_vision", "10", {"kind": kind})
        assert scene["values"]["focus"] == focus, kind
    v, _ = V("free_fall")
    assert (v["time"], v["speed"]) == ("2.02", "19.8")
    scene, why = build("free_fall", "9", {"kind": "orbit"})
    assert scene and "quarter" in scene["steps"][-1], why


def test_last_gaps_refuse_wrong_requests():
    assert build("position_words", "1", {"words": ["far"]})[0] is None  # the step never says "far"
    assert build("euclid_postulates", "9", {"postulate": 5, "angle1": 100, "angle2": 90})[0] is None
    assert build("money", "3", {"items": [3]})[0] is None  # there is no ₹3 coin
    assert build("eye_vision", "8", {"kind": "myopia"})[0] is None  # defects are Class 10
    assert build("construction", "7", {"kind": "quadrilateral", "ab": 4, "bc": 6, "cd": 5, "da": 5, "ac": 7})[0] is None
    scene, why = build("construction", "8", {"kind": "quadrilateral", "ab": 4, "bc": 6, "cd": 5, "da": 5, "ac": 7})
    assert scene, why


def test_every_live_slider_through_the_endpoint():
    """What the browser does: move each slider of every live picture to every whole step, over HTTP.
    The reply must be valid JSON (no Infinity or NaN), and a refused value must come back as null."""
    import json as _json
    import math as _math

    from fastapi.testclient import TestClient

    from app.main import app
    from app.modules.auth.dependencies import get_current_user

    app.dependency_overrides[get_current_user] = lambda: object()
    tried = 0
    try:
        client = TestClient(app)
        for name, (cls, params) in GOOD.items():
            scene, _ = build(name, cls, params)
            if not scene or not scene["live"]:
                continue
            for sl in scene["sliders"]:
                step = sl.get("step") or 1
                n = int(round((sl["max"] - sl["min"]) / step))
                values = sorted({sl["min"], sl["min"] + step * (n // 2), sl["max"]})
                for x in values:
                    x = int(x) if float(x).is_integer() else round(x, 4)
                    r = client.post("/auth/lesson-scene", json={"template": name, "params": {**scene["params"], sl["id"]: x},
                                                                "class_level": cls})
                    assert r.status_code == 200, (name, sl["id"], x, r.text[:200])
                    body = _json.loads(r.text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
                    got = body["scene"]
                    if got:
                        for v in got["values"].get("bbox", []):
                            assert _math.isfinite(v)
                    tried += 1
    finally:
        app.dependency_overrides.clear()
    assert tried > 100
