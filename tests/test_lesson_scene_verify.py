"""The tutor's words and the picture must agree: arithmetic, identity, number roles and results."""

import copy

import pytest

from app.services import lesson_scene as ls
from app.services.lesson_scene_verify import SPECS, fix_arith, scene_problems, verify_plan
from test_lesson_scene_all import GOOD, TEXT

# A realistic tutor step for every good case: every one must pass every check.
STEP = {
    "toggle_lockers": "There are 100 people and 100 lockers. Person 2 toggles every 2nd locker.",
    "factor_pairs": "The factors of 36 pair up, but 6 pairs with itself.",
    "square_tiles": "Add the first 5 odd numbers: 1 + 3 + 5 + 7 + 9 = 25, a square number.",
    "last_digit": "37 ends in 7. 7 × 7 = 49, so the square of 37 ends in 9.",
    "square_between": "Is 42 a square number? 42 is between 36 and 49, so it is not a perfect square.",
    "repeated_percent": "A village has 6250 people. It grows by 8% every year. After 2 years there are 7290.",
    "mean_level": "Ashok's marks are 20, 11, 21, 25, 23. The mean is 100 ÷ 5 = 20.",
    "diagonal_shapes": "Both diagonals are 8 cm and cross at right angles, so the shape is a square.",
    "scale_shape": "Similar shapes have the same shape but different sizes.",
    "power_ladder": "2^-2 has a negative power. Divide by 2 each time: 2^1 = 2, 2^0 = 1, 2^-1 = 1/2.",
    "solve_equation": "Solve 7(x + 7) = 4(3x + 6). Open the brackets: 7x + 49 = 12x + 24. So 25 = 5x and x = 5.",
    "percent_change": "Rehana got a 24% discount and paid ₹380. The marked price was ₹500.",
    "round_number": "Round 2,346 to the nearest hundred. It is closer to 2,300 than to 2,400.",
    "standard_form": "The distance is 149,600,000 km. In standard form it is 1.496 × 10⁸.",
    "recurring_decimal": "0.444... is a recurring decimal. It equals 4/9.",
    "compare_numbers": "9,990 is not bigger than 49,014. The second has a digit in the ten thousands place.",
    "process_steps": TEXT, "sort_groups": TEXT, "compare_two": TEXT, "parts_walkthrough": TEXT,
    "measure_compare": TEXT, "position_words": TEXT,
    "bar_chart": TEXT + " The mean is 7 and the total is 21.",
    "pictograph": TEXT + " Each picture stands for 2 fruits, so there are 18 fruits in all.",
    "pie_chart": TEXT,
    "formula": "The rectangle is 8 cm long and 5 cm wide. Area = length × width = 8 × 5 = 40 cm².",
    "place_value_blocks": "347 has 3 hundreds, 4 tens and 7 ones.",
    "array_multiply": "3 rows of 4 apples: 3 × 4 = 12 apples altogether.",
    "equal_share": "Share 14 sweets among 3 friends equally. Each gets 4, and 2 are left over.",
    "clock_time": "The clock shows half past 3, that is 3:30.",
    "money_count": "Two ₹10 notes and three ₹5 coins make ₹35 in all.",
    "growing_pattern": "The pattern starts at 2 and we add 3 each time: 2, 5, 8, 11, 14.",
    "fraction_op": "Add the fractions 1/2 + 1/3. The LCM of 2 and 3 is 6, so 3/6 + 2/6 = 5/6.",
    "percent_grid": "25% means 25 out of 100, which is 1/4.",
    "ratio_bar": "Share ₹20 in the ratio 2 : 3. One part is 4, so 8 and 12.",
    "balance_equation": "Solve the equation 2x + 3 = 11. Take 3 from both sides: 2x = 8, so x = 4.",
    "function_graph": "The graph of y = x² - 5x + 6 cuts the x-axis at 2 and 3.",
    "angle_sum_triangle": "A triangle has angles 50° and 60°. The third angle is 180 - 50 - 60 = 70°.",
    "parallel_angles": "Two parallel lines are cut by a transversal at 65°; the co-interior angle is 115°.",
    "pythagoras_squares": "In a right triangle with sides 3 cm and 4 cm, 3² + 4² = 25, so the hypotenuse is 5 cm.",
    "circle_sectors": "A circle of radius 7 cm is cut into 8 pieces. Its area is 22/7 × 7 × 7 = 154 cm².",
    "cuboid_cubes": "A cuboid is 4 cm long, 3 cm wide and 2 cm high. Volume = 4 × 3 × 2 = 24 cm³.",
    "coordinate_points": "Plot the points A(0, 0) and B(3, 4). The distance AB is 5.",
    "trig_ratios": "In the triangle, the opposite side is 3 and the adjacent side is 4, so the hypotenuse is 5 and tan = 3/4.",
    "exponent_repeat": "2 to the power 5 means 2 × 2 × 2 × 2 × 2 = 32.",
    "motion_sim": "A car starts from rest with acceleration 2 m/s² for 5 s. Distance = ½ × 2 × 5² = 25 m.",
    "refraction_sim": "Light goes from air into glass at an angle of incidence of 30°. The angle of refraction is about 19°.",
    "reflection_sim": "A ray hits the mirror with angle of incidence 40°, so the angle of reflection is 40°.",
    "circuit_sim": "A 12 V battery is joined to 2 Ω and 4 Ω in parallel. The total resistance is 4/3 Ω and the current is 9 A.",
    "particles_sim": "In a liquid the particles slide past each other.",
    "wave_sim": "This wave has frequency 4 Hz and amplitude 2 cm.",
    "lens_sim": "A convex lens has focal length 10 cm and the object is placed at 30 cm. The image distance is 15 cm and the magnification is -0.5.",
    "probability_sim": "Roll a die 100 times. The chance of an even number is 1/2.",
    "lever_sim": "A lever lifts a load of 60 N with load arm 20 cm and effort arm 40 cm, so the effort needed is 30 N.",
    "ph_scale": "Lemon juice has pH 3, so it is an acid.",
    "geometry_basics": "A point, a line segment, a ray and a line are the basic shapes.",
    "angle_types": "An angle of 120° is an obtuse angle.",
    "shape_sides": "A hexagon has 6 sides, and the sum of its interior angles is 720°.",
    "symmetry": "A rectangle has 2 lines of symmetry when you fold it.",
    "solid_shapes": "A cube has 6 faces, 12 edges and 8 vertices.",
    "quadrilateral_props": "A rhombus has all sides 5 cm and its diagonals cut at right angles.",
    "congruent_triangles": "Two triangles with two sides 5 and 6 and the included angle 50° are congruent by SAS.",
    "circle_theorem": "A chord of length 8 cm is in a circle of radius 5 cm. Its distance from the centre is 3 cm.",
    "construction": "Construct the perpendicular bisector of a line segment of 8 cm with a compass.",
    "similar_triangles": "In triangle ABC, AB = 10 and AC = 8. DE is parallel to BC with AD = 4, so AE = 3.2.",
    "heights_distances": "From 20 m away, the angle of elevation of the top of a tower is 60°. Its height is 20√3 ≈ 34.64 m.",
    "section_point": "The point dividing (1, 2) and (7, 5) in the ratio 2 : 1 is (5, 4).",
    "shadow_sim": "A 2 m pole with the sun at 45° casts a shadow 2 m long.",
    "factor_tree": "Break 360 into prime factors: 360 = 2 × 2 × 2 × 3 × 3 × 5.",
    "hcf_lcm": "For 12 and 18, the HCF is 6 and the LCM is 36.",
    "prime_sieve": "Cross out multiples to find the prime numbers up to 50.",
    "divisibility": "7425 is divisible by 9 because 7 + 4 + 2 + 5 = 18.",
    "decimal_place": "In 0.075 the 7 is in the hundredths place.",
    "rational_line": "Mark the rational number -7/3 on the number line.",
    "sqrt_spiral": "√5 is about 2.24 on the square root spiral.",
    "algebra_tiles": "(a + b)² = a² + 2ab + b²; with a = 5 and b = 3 it is 64.",
    "matchstick_pattern": "A row of 4 squares needs 13 matchsticks: the rule is 3n + 1.",
    "histogram": "Draw the ogive for the classes 0-10, 10-20, ... with frequencies 5, 8, 12, 6 and 4. The median is 23.75.",
    "unit_convert": "3.5 km = 3.5 × 1000 = 3500 m.",
    "time_elapsed": "The film starts at 9:40 and lasts 95 minutes, so it ends at 11:15.",
    "cube_number": "4³ means a cube of 4 × 4 × 4 = 64 small cubes.",
    "atom_model": "Sodium has atomic number 11 and valency 1.",
    "periodic_table": "Going down group 2 of the periodic table, atoms like magnesium grow bigger.",
    "chemical_equation": "Iron reacts with steam (water): 3Fe + 4H₂O → Fe₃O₄ + 4H₂.",
    "molecule": "Ethene, C2H4, has a double bond. Its molecular mass is 28.",
    "solar_system": "Mars is the fourth planet from the Sun.",
    "magnet_field": "Iron filings show the field lines around a bar magnet.",
    "forces_sim": "A box is pulled with forces 20 N and 50 N in opposite directions, so the net force is 30 N.",
    "friction_sim": "A ball rolls farther on ice than on wood or sand because there is less friction.",
    "heat_transfer": "In the day the land heats up faster, so a sea breeze blows.",
    "prism_sim": "White light enters a prism at an angle of incidence of 48° and splits into colours.",
    "punnett_square": "Cross Tt with Tt: the ratio of tall to short is 3 : 1.",
    "place_value_chart": "In the Indian place value chart 52340007 is 5,23,40,007.",
    "fraction_multiply": "Multiply 2/3 × 3/4 = 6/12 = 1/2.",
    "solid_views": "Look at the top, front and side views of this stack of 8 cubes.",
    "polynomial_theorem": "Find the remainder when p(x) = x³ - 3x² + 4x - 12 is divided by x - 3. p(3) = 27 - 27 + 12 - 12 = 0, so the remainder is 0.",
    "euclid_postulates": "Euclid's fifth postulate: the angles 70° and 80° add to less than 180°, so the lines meet.",
    "division_lemma": "Use Euclid's division lemma: 455 = 42 × 10 + 35, 42 = 35 × 1 + 7, 35 = 7 × 5 + 0. So the HCF is 7.",
    "trig_identity": "Check sin²A + cos²A = 1 at A = 30°.",
    "circle_segment": "A circle has radius 10 cm and a 90° sector. The area of the minor segment is 28.5 cm².",
    "combined_solid": "A cylinder of radius 3.5 cm and height 10 cm has a cone of height 12 cm on top. The total volume is 539 cm³.",
    "money": "A toy costs ₹37.50 and you pay with a ₹100 note. The change is ₹62.50.",
    "calendar_month": "February 2024 has 29 days. 10 February plus 25 days is 6 March.",
    "ruler_measure": "The pencil starts at 2 cm and ends at 9.5 cm on the ruler, so its length is 7.5 cm.",
    "thermometer": "The clinical thermometer reads 38.4 °C, so the child has a fever.",
    "indicator_test": "Test lemon juice, soap solution and sugar solution with litmus.",
    "electric_heating": "A current of 8 A flows through a fuse rated 5 A, so the fuse melts.",
    "eye_vision": "With myopia the image forms in front of the retina; a concave lens corrects it.",
    "free_fall": "A stone is dropped from a height of 20 m. It takes about 2.02 s to fall.",
    "allotropes": "Fullerene, C-60, is a ball of 60 carbon atoms.",
    "natural_phenomena": "Lightning is a big spark between charged clouds and the ground.",
    "bar_model": "Ravi got 9 marks and Asha got 7. Ravi got 9 - 7 = 2 more marks.",
    "bio_figure": "A plant cell has a cell wall outside the cell membrane, and a large vacuole.",
    "mirror_image": "In a concave mirror, an object close to the mirror gives an upright, bigger image. A far object gives an upside-down, smaller image.",
}


def scene_for(name, text=None):
    cls, params = GOOD[name]
    scene, why = ls.build_scene_verbose({"template": name, "params": params}, cls, text or STEP[name])
    assert scene, f"{name}: {why}"
    return scene


def test_every_template_has_checking_rules():
    missing = sorted(set(ls.TEMPLATES) - set(SPECS))
    assert not missing, f"no SPECS rules for {missing}"


def test_every_template_names_what_it_shows():
    """Every template outside the label-checked word scenes links its picture to the step's words."""
    bare = [n for n, s in SPECS.items() if not s.ident and not s.facts and not s.check
            and not ls.TEMPLATES[n].needs_text and not ls.TEMPLATES[n].grounded]
    assert not bare, f"templates with no link to the step text: {bare}"


@pytest.mark.parametrize("name", sorted(GOOD))
def test_real_step_passes(name):
    scene = scene_for(name)
    problems, fixes = scene_problems(scene, STEP[name])
    assert not problems, f"{name}: {problems}"
    assert not fixes, f"{name}: {[(f.fact.key, f.stated, f.expected) for f in fixes]}"


@pytest.mark.parametrize("name", sorted(GOOD))
def test_real_step_arithmetic_is_true(name):
    text, fixes, left = fix_arith(STEP[name])
    assert not fixes and not left, f"{name}: {fixes} {left}"


WRONG_IDENTITY = {
    "molecule": "Methane, CH4, has four single bonds.",
    "atom_model": "Magnesium has atomic number 12.",
    "solid_shapes": "A cylinder has 2 flat faces and one curved surface.",
    "chemical_equation": "Magnesium burns in oxygen to give magnesium oxide.",
    "eye_vision": "With hypermetropia, near objects look blurred.",
    "allotropes": "Diamond is very hard.",
    "heat_transfer": "Heat moves along a metal spoon by conduction.",
    "construction": "Construct an angle bisector of 60°.",
    "punnett_square": "Cross TT with tt.",
    "combined_solid": "A frustum of a cone is cut from the cone.",
    "solar_system": "Jupiter is the biggest planet.",
    "formula": "The circle has radius 8 cm and width 5 cm.",
}


@pytest.mark.parametrize("name", sorted(WRONG_IDENTITY))
def test_picture_of_something_else_is_caught(name):
    cls, params = GOOD[name]
    scene, why = ls.build_scene_verbose({"template": name, "params": params}, cls, "")
    assert scene, why
    problems, _ = scene_problems(scene, WRONG_IDENTITY[name])
    assert problems, f"{name}: should not match {WRONG_IDENTITY[name]!r}"


def test_number_in_the_wrong_role_is_caught():
    # The radius is 5 and the chord 8 in the picture; the text swaps them.
    cls, params = GOOD["circle_theorem"]
    scene, _ = ls.build_scene_verbose({"template": "circle_theorem", "params": params}, cls, "")
    problems, _ = scene_problems(scene, "A chord of length 5 cm is in a circle of radius 8 cm.")
    assert any("radius" in p for p in problems)
    # Length and width swapped against the formula picture.
    cls, params = GOOD["formula"]
    scene, _ = ls.build_scene_verbose({"template": "formula", "params": params}, cls, "")
    problems, _ = scene_problems(scene, "The rectangle has length 5 cm and width 8 cm.")
    assert problems
    # The lens: object distance and focal length swapped.
    cls, params = GOOD["lens_sim"]
    scene, _ = ls.build_scene_verbose({"template": "lens_sim", "params": params}, cls, "")
    problems, _ = scene_problems(scene, "A convex lens has focal length 30 cm and the object is placed at 10 cm.")
    assert problems


def test_wrong_result_is_found():
    scene = scene_for("hcf_lcm")
    _, fixes = scene_problems(scene, "For 12 and 18, the HCF is 3 and the LCM is 36.")
    assert [(f.fact.key, f.stated) for f in fixes] == [("hcf", "3")]
    scene = scene_for("molecule")
    _, fixes = scene_problems(scene, "Ethene, C2H4, has molecular mass 26.")
    assert fixes and fixes[0].plain


def test_yes_no_results_are_checked():
    scene = scene_for("divisibility")
    problems, _ = scene_problems(scene, "7425 is not divisible by 9.")
    assert problems
    scene = scene_for("electric_heating")
    problems, _ = scene_problems(scene, "A current of 8 A flows through a fuse rated 5 A, so the fuse does not melt.")
    assert problems
    scene = scene_for("punnett_square")
    problems, _ = scene_problems(scene, "Cross Tt with Tt: the ratio is 1 : 1.")
    assert problems


@pytest.mark.parametrize("text,fixed", [
    ("So 5 + 3 = 8, and 8 × 2 = 15.", "So 5 + 3 = 8, and 8 × 2 = 16."),
    ("0.3 × 0.4 = 1.2.", "0.3 × 0.4 = 0.12."),
    ("Area = 12 × 5 = 50 cm².", "Area = 12 × 5 = 60 cm²."),
    ("1/2 + 1/3 = 2/5", "1/2 + 1/3 = 5/6"),
    ("5 cm × 4 cm = 24 cm².", "5 cm × 4 cm = 20 cm²."),
    ("Total = ₹250 + ₹120 = ₹380.", "Total = ₹250 + ₹120 = ₹370."),
])
def test_wrong_final_results_are_corrected(text, fixed):
    assert fix_arith(text)[0] == fixed


@pytest.mark.parametrize("text", [
    "2x + 3 = 7", "x² - 5x + 6 = 0", "p(2) = 2³ - 8 = 0", "7 ÷ 3 = 2 remainder 1", "π × 7 × 7 = 154",
    "3.14 × 5² = 78.5", "π × 7 × 7 ≈ 153.9", "455 = 42 × 10 + 35", "6 × 72 = 432 = 24 × 18", "1 km = 1000 m",
    "Speed = 100 km / 2 h = 50 km/h", "a = 3, b = 4, so c = √(9 + 16) = 5", "10 / 3 = 3.33", "2:30 = 150 minutes",
    "Class 7 = Grade 7", "Simple interest = 1000 × 5 × 2 / 100 = ₹100",
])
def test_correct_or_algebra_lines_are_left_alone(text):
    assert fix_arith(text) == (text, [], [])


def test_a_wrong_middle_step_is_not_patched():
    """Changing a middle result would break the next link, so the step is flagged instead."""
    text, fixes, left = fix_arith("4 × 6 = 25 = 5 × 5")
    assert not fixes and left


def _plan(name, explain, answer="ok"):
    cls, params = GOOD[name]
    scene, why = ls.build_scene_verbose({"template": name, "params": params}, cls, STEP[name])
    assert scene, why
    return cls, {"steps": [{"title": "t", "explain": explain, "example": "", "reteach": "",
                            "check": {"question": "q", "answer": answer}, "scene": copy.deepcopy(scene)}]}


def test_verify_plan_keeps_a_true_step():
    cls, plan = _plan("hcf_lcm", STEP["hcf_lcm"])
    plan, notes = verify_plan(plan, cls)
    assert plan["steps"][0].get("scene") and not notes


def test_verify_plan_corrects_a_plain_wrong_result():
    cls, plan = _plan("hcf_lcm", "For 12 and 18, the HCF is 3 and the LCM is 36.")
    plan, notes = verify_plan(plan, cls)
    step = plan["steps"][0]
    assert "HCF is 6" in step["explain"] and step.get("scene"), notes


def test_verify_plan_drops_a_picture_after_polish_changed_the_numbers():
    cls, plan = _plan("circle_theorem", "A chord of length 6 cm is in a circle of radius 5 cm.")
    plan, notes = verify_plan(plan, cls)
    assert not plan["steps"][0].get("scene") and notes


def test_verify_plan_fixes_arithmetic_and_keeps_the_scene():
    cls, plan = _plan("cuboid_cubes", "A cuboid is 4 cm long, 3 cm wide and 2 cm high. Volume = 4 × 3 × 2 = 20 cm³.")
    plan, notes = verify_plan(plan, cls)
    step = plan["steps"][0]
    assert "= 24 cm³" in step["explain"] and step.get("scene"), notes


def test_verify_plan_flags_unfixable_arithmetic():
    cls, plan = _plan("hcf_lcm", "For 12 and 18, the HCF is 6. Check: 4 × 6 = 25 = 5 × 5.")
    plan, notes = verify_plan(plan, cls)
    step = plan["steps"][0]
    assert step.get("unverified") and not step.get("scene")


def test_verify_plan_asks_the_model_once_and_rechecks(monkeypatch):
    cls, plan = _plan("hcf_lcm", "For 12 and 18, the HCF is 6. Check: 4 × 6 = 25 = 5 × 5.")
    good = '{"explain": "For 12 and 18, the HCF is 6. Check: 4 × 6 = 24 = 4 × 6.", "example": "", "reteach": ""}'
    plan, notes = verify_plan(plan, cls, complete=lambda *a, **k: good)
    step = plan["steps"][0]
    assert "24 = 4 × 6" in step["explain"] and step.get("scene") and not step.get("unverified")


def test_verify_plan_never_raises_on_odd_input():
    plan = {"steps": [{"explain": None, "check": {"question": "", "answer": ""}, "scene": {"template": "nope", "params": {}}}]}
    plan, notes = verify_plan(plan, "7")
    assert "scene" not in plan["steps"][0]


# --- The lesson pipeline --------------------------------------------------------------------------

import json  # noqa: E402

import app.services.topic_lesson as tl  # noqa: E402


def _cached_step(explain, scene=None):
    st = {"title": "HCF", "explain": explain, "example": "", "reteach": "", "figures": [],
          "check": {"type": "recall", "question": "What is the HCF of 12 and 18?", "answer": "6"}}
    if scene:
        st["scene"] = scene
    return st


def _cache(monkeypatch, plan):
    tl._mem.clear()
    monkeypatch.setattr(tl, "_load", lambda key: tl._mem.get(key))
    monkeypatch.setattr(tl, "_save", lambda key, data: tl._mem.__setitem__(key, data))
    key = tl._cache_key("u1", __import__("hashlib").sha1("HCF\nsrc".encode()).hexdigest()[:16])
    tl._mem[key] = {"plan": plan, "warnings": [], "topic": "HCF", "polished": True, "deepened": True}
    return key


ARGS = dict(upload_id="u1", topic_title="HCF", chapter_name="c", subject_name="Mathematics",
            class_level="6", figure_keys=set())


def test_cached_plan_gets_pictures_once(monkeypatch):
    key = _cache(monkeypatch, {"steps": [_cached_step("For 12 and 18, the HCF is 6 and the LCM is 36.")]})
    calls = []

    def fake(messages, **kw):
        calls.append(messages[0]["content"][:40])
        assert "hcf_lcm" in messages[0]["content"] and "chemical_equation" not in messages[0]["content"]
        return json.dumps({"scenes": [{"step": 1, "scene": {"template": "hcf_lcm", "params": {"a": 12, "b": 18}}}]})

    plan, notes = tl.plan_topic("src", **ARGS, complete=fake)
    assert plan["steps"][0]["scene"]["template"] == "hcf_lcm", notes
    assert tl._mem[key]["scene_pass"] == tl.SCENE_PASS
    again, _ = tl.plan_topic("src", **ARGS, complete=fake)
    assert again == plan and len(calls) == 1


def test_cached_picture_that_disagrees_is_dropped(monkeypatch):
    scene, _ = ls.build_scene_verbose({"template": "hcf_lcm", "params": {"a": 12, "b": 18}}, "6", "")
    _cache(monkeypatch, {"steps": [_cached_step("For 12 and 20, the HCF is 4.", scene)]})
    plan, notes = tl.plan_topic("src", **ARGS, complete=lambda *a, **k: "{}")
    assert "scene" not in plan["steps"][0], notes


def test_scene_pass_that_fails_is_retried_next_open(monkeypatch):
    key = _cache(monkeypatch, {"steps": [_cached_step("For 12 and 18, the HCF is 6.")]})

    def down(*a, **k):
        raise RuntimeError("429")

    plan, notes = tl.plan_topic("src", **ARGS, complete=down)
    assert plan and "scene_pass" not in tl._mem[key]


def test_picture_of_the_practice_question_is_dropped():
    """The live planner drew 4 x 3 for a step whose only numbers were in its question."""
    scene, _ = ls.build_scene_verbose({"template": "hcf_lcm", "params": {"a": 12, "b": 18}}, "6", "")
    step = {"title": "t", "explain": "The HCF is the biggest number that divides both numbers.", "example": "",
            "reteach": "", "check": {"question": "Find the HCF of 12 and 18.", "answer": "6"}, "scene": scene}
    plan, notes = verify_plan({"steps": [step]}, "6")
    assert "scene" not in plan["steps"][0], notes


def test_new_figures_and_bar_models():
    cases = [
        ("bar_model", "3", {"kind": "part_whole", "parts": [{"label": "red balls", "value": 25}, {"label": "blue balls", "value": "?"}],
                            "total": 60, "total_label": "balls"}, "A box has 60 balls. 25 are red balls and the rest are blue balls.", "35"),
        ("bar_model", "4", {"kind": "equal_groups", "groups": 6, "each": "?", "total": 48, "unit": "₹"}, "₹48 is shared equally among 6 children.", "8"),
        ("bar_model", "5", {"kind": "fraction_of", "total": 40, "numerator": 3, "denominator": 5}, "Find 3/5 of 40.", "24"),
    ]
    for name, cls, params, text, result in cases:
        scene, why = ls.build_scene_verbose({"template": name, "params": params}, cls, text)
        assert scene and scene["values"]["result"] == result, why
    bad = [
        ("bar_model", "3", {"kind": "part_whole", "parts": [{"label": "red balls", "value": 25}, {"label": "blue balls", "value": "?"}],
                            "total": 60}, "A box has 50 balls. 25 are red balls and the rest are blue balls."),  # 60 not in text
        ("bar_model", "3", {"kind": "part_whole", "parts": [{"label": "red", "value": 70}, {"label": "blue", "value": "?"}], "total": 60},
         "60 balls, 70 red, the rest blue."),  # parts bigger than the total
        ("bio_figure", "8", {"kind": "animal_cell"}, "Plants make food by photosynthesis."),  # not about a cell
        ("bio_figure", "6", {"kind": "neuron"}, "A neuron has dendrites and an axon."),  # too early
        ("bio_figure", "8", {"kind": "plant_cell"}, "Cells are the building blocks of life."),  # names no part
    ]
    for name, cls, params, text in bad:
        scene, why = ls.build_scene_verbose({"template": name, "params": params}, cls, text)
        assert scene is None, (params, text)
    heart, _ = ls.build_scene_verbose({"template": "bio_figure", "params": {"kind": "heart"}}, "10",
                                      "The right ventricle pumps blood to the lungs.")
    assert "pulmonary artery to the lungs" in heart["steps"][2] and heart["values"]["review"]


def test_true_scale_options():
    even, _ = ls.build_scene_verbose({"template": "solar_system", "params": {}}, "6", "")
    true, _ = ls.build_scene_verbose({"template": "solar_system", "params": {"scale": "true"}}, "6", "")
    assert "Not to scale" in even["steps"][-1] and "Distances to scale" in true["steps"][-1]
    wide, _ = ls.build_scene_verbose({"template": "prism_sim", "params": {"angle": 48}}, "10", "")
    real, _ = ls.build_scene_verbose({"template": "prism_sim", "params": {"angle": 48, "spread": "true"}}, "10", "")
    assert wide["values"]["devRed"] == real["values"]["devRed"] == "38.33"  # same physics, only the drawing differs


# --- Found by the live planner run (scripts/eval/scene_live_eval.py, 2026-12-18) ----------------------


def _one(name, cls, params, explain, question="q", answer="a"):
    scene, why = ls.build_scene_verbose({"template": name, "params": params}, cls, explain + " " + question + " " + answer)
    assert scene, why
    step = {"title": "t", "explain": explain, "example": "", "reteach": "",
            "check": {"question": question, "answer": answer}, "scene": scene}
    return verify_plan({"steps": [step]}, cls)


def test_formula_picture_solves_for_what_the_step_finds():
    """The step found the current; the planner drew V = I x R. The picture must be I = V / R."""
    text = ("Let us find the current in a simple circuit. We have a 12 V battery and a 4 Ω resistor. We want to find "
            "the current, I. We use the formula I = V / R. We put in the numbers: I = 12 / 4. We divide 12 by 4. "
            "The answer is 3 A. So the current is 3 amperes.")
    plan, notes = _one("formula", "10", {"formula": "ohms_law_v", "I": 3, "R": 4}, text)
    sc = plan["steps"][0].get("scene")
    assert sc and sc["params"]["formula"] == "ohms_law_i" and sc["values"]["result"] == "3", notes


def test_formula_picture_for_another_quantity_without_a_swap_is_dropped():
    text = "A rectangle has area 40 cm² and length 8 cm. Find the width: 40 ÷ 8 = 5 cm."
    plan, notes = _one("formula", "7", {"formula": "rectangle_area", "l": 8, "w": 5}, text)
    assert "scene" not in plan["steps"][0], notes


def test_formula_picture_in_the_right_direction_is_kept():
    text = "A rectangle is 8 cm long and 5 cm wide. Find the area: 8 × 5 = 40 cm²."
    plan, notes = _one("formula", "7", {"formula": "rectangle_area", "l": 8, "w": 5}, text)
    assert plan["steps"][0].get("scene"), notes


def test_refraction_from_air_need_not_say_air():
    text = ("Glass has a refractive index of 1.5. This number tells us how much light bends. In our example, the angle "
            "of incidence is 30 degrees. The angle of refraction comes out to be about 19 degrees.")
    plan, notes = _one("refraction_sim", "10", {"angle": 30, "from": "air", "to": "glass"}, text)
    assert plan["steps"][0].get("scene"), notes


def test_breadth_is_the_rectangle_width():
    scene, why = ls.build_scene_verbose({"template": "rect_area_grid", "params": {"length": 8, "breadth": 5}}, "6",
                                        "For our 8 cm by 5 cm rectangle, we multiply 8 by 5.")
    assert scene and scene["values"]["area"] == 40, why


def test_factor_tree_needs_prime_factors_in_the_step():
    text = "For 12, the factors are 1, 2, 3, 4, 6, and 12. For 18, the factors are 1, 2, 3, 6, 9, and 18."
    plan, notes = _one("factor_tree", "6", {"number": 12}, text)
    assert "scene" not in plan["steps"][0], notes


def test_formula_takes_the_textbook_letter():
    """Live run: the planner wrote b (breadth) for the rectangle's width."""
    scene, why = ls.build_scene_verbose({"template": "formula", "params": {"formula": "rectangle_area", "l": 6, "b": 4, "unit": "m"}},
                                        "6", "For a room 6 m long and 4 m wide, multiply 6 by 4. This gives 24.")
    assert scene and scene["values"]["result"] == "24" and scene["params"]["w"] == 4, why


def test_formula_picture_of_a_backwards_example_is_dropped():
    """Local app, Class 8 Area, step 6: the example finds the height from the area; the picture computed the area."""
    explain = ("You can find a missing side. You need the area and one side. A median splits the triangle into two "
               "equal areas.")
    cls = "8"
    scene, why = ls.build_scene_verbose({"template": "formula", "params": {"formula": "triangle_area", "b": 10, "h": 3}},
                                        cls, explain + " If area is 15 and base is 10, height is 3.")
    assert scene, why
    step = {"title": "t", "explain": explain, "example": "If area is 15 and base is 10, height is 3.", "reteach": "",
            "check": {"question": "If a triangle has area 20 and base 10, what is the height?", "answer": "4 units"},
            "scene": scene}
    plan, notes = verify_plan({"steps": [step]}, cls)
    assert "scene" not in plan["steps"][0], notes


def test_forward_example_keeps_its_formula_picture():
    scene, why = ls.build_scene_verbose({"template": "formula", "params": {"formula": "triangle_area", "b": 10, "h": 3}},
                                        "8", "A triangle has base 10 cm and height 3 cm. Area = 1/2 × 10 × 3 = 15 cm².")
    step = {"title": "t", "explain": "A triangle has base 10 cm and height 3 cm. Area = 1/2 × 10 × 3 = 15 cm².",
            "example": "", "reteach": "", "check": {"question": "q", "answer": "a"}, "scene": scene}
    plan, notes = verify_plan({"steps": [step]}, "8")
    assert plan["steps"][0].get("scene"), notes


# --- Found in the local app, Class 8 Science "5. Exploring Forces" (2026-12-18) ------------------------


def test_spring_balance_step_gets_no_ruler():
    explain = ("We use a spring balance to measure weight. It has a spring and a scale. Between 0 and 1 N, there are 5 "
               "small marks. So, one small mark is 1 divided by 5. That is 0.2 N.")
    example = "If the pointer is at the 3rd small mark, the weight is 0.6 N."
    scene, why = ls.build_scene_verbose({"template": "ruler_measure", "params": {"start": 0, "end": 0.6}}, "8", explain + " " + example)
    if scene:
        step = {"title": "t", "explain": explain, "example": example, "reteach": "",
                "check": {"question": "q", "answer": "a"}, "scene": scene}
        plan, notes = verify_plan({"steps": [step]}, "8")
        assert "scene" not in plan["steps"][0], notes


def test_heart_is_a_muscle_is_not_a_circulation_lesson():
    text = ("Your jaw muscles help you chew food. Your heart is a muscle that squeezes to push blood around your body. "
            "How does muscular force help your heart? It pumps blood through the body.")
    scene, why = ls.build_scene_verbose({"template": "bio_figure", "params": {"kind": "heart"}}, "8", text)
    assert scene is None, why


def test_balloon_picture_needs_balloons_in_the_step():
    ruler = ("When you rub a plastic ruler on cloth, it gets charged. If you bring the ruler near small paper pieces, "
             "they jump to it. This is electrostatic force.")
    balloons = "Rub two balloons with wool. Hang them. They move away from each other. Like charges repel."
    for text, keep in ((ruler, False), (balloons, True)):
        scene, why = ls.build_scene_verbose({"template": "natural_phenomena", "params": {"kind": "charging"}}, "8", text)
        assert scene, why
        step = {"title": "t", "explain": text, "example": "", "reteach": "", "check": {"question": "q", "answer": "a"}, "scene": scene}
        plan, notes = verify_plan({"steps": [step]}, "8")
        assert bool(plan["steps"][0].get("scene")) == keep, notes


def test_main_plan_prompt_leaves_pictures_to_the_scene_pass(monkeypatch):
    """Local app, Class 8 "Fractions in Disguise": with the picture guide in the main plan prompt, a long
    topic's request went over Groq's limit (HTTP 413) and the student got no lesson."""
    from app.services import topic_lesson as tl
    monkeypatch.setattr(tl, "_load", lambda key: None)
    monkeypatch.setattr(tl, "_save", lambda key, data: None)
    seen = []

    def complete(messages, **kw):
        seen.append(messages[0]["content"])
        raise RuntimeError("stop after the first call")

    with pytest.raises(RuntimeError):
        tl.plan_topic("Some topic text " * 40, upload_id="1", topic_title="T", chapter_name="C",
                      subject_name="Mathematics", class_level="8", figure_keys=set(), complete=complete)
    assert "Templates (Classes)" not in seen[0] and '"scene"' not in seen[0]


# --- mirror_image: spherical mirrors without numbers (Class 8 "Light: Mirrors and Lenses", 2026-12-18) ---


def test_mirror_images_follow_the_mirror_formula():
    concave, why = ls.build_scene_verbose({"template": "mirror_image", "params": {"mirror": "concave", "show": "images"}}, "8",
                                          "In a concave mirror a close object gives an upright, bigger image; far away the image is upside down.")
    assert concave, why
    (xn, hn), (xf, hf) = concave["values"]["near"], concave["values"]["far"]
    f, h = 3.0, 1.2
    for d, (x, hi) in ((1.8, (xn, hn)), (9.0, (xf, hf))):  # 1/v + 1/u = 1/f, u = −d, f = −3; behind the mirror is +x
        v = x
        assert abs(1 / v + 1 / -d - 1 / -f) < 1e-9 and abs(hi / h - (-v / -d)) < 1e-9
    assert xn > 0 and hn > h and xf < 0 and hf < 0  # near: behind, upright, bigger; far: in front, inverted
    convex, why = ls.build_scene_verbose({"template": "mirror_image", "params": {"mirror": "convex", "show": "images"}}, "8",
                                         "A convex mirror always gives an upright and smaller image.")
    (xn, hn), (xf, hf) = convex["values"]["near"], convex["values"]["far"]
    assert 0 < xn < 3 and 0 < xf < 3 and 0 < hf < hn < 1.6


def test_mirror_picture_needs_the_mirror_named_and_images_talked_about():
    cases = [({"mirror": "convex", "show": "shape"}, "A concave mirror curves inwards."),  # convex not said
             ({"mirror": "both", "show": "shape"}, "A concave mirror curves inwards."),
             ({"mirror": "concave", "show": "images"}, "A concave mirror curves inwards like a bowl."),  # no image talk
             ({"mirror": "both", "show": "images"}, "A concave mirror makes different images."),  # convex not said
             ({"mirror": "flat", "show": "shape"}, "A flat mirror.")]
    for params, text in cases:
        scene, why = ls.build_scene_verbose({"template": "mirror_image", "params": params}, "8", text)
        assert scene is None and why, params
    early, why = ls.build_scene_verbose({"template": "mirror_image", "params": {"mirror": "concave", "show": "shape"}}, "6",
                                        "A concave mirror curves inwards.")
    assert early is None


def test_side_view_step_keeps_its_mirror_picture():
    explain = ("How do you tell them apart? Place the mirrors on a table. If the shiny surface dips in the middle, it is "
               "concave. If it bulges in the middle, it is convex.")
    scene, why = ls.build_scene_verbose({"template": "mirror_image", "params": {"mirror": "both", "show": "shape"}}, "8", explain)
    assert scene, why
    step = {"title": "t", "explain": explain, "example": "", "reteach": "", "check": {"question": "q", "answer": "a"}, "scene": scene}
    plan, notes = verify_plan({"steps": [step]}, "8")
    assert plan["steps"][0].get("scene"), notes


def test_both_mirrors_ray_diagram_for_a_comparison_step():
    text = ("Put a concave and a convex mirror side by side. Place a toy close, then move it farther away. Watch the "
            "size and direction of the images.")
    scene, why = ls.build_scene_verbose({"template": "mirror_image", "params": {"mirror": "both", "show": "images"}}, "8", text)
    assert scene, why
    v = scene["values"]
    assert v["near"][0] > 0 and v["near"][1] > 1.2 and v["far"][1] < 0  # concave
    assert 0 < v["convexFar"][1] < v["convexNear"][1] < 1.6  # convex: upright, smaller, smaller still
