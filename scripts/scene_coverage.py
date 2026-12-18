"""Which syllabus topics (Classes 1-10, maths + science) have a checked lesson picture?

Run from ai-tutor-backend:  .venv/bin/python scripts/scene_coverage.py [--gaps]

Each topic gets the best of:
  dedicated  a template built for the idea itself (numbers checked, often with sliders or a simulation)
  diagram    only the word templates fit (process / cycle / food chain, sort, compare, parts)
  gap        no picture yet, or only a weak fit
A rule matches when its keyword is in the topic name (lower case) and the template allows that class.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.lesson_scene import TEMPLATES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "app" / "services"
ONTOLOGIES = {
    "maths": ROOT / "math_lesson" / "topic_ontology_v2.json",
    "science": ROOT / "science_experiment" / "science_topic_ontology.json",
}

# keyword -> templates (dedicated pictures for the idea)
DEDICATED: list[tuple[str, tuple[str, ...]]] = [
    ("numbers 1-9", ("place_value_blocks", "number_line_jumps")),
    ("numbers 10-20", ("place_value_blocks",)),
    ("up to 100", ("place_value_blocks",)),
    ("up to 1000", ("place_value_blocks",)),
    ("place value", ("place_value_blocks",)),
    ("large numbers", ("place_value_blocks",)),
    ("knowing our numbers", ("place_value_blocks",)),
    ("addition", ("number_line_jumps",)),
    ("four operations", ("array_multiply", "equal_share", "number_line_jumps")),
    ("multiplication", ("array_multiply",)),
    ("division", ("equal_share",)),
    ("integers", ("number_line_jumps",)),
    ("comparison only", ("measure_compare",)),
    ("informal/standard units", ("measure_compare",)),
    ("length, weight, capacity", ("measure_compare",)),
    ("clock", ("clock_time",)),
    ("time (", ("clock_time",)),
    ("money", ("money_count",)),
    ("pattern", ("growing_pattern",)),
    ("fraction", ("fraction_bar", "fraction_op")),
    ("percentage", ("percent_grid",)),
    ("comparing quantities", ("percent_grid", "formula")),
    ("ratio and proportion", ("ratio_bar",)),
    ("direct and inverse proportion", ("ratio_bar", "function_graph")),
    ("simple equations", ("balance_equation",)),
    ("linear equations in one variable", ("balance_equation",)),
    ("linear equations in two variables", ("function_graph",)),
    ("pair of linear equations", ("function_graph",)),
    ("introduction to graphs", ("coordinate_points", "function_graph")),
    ("quadratic", ("function_graph",)),
    ("polynomials", ("function_graph",)),
    ("arithmetic progressions", ("growing_pattern", "formula")),
    ("exponents", ("exponent_repeat",)),
    ("squares, square roots", ("pythagoras_squares", "exponent_repeat", "rect_area_grid")),
    ("lines and angles", ("parallel_angles",)),
    ("triangle properties", ("angle_sum_triangle",)),
    ("pythagoras", ("pythagoras_squares",)),
    ("perimeter", ("rect_area_grid", "same_perimeter", "formula")),
    ("area", ("rect_area_grid", "triangle_half_rect", "parallelogram_to_rect", "formula")),
    ("areas of parallelograms", ("parallelogram_to_rect", "triangle_half_rect")),
    ("areas related to circles", ("circle_sectors", "formula")),
    ("volume introduction", ("cuboid_cubes",)),
    ("surface areas and volumes", ("formula", "cuboid_cubes")),
    ("mensuration (", ("formula", "cuboid_cubes")),
    ("heron", ("formula",)),
    ("coordinate geometry", ("coordinate_points",)),
    ("trigonometry", ("trig_ratios",)),
    ("bar graph", ("bar_chart",)),
    ("data handling", ("bar_chart", "probability_sim")),
    ("averages", ("bar_chart",)),
    ("statistics (mean", ("bar_chart",)),
    ("probability", ("probability_sim",)),
    # science
    ("motion", ("motion_sim", "formula")),
    ("light", ("reflection_sim", "refraction_sim", "lens_sim")),
    ("electricity", ("circuit_sim", "formula")),
    ("electric current and its effects", ("circuit_sim",)),
    ("simple machines", ("lever_sim",)),
    ("solids, liquids, gases", ("particles_sim",)),
    ("matter in our surroundings", ("particles_sim",)),
    ("acids, bases", ("ph_scale",)),
    ("sound", ("wave_sim",)),
    ("force and pressure", ("formula",)),
    ("force and laws of motion", ("formula", "motion_sim")),
    ("work and energy", ("formula",)),
    ("gravitation", ("formula",)),
    ("heat", ("particles_sim",)),
    ("food chains", ("process_steps",)),
    ("water cycle", ("process_steps",)),
    ("separation of substances", ("process_steps",)),
    ("sorting materials", ("sort_groups",)),
    ("physical vs chemical", ("compare_two",)),
    ("physical and chemical changes", ("compare_two",)),
    ("metals and non-metals", ("sort_groups", "compare_two")),
    ("parts: root", ("parts_walkthrough",)),
    ("five senses", ("parts_walkthrough",)),
    ("cell", ("parts_walkthrough", "compare_two")),
    ("digestion", ("process_steps",)),
    ("photosynthesis", ("process_steps",)),
    ("classification", ("sort_groups",)),
    ("living organisms", ("sort_groups",)),
]

# Topics whose core picture is still missing even though a rule above matches part of the name.
PARTIAL = {
    "Shapes and space (basic 2D shapes, inside/outside, near/far)": "no shape-naming or position picture",
    "Time (day/night, before/after), money (recognising coins/notes)": "day/night sequence only via process_steps",
    "Fractions and decimals": "decimals are not drawn (place value stops at ones)",
    "Fractions (equivalent, comparing), decimals introduction": "decimals are not drawn",
    "Fractions (add/subtract/multiply), decimals (operations)": "multiplying fractions and decimal operations are not drawn",
    "Fractions and decimals (operations)": "multiplying/dividing fractions and decimals are not drawn",
    "Measurement (conversions: m-cm, kg-g, l-ml)": "no unit-conversion picture",
    "Length, weight, capacity with standard units": "only length is drawn",
    "Time (minutes), calendar, money (rupees and paise)": "no calendar; paise not counted",
    "Time (24-hour intro), money (bills, change-making)": "no 24-hour clock or change-making",
    "Time (elapsed time, timetables), money (profit/loss intro)": "no elapsed-time picture",
    "Polynomials (degree, zeros, factor/remainder theorem)": "graph shows zeros; factor/remainder theorem not drawn",
    "Polynomials (relationship between zeros and coefficients)": "graph shows zeros; the sum/product relation is text only",
    "Coordinate geometry (distance, section formula, area of triangle)": "distance only; section formula and triangle area not drawn",
    "Triangles (similarity, Basic Proportionality Theorem, Pythagoras)": "Pythagoras only; similarity/BPT not drawn",
    "Some applications of trigonometry (heights and distances)": "ratios only; no height-and-distance scene",
    "Introduction to trigonometry (ratios, identities)": "ratios drawn; identities text only",
    "Surface areas and volumes (combination of solids — cone+hemisphere, frustum)": "single solids only; no combinations or frustum",
    "Statistics (grouped data, ogives)": "no grouped data or ogive",
    "Data handling (histograms, pie charts, probability)": "bar chart + probability; no histogram or pie chart",
    "Areas related to circles (sector, segment)": "sector by formula; segment not drawn",
    "Light, shadows and reflections": "reflection drawn; shadows not drawn",
    "Light (laws of reflection, human eye intro)": "reflection drawn; eye not drawn (parts_walkthrough can list parts)",
    "Human eye and the colourful world": "no eye/dispersion picture",
    "Electric current and its effects (heating, magnetic)": "circuit drawn; heating/magnetic effect not drawn",
    "Motion and measurement of distances": "measuring distance not drawn",
    "Heat (temperature, transfer, thermometer)": "particles only; no conduction/convection/radiation or thermometer",
    "Gravitation": "formula only (weight, g); no orbit or free-fall picture",
    "Force and pressure": "formula only; no push/pull picture",
    "Water, air (composition, uses)": "no composition picture",
    "Acids, bases and salts": "pH scale only; indicators not drawn",
    "Squares, square roots, cubes, cube roots": "squares drawn; cubes/cube roots not drawn",
}

# Word-template topics (descriptive science): the step's own words become a process, sort, compare
# or parts picture. Everything not dedicated in science falls here unless listed as a gap.
GAPS = {
    "Basic geometrical ideas (point, line, ray, plane)": "no point/line/ray picture",
    "Understanding elementary shapes (angles, polygons)": "no angle-types or polygon picture",
    "Symmetry": "no symmetry/mirror-line picture",
    "Practical geometry (constructing lines, angles)": "no compass-and-ruler construction player",
    "Practical geometry (constructing triangles)": "no construction player",
    "Practical geometry (constructing quadrilaterals)": "no construction player",
    "Constructions (bisectors, triangles)": "no construction player",
    "Constructions (division of a line segment, tangents to a circle)": "no construction player",
    "Symmetry, visualising solid shapes (nets, views)": "no nets or views",
    "Visualising solid shapes (Euler's formula, nets, cross-sections)": "no nets or cross-sections",
    "3D shapes (faces, edges, corners)": "no 3D faces/edges picture",
    "Shapes and patterns (2D/3D naming, symmetry intro)": "no shape-naming or symmetry picture",
    "Shapes around us, sides and corners": "no sides/corners picture",
    "Angles, lines, perimeter introduction": "perimeter drawn; angle types not drawn",
    "Angles (measuring with protractor), shapes, symmetry": "no protractor picture",
    "Triangles (congruence rules)": "no congruence picture",
    "Triangle properties, congruence": "angle sum drawn; congruence not drawn",
    "Understanding quadrilaterals": "no quadrilateral-family picture",
    "Quadrilaterals": "no quadrilateral-properties picture",
    "Circles (chords, angles subtended)": "no chord/angle picture",
    "Circles (tangents, number of tangents)": "no tangent picture",
    "Introduction to Euclid's geometry (axioms/postulates)": "text topic",
    "Number systems (rational/irrational, real numbers, surds)": "no √2 on the number line",
    "Real numbers (Euclid's division lemma, fundamental theorem of arithmetic)": "no factor tree",
    "Playing with numbers (factors, multiples, HCF/LCM, primes)": "no factor tree or sieve",
    "Playing with numbers (divisibility patterns)": "no divisibility picture",
    "Four operations (multi-digit), factors and multiples intro": "arrays only; no factor picture",
    "Rational numbers": "no rational number line",
    "Rational numbers (properties)": "no rational number line",
    "Algebraic expressions": "no algebra tiles",
    "Algebraic expressions and identities": "no (a+b)² area picture",
    "Factorisation": "no algebra tiles",
    "Introduction to algebra (variables, simple expressions)": "no matchstick-pattern picture",
    "Simple data handling (pictorial), repeating patterns": "number patterns only; no pictograph",
    "Simple pictographs, number patterns": "no pictograph",
    "Data handling (tally marks, simple bar graphs)": "bar graph only; no tally marks",
    "Some natural phenomena (lightning, earthquakes)": "process steps only (weak fit)",
    "Stars and the solar system": "no solar-system picture",
    "Fun with magnets": "no magnet/field picture",
    "Magnetic effects of electric current": "no field-line picture",
    "Structure of the atom": "no atom-model picture",
    "Atoms and molecules": "no molecule picture",
    "Chemical reactions and equations (types, balancing)": "no equation-balancing picture",
    "Carbon and its compounds (bonding, allotropes)": "no bonding picture",
    "Periodic classification of elements": "no periodic table",
    "Friction": "no friction picture",
    "Winds, storms and cyclones": "no air-pressure picture",
    "Heredity and evolution": "no cross/inheritance picture",
}


# Batch 2 (geometry, number pictures, data, science sims): topic -> (templates, what is still missing).
# Checked before GAPS/PARTIAL; an empty note means the topic is fully pictured.
EXACT: dict[str, tuple[tuple[str, ...], str]] = {
    "Shapes and space (basic 2D shapes, inside/outside, near/far)": (("shape_sides", "position_words"), ""),
    "Simple data handling (pictorial), repeating patterns": (("pictograph",), ""),
    "Shapes around us, sides and corners": (("shape_sides",), ""),
    "Simple pictographs, number patterns": (("pictograph",), ""),
    "Shapes and patterns (2D/3D naming, symmetry intro)": (("shape_sides", "solid_shapes", "symmetry"), ""),
    "Length, weight, capacity with standard units": (("measure_compare", "unit_convert"), ""),
    "Data handling (tally marks, simple bar graphs)": (("pictograph", "bar_chart"), ""),
    "Knowing our numbers, whole numbers": (("place_value_chart", "number_line_jumps"), ""),
    "Practical geometry (constructing quadrilaterals)": (("construction",), ""),
    "Time (day/night, before/after), money (recognising coins/notes)": (("money", "process_steps"), ""),
    "Time (minutes), calendar, money (rupees and paise)": (("clock_time", "calendar_month", "money"), ""),
    "Polynomials (degree, zeros, factor/remainder theorem)": (("function_graph", "polynomial_theorem"), ""),
    "Polynomials (relationship between zeros and coefficients)": (("polynomial_theorem",), ""),
    "Introduction to trigonometry (ratios, identities)": (("trig_ratios", "trig_identity"), ""),
    "Motion and measurement of distances": (("ruler_measure",), ""),
    "Acids, bases and salts": (("ph_scale", "indicator_test"), ""),
    "Some natural phenomena (lightning, earthquakes)": (("natural_phenomena",), ""),
    "Light (laws of reflection, human eye intro)": (("reflection_sim", "eye_vision"), ""),
    "Gravitation": (("free_fall",), ""),
    "Four operations (multi-digit), factors and multiples intro": (("array_multiply", "factor_tree"), ""),
    "Fractions (equivalent, comparing), decimals introduction": (("fraction_bar", "decimal_place"), ""),
    "Angles, lines, perimeter introduction": (("angle_types", "rect_area_grid"), ""),
    "3D shapes (faces, edges, corners)": (("solid_shapes",), ""),
    "Measurement (conversions: m-cm, kg-g, l-ml)": (("unit_convert",), ""),
    "Time (24-hour intro), money (bills, change-making)": (("time_elapsed", "money"), ""),
    "Fractions (add/subtract/multiply), decimals (operations)": (("fraction_bar", "fraction_multiply", "decimal_place"), ""),
    "Angles (measuring with protractor), shapes, symmetry": (("angle_types", "shape_sides", "symmetry"), ""),
    "Time (elapsed time, timetables), money (profit/loss intro)": (("time_elapsed",), ""),
    "Playing with numbers (factors, multiples, HCF/LCM, primes)": (("factor_tree", "hcf_lcm", "prime_sieve", "divisibility"), ""),
    "Fractions and decimals": (("fraction_bar", "decimal_place"), ""),
    "Introduction to algebra (variables, simple expressions)": (("matchstick_pattern",), ""),
    "Basic geometrical ideas (point, line, ray, plane)": (("geometry_basics",), ""),
    "Understanding elementary shapes (angles, polygons)": (("angle_types", "shape_sides"), ""),
    "Symmetry": (("symmetry",), ""),
    "Practical geometry (constructing lines, angles)": (("construction",), ""),
    "Fractions and decimals (operations)": (("fraction_multiply", "decimal_place"), ""),
    "Rational numbers": (("rational_line",), ""),
    "Algebraic expressions": (("algebra_tiles",), ""),
    "Triangle properties, congruence": (("angle_sum_triangle", "congruent_triangles"), ""),
    "Practical geometry (constructing triangles)": (("construction",), ""),
    "Symmetry, visualising solid shapes (nets, views)": (("symmetry", "solid_shapes", "solid_views"), ""),
    "Rational numbers (properties)": (("rational_line",), ""),
    "Squares, square roots, cubes, cube roots": (("pythagoras_squares", "rect_area_grid", "cube_number"), ""),
    "Playing with numbers (divisibility patterns)": (("divisibility",), ""),
    "Algebraic expressions and identities": (("algebra_tiles",), ""),
    "Factorisation": (("algebra_tiles",), ""),
    "Understanding quadrilaterals": (("quadrilateral_props", "shape_sides"), ""),
    "Visualising solid shapes (Euler's formula, nets, cross-sections)": (("solid_shapes", "solid_views"), ""),
    "Data handling (histograms, pie charts, probability)": (("histogram", "pie_chart", "probability_sim"), ""),
    "Number systems (rational/irrational, real numbers, surds)": (("sqrt_spiral", "rational_line"), ""),
    "Introduction to Euclid's geometry (axioms/postulates)": (("euclid_postulates", "geometry_basics"), ""),
    "Triangles (congruence rules)": (("congruent_triangles",), ""),
    "Quadrilaterals": (("quadrilateral_props",), ""),
    "Circles (chords, angles subtended)": (("circle_theorem",), ""),
    "Constructions (bisectors, triangles)": (("construction",), ""),
    "Real numbers (Euclid's division lemma, fundamental theorem of arithmetic)": (("division_lemma", "factor_tree", "hcf_lcm"), ""),
    "Triangles (similarity, Basic Proportionality Theorem, Pythagoras)": (("similar_triangles", "pythagoras_squares"), ""),
    "Coordinate geometry (distance, section formula, area of triangle)": (("section_point",), ""),
    "Some applications of trigonometry (heights and distances)": (("heights_distances",), ""),
    "Circles (tangents, number of tangents)": (("circle_theorem",), ""),
    "Constructions (division of a line segment, tangents to a circle)": (("construction",), ""),
    "Areas related to circles (sector, segment)": (("circle_segment",), ""),
    "Surface areas and volumes (combination of solids — cone+hemisphere, frustum)": (("combined_solid",), ""),
    "Statistics (grouped data, ogives)": (("histogram",), ""),
    "Light, shadows and reflections": (("shadow_sim", "reflection_sim"), ""),
    "Fun with magnets": (("magnet_field",), ""),
    "Heat (temperature, transfer, thermometer)": (("heat_transfer", "thermometer"), ""),
    "Winds, storms and cyclones": (("heat_transfer",), ""),
    "Electric current and its effects (heating, magnetic)": (("circuit_sim", "magnet_field", "electric_heating"), ""),
    "Force and pressure": (("forces_sim",), ""),
    "Friction": (("friction_sim",), ""),
    "Stars and the solar system": (("solar_system",), ""),
    "Atoms and molecules": (("molecule", "atom_model"), ""),
    "Structure of the atom": (("atom_model",), ""),
    "Chemical reactions and equations (types, balancing)": (("chemical_equation",), ""),
    "Carbon and its compounds (bonding, allotropes)": (("molecule", "allotropes"), ""),
    "Periodic classification of elements": (("periodic_table",), ""),
    "Magnetic effects of electric current": (("magnet_field",), ""),
    "Heredity and evolution": (("punnett_square",), ""),
}


def load(subject: str) -> list[dict]:
    d = json.loads(ONTOLOGIES[subject].read_text())
    return next(v for v in d.values() if isinstance(v, list))


def classify(subject: str, topic: dict) -> tuple[str, tuple[str, ...], str]:
    name, cls = topic["topic"], int(topic["class"])
    low = name.lower()
    if name in EXACT:
        temps, note = EXACT[name]
        for t in temps:
            if t not in TEMPLATES:
                raise SystemExit(f"unknown template {t!r} for {name!r}")
        ok = tuple(t for t in temps if TEMPLATES[t].lo <= cls <= TEMPLATES[t].hi or t == "formula")
        if ok:
            return ("partial" if note else "dedicated"), ok, note
    if name in GAPS:
        return "gap", (), GAPS[name]
    found: list[str] = []
    for key, temps in DEDICATED:
        if key in low:
            for t in temps:
                if TEMPLATES[t].lo <= cls <= TEMPLATES[t].hi and t not in found:
                    found.append(t)
    if found:
        return ("partial" if name in PARTIAL else "dedicated"), tuple(found), PARTIAL.get(name, "")
    if subject == "science":
        return "diagram", ("process_steps", "sort_groups", "compare_two", "parts_walkthrough"), ""
    return "gap", (), "no rule matched"


def main() -> None:
    show_gaps = "--gaps" in sys.argv
    table: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: defaultdict(int))
    rows = []
    for subject in ONTOLOGIES:
        for t in load(subject):
            level, temps, note = classify(subject, t)
            table[(subject, t["class"])][level] += 1
            rows.append((subject, t["class"], t["topic"], level, temps, note))

    levels = ("dedicated", "partial", "diagram", "gap")
    print(f"{'subject':8} {'class':>5}  " + "  ".join(f"{x:>9}" for x in levels) + "   pictured")
    totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for (subject, cls), c in sorted(table.items(), key=lambda kv: (kv[0][0], int(kv[0][1]))):
        n = sum(c.values())
        pic = n - c["gap"]
        for x in levels:
            totals[subject][x] += c[x]
        print(f"{subject:8} {cls:>5}  " + "  ".join(f"{c[x]:>9}" for x in levels) + f"   {pic}/{n}")
    print()
    for subject, c in totals.items():
        n = sum(c.values())
        print(f"{subject:8} total  " + "  ".join(f"{c[x]:>9}" for x in levels)
              + f"   pictured {n - c['gap']}/{n} = {100 * (n - c['gap']) / n:.0f}%"
              + f", fully {c['dedicated'] + c['diagram']}/{n} = {100 * (c['dedicated'] + c['diagram']) / n:.0f}%")
    if show_gaps:
        print("\nGaps and partial topics:")
        for subject, cls, name, level, temps, note in rows:
            if level in ("gap", "partial"):
                print(f"  [{level:7}] {subject:7} {cls:>2}  {name}  — {note}")


if __name__ == "__main__":
    main()
