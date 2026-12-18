"""
Unified Class 1–10 math visualization matcher.

Every mathematics question should receive a student-friendly interactive visual.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from app.services.math_lesson.elementary_catalog import ELEMENTARY_TOPIC_RULES, apply_shape_lab_guide
from app.services.math_lesson.textbook_catalog import _TOPIC_RULES, _lesson, _viz

_CLASS_NUM_RE = re.compile(r"class[_\s]*(\d{1,2})", re.I)


def _parse_class_num(class_level: str) -> int:
    if not class_level:
        return 6
    m = _CLASS_NUM_RE.search(class_level.replace("_", " "))
    if m:
        return max(1, min(10, int(m.group(1))))
    return 6


def _display_level(class_level: str) -> str:
    if class_level:
        return class_level.replace("_", " ")
    return f"Class {_parse_class_num(class_level)}"


def _grade_band_default(class_num: int, class_level: str) -> dict[str, Any]:
    """Grade-appropriate default when no keyword matches."""
    level = _display_level(class_level) if class_level else f"Class {class_num}"
    band: list[tuple[int, int, Callable[[], dict], str, str, str]] = [
        (
            1,
            2,
            lambda: _viz(
                "counting",
                "Let's Count!",
                "Move the slider to count fun objects.",
                sliders=[{"id": "count", "label": "How many?", "min": 0, "max": 15, "step": 1, "default": 5}],
                buttons=[{"id": "animate", "label": "▶ Count", "action": "animate"}],
            ),
            "Counting",
            "Count objects one by one.",
            "Each object gets one number.",
        ),
        (
            3,
            4,
            lambda: _viz(
                "multiplication-grid",
                "Multiplication Explorer",
                "Build arrays with rows and columns.",
                sliders=[
                    {"id": "rows", "label": "Rows", "min": 1, "max": 10, "step": 1, "default": 3},
                    {"id": "cols", "label": "Cols", "min": 1, "max": 10, "step": 1, "default": 4},
                ],
                calcs=[{"id": "product", "label": "Answer", "formula": "rows * cols", "unit": ""}],
            ),
            "Multiplication",
            "Learn times tables visually.",
            "Rows × columns = product.",
        ),
        (
            5,
            5,
            lambda: _viz(
                "fractions",
                "Fraction Explorer",
                "Shade parts of a whole.",
                sliders=[
                    {"id": "numerator", "label": "Parts taken", "min": 0, "max": 8, "step": 1, "default": 2},
                    {"id": "denominator", "label": "Total parts", "min": 1, "max": 8, "step": 1, "default": 4},
                ],
                calcs=[{"id": "pct", "label": "Percent", "formula": "numerator / denominator * 100", "unit": "%"}],
            ),
            "Fractions",
            "Understand parts of a whole.",
            "Numerator ÷ denominator.",
        ),
        (
            6,
            7,
            lambda: _viz(
                "number-line",
                "Number Line",
                "Jump along the line for add and subtract.",
                sliders=[
                    {"id": "start", "label": "Start", "min": -5, "max": 20, "step": 1, "default": 5},
                    {"id": "jump", "label": "Jump", "min": -10, "max": 10, "step": 1, "default": 3},
                ],
                calcs=[{"id": "result", "label": "Answer", "formula": "start + jump", "unit": ""}],
            ),
            "Number Operations",
            "Explore numbers interactively.",
            "Use the number line to add and subtract.",
        ),
        (
            8,
            8,
            lambda: _viz(
                "linear-graph",
                "Graph Explorer",
                "See how y = mx + c works.",
                sliders=[
                    {"id": "m", "label": "Slope m", "min": -3, "max": 3, "step": 0.5, "default": 1},
                    {"id": "c", "label": "Intercept c", "min": -5, "max": 5, "step": 1, "default": 0},
                ],
            ),
            "Graphs",
            "Visualise linear relationships.",
            "Change slope and intercept to move the line.",
        ),
        (
            9,
            10,
            lambda: _viz(
                "concept-explorer",
                "Math Concept Explorer",
                "Use the sliders to explore hands-on.",
                sliders=[
                    {"id": "value1", "label": "Value A", "min": 1, "max": 20, "step": 1, "default": 5},
                    {"id": "value2", "label": "Value B", "min": 1, "max": 20, "step": 1, "default": 3},
                ],
                calcs=[
                    {"id": "sum", "label": "A + B", "formula": "value1 + value2", "unit": ""},
                    {"id": "product", "label": "A × B", "formula": "value1 * value2", "unit": ""},
                ],
                buttons=[{"id": "animate", "label": "▶ Explore", "action": "animate"}],
            ),
            "Mathematics",
            "Explore the concept interactively.",
            "Try changing values and observe.",
        ),
    ]
    for lo, hi, fn, concept, obj, expl in band:
        if lo <= class_num <= hi:
            return _lesson(concept, obj, expl, fn(), level)
    return _lesson("Mathematics Explorer", "Explore with sliders.", "Move sliders and observe.", band[-1][2](), level)


# Primary-school panels and the highest class they suit. Above it they look like a mistake:
# apple counting in a Class 8 speed problem, sweet-sharing for "divided by x + 1",
# a ones/tens chart for "the tenths digit".
_CLASS_CEILING_BY_TYPE = {
    "counting": 3,
    "place-value": 5,
    "multiplication-grid": 5,
    "clock-time": 5,
    "bar-model": 6,
    "money": 6,
}
# Rules sharing a type with a senior panel are capped by name: "Number Line" (jumps for
# 3 + 2) vs "Real Numbers on the Number Line" (√2, Class 9).
_CLASS_CEILING_BY_CONCEPT = {"Number Line": 5}


def _rule_ceiling(rule: tuple) -> int:
    try:
        vtype = str(rule[1]().get("visualizationType") or "")
    except Exception:
        vtype = ""
    return min(_CLASS_CEILING_BY_TYPE.get(vtype, 99), _CLASS_CEILING_BY_CONCEPT.get(str(rule[2]), 99))


def _rules_for_class(class_level: str) -> list:
    rules = _TOPIC_RULES + ELEMENTARY_TOPIC_RULES
    if not class_level:
        return rules
    class_num = _parse_class_num(class_level)
    return [r for r in rules if class_num <= _rule_ceiling(r)]


def is_too_early_for_class(lesson: dict[str, Any] | None, class_level: str) -> bool:
    """A Class 1-3 panel (apple counting) chosen for an older student."""
    if not class_level:
        return False
    vtype = str(((lesson or {}).get("visualization") or {}).get("visualizationType") or "")
    return _parse_class_num(class_level) > _CLASS_CEILING_BY_TYPE.get(vtype, 99)


def build_universal_math_visual(query: str, class_level: str = "") -> dict[str, Any]:
    """Always returns a student-friendly visualization for any math query."""
    q = (query or "").strip()
    level = _display_level(class_level)
    title_words = re.sub(r"[^\w\s]", " ", q).split()[:6]
    short_title = " ".join(title_words[:4]).title() or "Math Explorer"
    nums = [int(x) for x in re.findall(r"\b(\d{1,4})\b", q)][:2]
    class_num = _parse_class_num(class_level)
    v1 = nums[0] if nums else min(5 + class_num, 15)
    v2 = nums[1] if len(nums) > 1 else max(2, v1 - 1)

    viz = _viz(
        "concept-explorer",
        f"Explore: {short_title}",
        "Move the sliders and press ▶ Explore. Watch the answers update!",
        sliders=[
            {"id": "value1", "label": "First value", "min": 0, "max": max(20, v1 * 2), "step": 1, "default": v1},
            {"id": "value2", "label": "Second value", "min": 0, "max": max(20, v2 * 2), "step": 1, "default": v2},
        ],
        calcs=[
            {"id": "sum", "label": "Sum (+)", "formula": "value1 + value2", "unit": ""},
            {"id": "diff", "label": "Difference (−)", "formula": "value1 - value2", "unit": ""},
            {"id": "product", "label": "Product (×)", "formula": "value1 * value2", "unit": ""},
        ],
        buttons=[
            {"id": "animate", "label": "▶ Explore", "action": "animate"},
            {"id": "reset", "label": "Reset", "action": "reset"},
        ],
    )
    return _lesson(short_title, f"Understand this idea by experimenting.", "Change values and observe.", viz, level)


def match_math_visualization(
    query: str,
    class_level: str = "",
    *,
    conversation_history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """
    Match query to the best Class 1–10 visualization.
    Always returns a lesson (never None) for non-empty queries.
    """
    from app.services.math_lesson.visual_matcher import (
        build_visualization_query,
        pick_best_visualization_rule,
    )
    from app.services.math_lesson.topic_ontology import (
        pick_ontology_topic,
        primary_visualization_type,
    )

    q = build_visualization_query(query, conversation_history)
    if not q:
        return build_universal_math_visual("mathematics", class_level)
    level = _display_level(class_level)
    class_num = _parse_class_num(class_level)

    from app.services.math_lesson.textbook_catalog import TRAPEZIUM_AREA_RE, _trapezium_area_spec

    if TRAPEZIUM_AREA_RE.search(q) and not re.search(r"\b(?:volume|cubes?|cuboids?|cylinders?|surface\s+area)\b", q, re.I):
        # The area of a trapezium needs its own panel, not the corner-dragging shape morph.
        return _lesson(
            "Area of a Trapezium",
            "Find the area of a trapezium from its parallel sides and height.",
            "Area = ½ × (sum of parallel sides) × height.",
            _trapezium_area_spec(),
            level,
        )

    all_rules = _rules_for_class(class_level)

    # Ontology-first when the query names a syllabus topic (guarantees Class 1–10 coverage).
    ont = pick_ontology_topic(q, class_level)
    if ont:
        want = primary_visualization_type(ont)
        if want:
            for pattern, spec_fn, concept, objective, explanation in all_rules:
                try:
                    if str(spec_fn().get("visualizationType") or "") == want:
                        lesson = _lesson(
                            str(ont.get("topic") or concept),
                            objective,
                            explanation,
                            spec_fn(),
                            level,
                        )
                        return apply_shape_lab_guide(lesson, q)
                except Exception:
                    continue
            # No catalog builder for this type — synthesize a minimal lesson via grade default
            # but force visualizationType to the ontology primary.
            lesson = _grade_band_default(class_num, class_level)
            lesson["conceptName"] = str(ont.get("topic") or lesson["conceptName"])
            lesson["visualization"]["visualizationType"] = want
            if want in ("mensuration-cube", "mensuration-cylinder", "heights-distances-scene"):
                # Prefer dedicated builders already in _TOPIC_RULES; if missing, leave 2d.
                pass
            return apply_shape_lab_guide(lesson, q)

    picked = pick_best_visualization_rule(q, all_rules)
    if picked:
        spec_fn, concept, objective, explanation = picked
        lesson = _lesson(concept, objective, explanation, spec_fn(), level)
        return apply_shape_lab_guide(lesson, q)

    return _grade_band_default(class_num, class_level)


def names_math_topic(text: str, class_level: str = "") -> bool:
    """True when some topic rule matches; False means only the per-class default would."""
    from app.services.math_lesson.textbook_catalog import TRAPEZIUM_AREA_RE
    from app.services.math_lesson.topic_ontology import pick_ontology_topic
    from app.services.math_lesson.visual_matcher import pick_best_visualization_rule

    t = (text or "").strip()
    if not t:
        return False
    return bool(
        TRAPEZIUM_AREA_RE.search(t)
        or pick_ontology_topic(t, class_level)
        or pick_best_visualization_rule(t, _rules_for_class(class_level))
    )


def match_query_topic_visualization(query: str, class_level: str = "") -> dict[str, Any] | None:
    """The visual the student's own words ask for, or None when they name no topic ("why?", "yes")."""
    from app.services.math_lesson.topic_ontology import pick_ontology_topic
    from app.services.math_lesson.visual_matcher import pick_best_visualization_rule

    q = (query or "").strip()
    if not q:
        return None
    if not pick_ontology_topic(q, class_level) and not pick_best_visualization_rule(
        q, _rules_for_class(class_level)
    ):
        return None
    return match_math_visualization(q, class_level)


def match_textbook_visualization(query: str, class_level: str = "") -> dict[str, Any] | None:
    """Backward-compatible: returns None only for empty query."""
    q = (query or "").strip()
    if not q:
        return None
    return match_math_visualization(q, class_level)
