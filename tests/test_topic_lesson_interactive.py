"""Interactive resolver for lesson steps (science lab + math visual)."""

from app.services.topic_lesson_interactive import drop_unmatched_interactives, resolve_lesson_interactive


def test_rejects_empty_or_unknown_kind():
    assert resolve_lesson_interactive(kind="", query="circuits") == {
        "math_lesson": None,
        "science_experiment": None,
    }
    assert resolve_lesson_interactive(kind="other", query="circuits") == {
        "math_lesson": None,
        "science_experiment": None,
    }


def test_science_returns_experiment_panel():
    out = resolve_lesson_interactive(
        kind="science_experiment",
        query="electric circuit",
        class_level="CLASS_7",
        subject_name="Science",
    )
    assert out["math_lesson"] is None
    assert out["science_experiment"] is not None
    assert isinstance(out["science_experiment"], dict)


def test_math_returns_matching_visual():
    out = resolve_lesson_interactive(
        kind="math_lesson",
        query="fractions on a number line",
        class_level="CLASS_6",
        subject_name="Mathematics",
    )
    assert out["science_experiment"] is None
    assert out["math_lesson"] is not None
    assert isinstance(out["math_lesson"], dict)


def test_math_quadrilateral_step_seeds_rhombus_not_trapezium():
    """Lesson step about a rhombus must open the morph lab on Rhombus, not Trapezium."""
    out = resolve_lesson_interactive(
        kind="math_lesson",
        query="Building a Rhombus — show four equal sides that are not a square",
        class_level="CLASS_8",
        subject_name="Mathematics - I",
        topic_key="quadrilaterals",
    )
    lesson = out["math_lesson"]
    assert lesson is not None
    viz = lesson.get("visualization") or {}
    assert viz.get("visualizationType") == "quadrilateral-morph"
    assert viz.get("initialShape") == "Rhombus"


def test_math_seeds_square_and_diagonals_from_step_text():
    out = resolve_lesson_interactive(
        kind="math_lesson",
        query="Square diagonals — show diagonals of a square",
        class_level="CLASS_8",
        subject_name="Mathematics",
    )
    viz = (out["math_lesson"] or {}).get("visualization") or {}
    assert viz.get("visualizationType") == "quadrilateral-morph"
    assert viz.get("initialShape") == "Square"
    assert viz.get("showDiagonals") is True


def test_math_seeds_kite_and_parallelogram():
    kite = resolve_lesson_interactive(
        kind="math_lesson",
        query="Building a Kite — equal adjacent sides",
        class_level="CLASS_8",
        subject_name="Mathematics",
    )
    assert (kite["math_lesson"] or {}).get("visualization", {}).get("initialShape") == "Kite"
    para = resolve_lesson_interactive(
        kind="math_lesson",
        query="Parallelogram opposite sides",
        class_level="CLASS_8",
        subject_name="Mathematics",
    )
    assert (para["math_lesson"] or {}).get("visualization", {}).get("initialShape") == "Parallelogram"


def test_science_weak_query_returns_no_panel():
    """Vague particulate query must not open concept-explorer / Science idea."""
    out = resolve_lesson_interactive(
        kind="science_experiment",
        query="What Is Matter Composed of? chalk sugar particles",
        class_level="CLASS_8",
        subject_name="Science - Curiosity",
    )
    assert out["science_experiment"] is None


def test_science_states_of_matter_returns_real_lab():
    out = resolve_lesson_interactive(
        kind="science_experiment",
        query="states of matter particle motion solid liquid gas",
        class_level="CLASS_8",
        subject_name="Science",
    )
    exp = (out["science_experiment"] or {}).get("experiment") or {}
    assert exp.get("experimentType") == "states-of-matter-lab"
    assert exp.get("experimentType") != "concept-explorer"


def test_math_step_without_a_matching_visual_gets_none():
    """Class 8 Number Play opened a line-graph explorer on every step about consecutive numbers."""
    for query in (
        "sum of consecutive numbers signs",
        "divisibility rules always sometimes never",
        "algebraic expression always even — Breaking Even: Algebraic Expressions",
    ):
        out = resolve_lesson_interactive(
            kind="math_lesson",
            query=query,
            class_level="CLASS_8",
            subject_name="Mathematics - I",
            topic_key="numberplay",
        )
        assert out["math_lesson"] is None, query


def test_lesson_drops_only_the_panels_that_match_nothing():
    """The step text says "use the math visual on your screen", so an unmatched one must go."""
    plan = {
        "hook": "h",
        "steps": [
            {"title": "Consecutive numbers", "interactive": {"kind": "math_lesson", "query": "sum of consecutive numbers signs"}},
            {"title": "Building a Rhombus", "interactive": {"kind": "math_lesson", "query": "rhombus equal sides"}},
            {"title": "Chalk", "interactive": {"kind": "science_experiment", "query": "chalk sugar particles"}},
            {"title": "No panel"},
        ],
    }
    out = drop_unmatched_interactives(plan, "Is This a Multiple Of?", "CLASS_8", "Mathematics - I")
    assert ["interactive" in st for st in out["steps"]] == [False, True, False, False]
    assert out["hook"] == "h"
    assert "interactive" in plan["steps"][0]  # the saved plan is not changed
