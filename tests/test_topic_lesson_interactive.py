"""Interactive resolver for lesson steps (science lab + math visual)."""

from app.services.topic_lesson_interactive import resolve_lesson_interactive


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


def test_math_returns_visual_or_fallback():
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
