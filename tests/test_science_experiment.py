"""Tests for interactive science experiment extraction and catalog matching."""

from app.services.science_experiment.experiment_catalog import match_science_experiment
from app.services.science_experiment.fallbacks import build_fallback_science_experiment, merge_catalog_experiment
from app.services.science_experiment.schemas import ScienceExperiment
from app.services.science_experiment.service import (
    extract_science_experiment_from_answer,
    finalize_science_answer,
    should_use_interactive_science_experiment,
    strip_science_experiment_block,
)

SAMPLE_JSON = """
{
  "conceptName": "Photosynthesis",
  "classLevel": "Class 7",
  "learningObjective": "Understand how plants make food",
  "conceptExplanation": "Plants use light to make glucose.",
  "experiment": {
    "experimentType": "photosynthesis",
    "title": "Leaf Lab",
    "description": "Explore CO2 and light",
    "gradeTier": "middle",
    "threeViews": {
      "realWorld": {"title": "Leaf in sun", "description": "Bubbles of O2"},
      "microscopic": {"title": "Chloroplast", "description": "Light reactions"},
      "scientific": {"title": "Equation", "description": "6CO2 + 6H2O → glucose", "equation": "6CO2 + 6H2O → C6H12O6 + 6O2"}
    },
    "sliders": [{"id": "light", "label": "Light", "min": 0, "max": 100, "step": 5, "default": 50}],
    "buttons": [{"id": "animate", "label": "Play", "action": "animate"}]
  },
  "guidedExploration": ["What if light is zero?"]
}
"""


def test_strip_science_experiment_block():
    answer = f"**Topic**\nPlants\n\n```science-experiment\n{SAMPLE_JSON}\n```"
    clean, exp = strip_science_experiment_block(answer)
    assert "science-experiment" not in clean
    assert exp is not None
    assert exp["conceptName"] == "Photosynthesis"


def test_strip_bare_and_incomplete_science_json():
    bare = (
        "Light bends in glass.\n"
        '{"conceptName":"Refraction","experiment":{"experimentType":"light-optics-bench"}}'
    )
    clean, exp = strip_science_experiment_block(bare)
    assert "conceptName" not in clean
    assert exp is None
    assert "bends" in clean.lower()

    incomplete = "Prose first.\n```science-experiment\n{\"conceptName\": \"X\""
    clean2, exp2 = strip_science_experiment_block(incomplete)
    assert "science-experiment" not in clean2
    assert "conceptName" not in clean2
    assert exp2 is None


def test_skip_experiment_on_simplify_and_confusion():
    assert not should_use_interactive_science_experiment(
        subject_name="Science",
        answer_type="paragraph",
        query="glass slab thing is confusing explain like im dumb",
    )
    assert not should_use_interactive_science_experiment(
        subject_name="Science",
        answer_type="clarification",
        query="wait what is refraction i keep forgetting",
    )


def test_extract_validates_experiment():
    answer = f"Explain photosynthesis.\n\n```science-experiment\n{SAMPLE_JSON}\n```"
    clean, exp = extract_science_experiment_from_answer(answer)
    assert exp is not None
    validated = ScienceExperiment.model_validate(exp)
    assert validated.experiment.experimentType == "photosynthesis"
    assert validated.experiment.threeViews.realWorld.title == "Leaf in sun"


def test_should_use_for_science_subject():
    assert should_use_interactive_science_experiment(
        subject_name="Science",
        answer_type="paragraph",
        query="Explain photosynthesis experiment",
    )


def test_should_use_for_factual_science_teaching(monkeypatch):
    """Default (explicit) mode: a plain factual ask gets prose only; asking to see it gets a lab.
    SCIENCE_LAB_MODE=auto keeps the old always-on behaviour."""
    import app.services.science_experiment.service as svc

    kw = dict(subject_name="Science", answer_type="factual", class_level="CLASS_9")
    assert not svc.should_use_interactive_science_experiment(
        query="What kind of materials do we need to make a lamp glow?", **kw
    )
    assert svc.should_use_interactive_science_experiment(
        query="Show me what materials make a lamp glow", **kw
    )
    monkeypatch.setattr(svc, "_LAB_MODE", "auto")
    assert svc.should_use_interactive_science_experiment(
        query="What kind of materials do we need to make a lamp glow?", **kw
    )


def test_should_skip_greeting_not_factual():
    assert not should_use_interactive_science_experiment(
        subject_name="Science",
        answer_type="greeting",
        query="Hello there friend",
        class_level="CLASS_9",
    )


def test_lamp_glow_matches_electricity_catalog():
    lesson = build_fallback_science_experiment(
        "What kind of materials do we need to make a lamp glow?",
        "CLASS_9",
    )
    assert lesson["experiment"]["experimentType"] == "circuit-builder"


def test_finalize_skips_generic_concept_explorer():
    clean, exp = finalize_science_answer(
        "Conductors carry current.",
        "What is science?",
        class_level="CLASS_8",
        subject_name="Science",
        allow_llm_pass2=False,
    )
    assert exp is None


def test_should_skip_for_greeting():
    assert not should_use_interactive_science_experiment(
        subject_name="Science",
        answer_type="greeting",
        query="Hello",
    )


def test_finalize_science_answer_uses_fallback():
    clean, exp = finalize_science_answer(
        "Plants make food using sunlight. Photosynthesis needs light, water, and carbon dioxide.",
        "Explain photosynthesis with an experiment",
        class_level="CLASS_7",
        subject_name="Science",
        allow_llm_pass2=False,
    )
    assert exp is not None
    assert exp["experiment"]["experimentType"] == "plant-anatomy-lab"
    assert exp["experiment"]["threeViews"]["microscopic"]["title"]


def test_photosynthesis_catalog_match():
    lesson = build_fallback_science_experiment("Explain photosynthesis in plants", "CLASS_7")
    assert lesson["experiment"]["experimentType"] == "plant-anatomy-lab"


def test_chemical_reaction_catalog_match():
    lesson = build_fallback_science_experiment("Magnesium ribbon burning experiment", "CLASS_9")
    assert lesson["experiment"]["experimentType"] == "reaction-simulator"


def test_merge_catalog_overrides_weak_llm():
    llm = {
        "conceptName": "Reaction",
        "experiment": {"experimentType": "concept-explorer", "title": "Generic"},
    }
    catalog = build_fallback_science_experiment("What happens when magnesium burns?", "CLASS_9")
    merged = merge_catalog_experiment(llm, catalog)
    assert merged["experiment"]["experimentType"] == "reaction-simulator"


EXPERIMENT_CASES = [
    ("plant-anatomy-lab", "Explain photosynthesis with molecules entering leaves"),
    ("human-body-system-3d", "How does cellular respiration work?"),
    ("circuit-builder", "Show me a simple electric circuit experiment"),
    ("acid-base-indicator-lab", "Acids and bases pH indicator lab"),
    ("reaction-simulator", "Magnesium ribbon burning chemical reaction"),
    ("water-cycle-animator", "Explain the water cycle experiment"),
    ("magnet-field-visualizer", "Magnetic field lines around a bar magnet"),
    ("motion-grapher", "Newton force and motion experiment"),
    ("force-pressure-lab", "Show pressure with force and contact area"),
    ("solar-system-3d", "Planets in the solar system orbit"),
    ("human-body-system-3d", "Human body organs and systems"),
]


def test_experiment_type_matching():
    for expected, query in EXPERIMENT_CASES:
        lesson = match_science_experiment(query, "CLASS_8")
        vtype = lesson["experiment"]["experimentType"]
        assert vtype == expected, f"Query: {query} got {vtype}"
