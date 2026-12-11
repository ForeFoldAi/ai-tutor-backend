"""The question's concept picks the lab; unrelated labs and dangling slider cues are dropped."""

import pytest

from app.services.science_experiment.experiment_catalog import match_science_experiment, query_lab_rule
from app.services.science_experiment.service import _drop_missing_slider_cues, finalize_science_answer
from app.services.science_experiment.visual_catalog import build_for_type

SCI = "Science -  Curiosity"


@pytest.mark.parametrize(
    "q, etype",
    [
        ("show me how an electromagnet gets stronger with more turns of wire", "electromagnet-lab"),
        ("simulate how the pressure at the bottom changes with the height of the water column", "liquid-pressure-lab"),
        ("why does pressure increase with depth in water", "liquid-pressure-lab"),
        ("show me a simulation of friction on rough and smooth surfaces", "friction-lab"),
    ],
)
def test_question_concept_picks_the_lab(q, etype):
    assert match_science_experiment(q, "CLASS_8")["experiment"]["experimentType"] == etype


def test_unrelated_questions_are_not_captured():
    assert query_lab_rule("show me how particles move in a solid, a liquid and a gas") == (False, None)
    assert query_lab_rule("show me how a convex lens forms an image") == (False, None)
    assert query_lab_rule("explain electromagnetic induction") == (False, None)


def test_solubility_gets_no_lab():
    answer = (
        "Sugar dissolves more in hot water. Try adjusting the temperature slider in the simulation below.\n\n"
        "Hot water has more energy."
    )
    clean, lab = finalize_science_answer(
        answer, "show me how temperature changes how much sugar dissolves in water", class_level="CLASS_8", subject_name=SCI
    )
    assert lab is None
    assert "slider" not in clean and "Sugar dissolves more in hot water." in clean


def test_wrong_lab_from_model_is_replaced():
    answer = (
        "More turns of wire make the electromagnet stronger. With 50 turns it lifts more pins than with 25 turns.\n\n"
        '```science-experiment\n{"conceptName":"Magnets","classLevel":"Class 8","subject":"physics","kind":"experiment",'
        '"experiment":{"experimentType":"magnet-field-visualizer","title":"Magnetic fields","sliders":[]}}\n```'
    )
    _, lab = finalize_science_answer(
        answer, "show me how an electromagnet gets stronger with more turns of wire", class_level="CLASS_8", subject_name=SCI
    )
    assert lab["experiment"]["experimentType"] == "electromagnet-lab"


def test_slider_cue_kept_only_when_slider_exists():
    lab = build_for_type("electromagnet-lab", "CLASS_8")
    text = 'Turns add up. Try adjusting the "turns" slider below. Try the "voltage" slider to compare.'
    out = _drop_missing_slider_cues(text, lab)
    assert '"turns" slider' in out and "voltage" not in out
    assert _drop_missing_slider_cues("In Activity 5.4 we watch the ball stop.", None) == "In Activity 5.4 we watch the ball stop."
