"""Voice check questions on plain arithmetic: answer key, short spoken answers, number-line seed."""

from app.services.interactive_grounding import seed_number_line
from app.services.spoken_arithmetic import first_operation, spoken_arithmetic_answer
from app.services.voice_stt_postprocess import is_meaningful_voice_transcript, is_numeric_answer
from app.services.voice_tutor import check_question_answer

REPLY = "Nice, you're ready. Let's try adding 4 plus 5 plus 6. What do you get?"


def test_answer_key_reads_the_sentence_before_the_question():
    assert check_question_answer("What do you get?", context=REPLY) == "15"
    assert check_question_answer("What do you get if you add 7 plus 8 plus 9?") == "24"
    assert spoken_arithmetic_answer("Add 4, 5, and 6 together. What's your total?") == "15"


def test_no_key_for_worked_or_partial_expressions():
    assert spoken_arithmetic_answer("So 4 + 5 = 9. Does that make sense?") == ""
    assert spoken_arithmetic_answer("What is 2 + 3^2?") == ""
    assert spoken_arithmetic_answer("What is 7 divided by 2?") == ""
    # SymPy still answers what the plain parser leaves alone.
    assert check_question_answer("If 2^3 = 8, what would 2^4 be?") == "16"


def test_single_spoken_number_is_kept():
    for t in ["6", "6.", "Six.", "15", "ten", "minus 3", "2.5", "twenty one"]:
        assert is_numeric_answer(t), t
        assert is_meaningful_voice_transcript(t), t
    assert not is_meaningful_voice_transcript("(laughs)")
    assert not is_numeric_answer("thank you")


def test_number_line_starts_on_the_asked_sum():
    panel = {
        "visualization": {
            "visualizationType": "number-line",
            "sliders": [
                {"id": "start", "min": 0, "max": 20, "default": 3},
                {"id": "jump", "min": -10, "max": 10, "default": 4},
            ],
        }
    }
    sliders = seed_number_line(panel, REPLY)["visualization"]["sliders"]
    assert [s["default"] for s in sliders] == [4, 5]
    assert first_operation("What is 20 minus 7?") == (20.0, -7.0)
    assert seed_number_line(panel, "Numbers go on forever.") is panel


def test_integer_line_seeds_pos_move_from_sum():
    """Class 8+ uses integer-line (pos/move, default −2 + 5). It must open on the asked sum."""
    panel = {
        "visualization": {
            "visualizationType": "integer-line",
            "sliders": [
                {"id": "pos", "label": "Start", "min": -10, "max": 10, "default": -2},
                {"id": "move", "label": "Move by", "min": -10, "max": 10, "default": 5},
            ],
        }
    }
    answer = (
        "**Given Information** Four integers: 2, 3, 4, and 5.\n"
        "**The Formula** Sum = 2 + 3 + 4 + 5\n"
        "**Solution** = 2 + 3 + 4 + 5 = 14"
    )
    sliders = seed_number_line(panel, answer, query="2+3+4+5=?")["visualization"]["sliders"]
    assert [s["default"] for s in sliders] == [2, 3]


def test_class8_sum_lab_opens_on_first_addends():
    """Live bug: 2+3+4+5 opened Integer Number Line on −2 + 5 instead of 2 + 3."""
    from app.services.math_lesson.service import finalize_math_answer

    answer = (
        "**To Find** The sum of the numbers 2, 3, 4, and 5.\n\n"
        "**Given Information** Four integers: 2, 3, 4, and 5.\n\n"
        "**Concept Behind It** Addition combines quantities. Here we add four integers.\n\n"
        "**The Formula** Sum = 2 + 3 + 4 + 5\n\n"
        "**Solution**\n= 2 + 3 + 4 + 5\n= 5 + 4 + 5\n= 9 + 5\n= 14\n\n"
        "**Final Answer** 14"
    )
    _, lesson = finalize_math_answer(
        answer,
        "2+3+4+5=?",
        class_level="CLASS_8",
        subject_name="Mathematics",
        allow_llm_pass2=False,
    )
    assert lesson is not None
    viz = lesson["visualization"]
    assert viz["visualizationType"] in ("integer-line", "number-line")
    by_id = {s["id"]: s for s in viz["sliders"]}
    if viz["visualizationType"] == "integer-line":
        assert float(by_id["pos"]["default"]) == 2
        assert float(by_id["move"]["default"]) == 3
    else:
        assert float(by_id["start"]["default"]) == 2
        assert float(by_id["jump"]["default"]) == 3
