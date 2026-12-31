"""Answers a student can follow: the measure, the safe rewrite, and what is said after a wrong answer."""

import asyncio

import pytest

from app.services import answer_clarity as ac
from app.services import topic_lesson as tl

HARD = (
    "A convex mirror provides a wider field because its outward curvature causes incident rays to diverge "
    "considerably after reflection, effectively compressing a large scene into one small image. "
    "Consequently, this configuration is primarily utilised by drivers in Delhi for monitoring 2 lanes."
)
CLEAR = (
    "A convex mirror shows a wider area because it curves outward. The curve sends light from many sides "
    "to your eye, so a large scene fits into one small image. This is why drivers in Delhi use it. "
    "They can watch 2 lanes at the same time without turning around."
)
CHOPPY = "Cities grow. They have jobs. They have schools. People move there. Villages have less. Roads are good. Shops open."


def test_unclear_sees_long_bookish_and_choppy_text():
    assert ac.unclear(CLEAR, "CLASS_8") == []
    why = " ".join(ac.unclear(HARD, "CLASS_8"))
    assert "long" in why and "primarily" in why
    assert "tiny facts" in " ".join(ac.unclear(CHOPPY, "CLASS_8"))
    assert ac.unclear(HARD, "CLASS_12") == []


@pytest.mark.parametrize("level", ["CLASS_1", "CLASS_8", "CLASS_12", ""])
def test_every_class_and_every_chat_gets_the_simple_english_rules(level):
    from app.modules.student_assistant.service import _build_messages
    from app.services.chat_service.prompts import _build_chat_messages
    from app.services.voice_tutor import build_voice_mistral_messages

    for build in (_build_chat_messages, build_voice_mistral_messages):
        system = build("What is friction?", "Friction slows things.", class_level=level, subject_name="Science")[0]["content"]
        assert ac.CHILD_SIMPLE in system and "academic language" not in system
    ask = _build_messages(
        context="", student_name="Asha", query="What is friction?", conversation_history=None,
        agent_mode="free", detected="", textbook="",
    )
    assert ac.CHILD_SIMPLE in ask[0]["content"]


def test_explained_word_is_not_hard():
    assert not ac._hard_words("The rays diverge, which means they spread apart.")
    assert ac._hard_words("The rays diverge after that.") == ["diverge"]


@pytest.mark.parametrize(
    "reply,used",
    [
        (CLEAR, True),
        (CLEAR.replace("2 lanes", "3 lanes"), False),  # number changed
        (CLEAR.replace("in Delhi ", ""), False),  # name lost
        ("It is wide.", False),
        (HARD, False),  # no simpler
        ("", False),
    ],
)
def test_rewrite_is_used_only_when_simpler_with_the_same_facts(monkeypatch, reply, used):
    async def fake(*_a, **_k):
        return reply

    monkeypatch.setattr("app.services.chat_service._call_mistral_async", fake)
    assert asyncio.run(ac.clear_answer(HARD, "CLASS_8")) == (reply if used else HARD)


def test_clear_text_and_failures_cost_nothing(monkeypatch):
    async def boom(*_a, **_k):
        raise RuntimeError("busy")

    monkeypatch.setattr("app.services.chat_service._call_mistral_async", boom)
    assert asyncio.run(ac.clear_answer(CLEAR, "CLASS_8")) == CLEAR
    assert asyncio.run(ac.clear_answer(HARD, "CLASS_8")) == HARD


def test_why_is_said_only_when_safe():
    lesson = "Person 2 changes every 2nd locker."

    def why(text):
        return tl._read_why(f'{{"grade":"INCORRECT","why":"{text}"}}', "Toggles every 2nd locker", lesson)

    assert why("You said all lockers, but some are skipped") == "You said all lockers, but some are skipped."
    assert why("Person 2 toggles every 2nd locker.") == ""  # gives the answer away
    assert why("You forgot that locker 77 is skipped here.") == ""  # number from nowhere
    assert why("Wrong.") == ""


GOOD = {
    "explain": "Take the number 6 and look for numbers that multiply to give it. 1 times 6 makes 6, so 1 and 6 are "
    "partners. 2 times 3 also makes 6, so 2 and 3 are partners. Every factor has a partner, so the count is even.",
    "question": "Why does the number 10 have an even count of factors?",
    "answer": "Each factor has a different partner.",
}


@pytest.mark.parametrize("verdict,change,ok", [(True, {}, True), (False, {}, False), (True, {"explain": "Short."}, False), (True, {"answer": ""}, False)])
def test_teach_again_needs_a_checked_draft(monkeypatch, verdict, change, ok):
    import json

    async def fake(_messages, *, feature, **_k):
        return json.dumps({"ok": verdict}) if feature == "lesson_clarity" else json.dumps({**GOOD, **change})

    monkeypatch.setattr("app.services.llm_client.complete", fake)
    got = asyncio.run(tl.teach_again("Class 8", "Factors pair up.", "Why are factors even?", "They pair up.", "because even"))
    assert got == (GOOD if ok else None)
