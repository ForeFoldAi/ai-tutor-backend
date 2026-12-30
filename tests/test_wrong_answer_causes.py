"""Wrong replies traced to their cause: the book cut out of the prompt, and a worked sum thrown away."""

import pytest

from app.services.chat_service import qa
from app.services.chat_service.llm import fit_prompt_budget
from app.services.chat_service.prompts import _prepare_math_engine_block
from app.services.voice_tutor import build_voice_mistral_messages

BOOK = "\n\n".join(f"[page {i}]\nPerson {i} toggles every locker that is a multiple of {i}. " + "Lockers change state each time. " * 25 for i in range(1, 7))


@pytest.mark.parametrize("subject", ["Mathematics - I", "Science - Curiosity", "Social - Part - II", "English - Poorvi"])
def test_voice_rules_leave_room_for_the_book(subject):
    msgs = build_voice_mistral_messages(
        "person 2 opens all the lockers right?", BOOK, class_level="CLASS_8", board="CBSE",
        subject_name=subject, chapter="1", student_name="A",
    )
    sent = fit_prompt_budget(msgs, 18000)[-1]["content"]
    assert "Person 6 toggles" in sent


def test_trimming_keeps_the_last_instructions():
    msgs = [
        {"role": "system", "content": "rules " * 2800},
        {"role": "user", "content": f"CURRENT STUDENT MESSAGE:\nhi\n\nAUTHORITATIVE CHAPTER CONTEXT:\n{BOOK}\n\nSpeak your reply now. If the context does not say it, say so."},
    ]
    sent = fit_prompt_budget(msgs, 18000)[-1]["content"]
    assert len(sent) < len(msgs[-1]["content"])
    assert sent.endswith("If the context does not say it, say so.")


def test_busy_ai_still_gives_the_worked_sum():
    block = _prepare_math_engine_block(
        "find the square root of 1936", subject_name="Mathematics - I", class_level="CLASS_8", context="", conversation_history=[]
    )
    text = qa._busy_with_math(block)
    assert "**44**" in text and "44 \\times 44" in text and "MATH ENGINE" not in text
    assert qa._busy_with_math(block, voice=True).startswith("The answer is 44.")
    assert qa._busy_with_math("") == ""


def test_busy_passage_about_other_numbers_is_not_shown():
    from langchain_core.documents import Document

    docs = [Document(page_content="A perfect square is obtained by multiplying an integer by itself. The square root of 324 is found by pairing its prime factors.")]
    assert "324" not in qa._busy_with_book("find the square root of 1936", docs)
