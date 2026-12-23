"""Live voice test 2026-12-21: "history of square numbers" was called "not in your chapter"."""

from __future__ import annotations

from types import SimpleNamespace

from app.services.chapter_scope import in_context_guidance


def _doc(text: str) -> SimpleNamespace:
    return SimpleNamespace(page_content=text, metadata={})


def test_passage_with_every_key_word_marks_the_question_as_covered() -> None:
    docs = [
        _doc("Square numbers: 1, 4, 9, 16."),
        _doc("A pinch of history: in ancient Sanskrit works the term varga meant square numbers."),
    ]
    g = in_context_guidance("Tell me about the history of square numbers.", docs, spoken=True)
    assert g.startswith("CHAPTER CONTEXT COVERS THIS")
    assert "isn't in the chapter" in g


def test_no_hint_when_no_single_passage_has_all_key_words() -> None:
    docs = [_doc("Square numbers: 1, 4, 9, 16."), _doc("History of the Marathas.")]
    assert in_context_guidance("Tell me about the history of square numbers.", docs) == ""
    assert in_context_guidance("why?", docs) == ""


def test_hint_quotes_the_rare_word_not_the_common_one() -> None:
    docs = [
        _doc(
            "Square numbers 1, 4, 9. Cube numbers 8, 27. 1.3 A Pinch of History The first known "
            "list of perfect squares was compiled by the Babylonians around 1700 BCE."
        )
    ]
    g = in_context_guidance("Tell me about the history of square numbers.", docs)
    assert "Pinch of History" in g
    assert "Babylonians" in g
