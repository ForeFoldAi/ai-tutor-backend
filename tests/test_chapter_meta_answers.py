"""Whole-chapter / topic-list answers — voice + text quality without breaking narrow asks."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from app.config import VOICE_PROMPT_CHAPTER_WORDS, VOICE_PROMPT_MAX_WORDS
from app.modules.student_learning.topic_progress import (
    format_chapter_topics_list_answer,
    is_chapter_topics_list_query,
    is_topics_left_query,
    topics_from_retrieved_docs,
)
from app.services.chapter_scope import (
    is_current_lesson_query,
    is_gap_check_query,
    resolve_chapter_awareness_turn,
)
from app.services.conversation_context import resolve_conversation_context
from app.services.science_experiment.service import should_use_interactive_science_experiment
from app.services.section_retrieval import query_breadth
from app.services.voice_chapter_vocab import is_chapter_overview_request
from app.services.voice_prompts import voice_word_limit
from app.services.chat_service.dialogue import _chapter_meta_prompt_override


def test_topics_present_detected_as_list_not_left():
    q = "What topics are present in this chapter?"
    assert is_chapter_topics_list_query(q)
    assert not is_topics_left_query(q)
    assert is_current_lesson_query(q)
    assert query_breadth(q) == "chapter"


def test_topics_remaining_stays_left_query():
    q = "what topics are remaining in this chapter"
    assert is_topics_left_query(q)
    assert not is_chapter_topics_list_query(q)


def test_explain_this_chapter_keeps_student_words():
    q = "explain this chapter"
    chapter = "4. Electricity: Magnetic and Heating Effects"
    ctx = resolve_conversation_context(q, chapter=chapter)
    assert ctx.intent_method == "chapter_overview"
    assert ctx.retrieval_query.startswith(q)
    assert "Electricity" in ctx.retrieval_query
    assert query_breadth(ctx.retrieval_query) == "chapter"

    early, effective, _a, guidance = asyncio.run(
        resolve_chapter_awareness_turn(
            q,
            docs=[],
            conversation_history=None,
            collection_name="CBSE_CLASS_8_Science",
            chapter_ids=["770"],
            chapter_names=[chapter],
            board="CBSE",
            class_level="CLASS_8",
            subject_name="Science",
            scope_query=ctx.retrieval_query,
        )
    )
    assert early is None
    assert effective == q
    assert "CURRENT LESSON" in guidance
    override = _chapter_meta_prompt_override(effective)
    assert override is not None
    assert "EVERY main topic" in override["instruction"]


def test_gap_check_reviews_the_chapter_not_a_new_topic():
    q = "do you miss anything?"
    chapter = "4. Electricity: Magnetic and Heating Effects"
    history = [
        {"role": "user", "content": "explain this chapter"},
        {"role": "assistant", "content": "Electric current has a magnetic effect and a heating effect."},
    ]
    assert is_gap_check_query(q)
    assert query_breadth(q) == "chapter"
    ctx = resolve_conversation_context(q, conversation_history=history, chapter=chapter)
    assert ctx.intent_method == "gap_check"
    assert ctx.followup_type == "continue_explanation"
    assert ctx.retrieval_query.startswith(q)
    assert "do you miss anything?" != ctx.retrieval_query

    early, effective, _a, guidance = asyncio.run(
        resolve_chapter_awareness_turn(
            q,
            docs=[],
            conversation_history=history,
            collection_name="CBSE_CLASS_8_Science",
            chapter_ids=["770"],
            chapter_names=[chapter],
            board="CBSE",
            class_level="CLASS_8",
            subject_name="Science",
            scope_query=ctx.retrieval_query,
        )
    )
    assert early is None
    assert effective == q
    assert "GAP CHECK" in guidance
    override = _chapter_meta_prompt_override(effective)
    assert override is not None
    assert "did not already teach" in override["instruction"]


def test_explain_whole_chapter_is_overview():
    assert is_chapter_overview_request("Explain the whole chapter")
    assert is_chapter_overview_request("explain this chapter from start to end")
    assert query_breadth("Explain the whole chapter") == "chapter"


def test_voice_word_cap_rises_for_chapter_meta_only():
    ctx = " ".join(["reflection refraction mirrors lenses prism"] * 40)
    assert voice_word_limit(query="what is refraction?", context=ctx) == VOICE_PROMPT_MAX_WORDS
    assert (
        voice_word_limit(query="Explain the whole chapter", context=ctx)
        == VOICE_PROMPT_CHAPTER_WORDS
    )
    assert (
        voice_word_limit(query="What topics are present in this chapter?", context=ctx)
        == VOICE_PROMPT_CHAPTER_WORDS
    )


def test_format_topics_list_text_and_spoken():
    topics = [
        {"key": "a", "title": "Reflection of light", "section_number": "9.1"},
        {"key": "b", "title": "Spherical mirrors", "section_number": "9.2"},
    ]
    text = format_chapter_topics_list_answer(topics, chapter_label="Light", spoken=False)
    assert "1. 9.1 Reflection of light" in text
    assert "2. 9.2 Spherical mirrors" in text
    assert "Which topic would you like to learn first?" in text
    assert "```" not in text

    spoken = format_chapter_topics_list_answer(topics, chapter_label="Light", spoken=True)
    assert "Topic 1: 9.1 Reflection of light." in spoken
    assert "Topic 2: 9.2 Spherical mirrors." in spoken
    assert "Which topic should we start with?" in spoken
    assert "\n" not in spoken.strip()


def test_topics_from_docs_parses_numbered_headings():
    docs = [
        SimpleNamespace(
            page_content=(
                "9.1 Reflection of light\n"
                "Light bounces off surfaces.\n"
                "9.2 Spherical mirrors\n"
                "Concave and convex.\n"
                "9.10 Dispersion of white light by a glass prism\n"
            ),
            metadata={"page": 1},
        )
    ]
    topics = topics_from_retrieved_docs(docs, chapter_name="Light")
    titles = [t["title"] for t in topics]
    assert "Reflection of light" in titles
    assert "Spherical mirrors" in titles
    assert "Dispersion of white light by a glass prism" in titles
    # Numeric order: 9.2 before 9.10
    nums = [t.get("section_number") for t in topics]
    assert nums.index("9.2") < nums.index("9.10")


def test_science_experiment_skipped_for_chapter_meta():
    assert not should_use_interactive_science_experiment(
        subject_name="Science",
        answer_type="short-answer",
        query="What topics are present in this chapter?",
        class_level="CLASS_10",
    )
    assert not should_use_interactive_science_experiment(
        subject_name="Science",
        answer_type="paragraph",
        query="Explain the whole chapter",
        class_level="CLASS_10",
    )


def test_chapter_meta_prompt_override_forbids_quiz_menu():
    ov = _chapter_meta_prompt_override("Explain the whole chapter")
    assert ov is not None
    assert "EVERY" in ov["instruction"] or "every" in ov["instruction"].lower()
    assert "quiz" in ov["instruction"].lower()

    lst = _chapter_meta_prompt_override("What topics are present in this chapter?")
    assert lst is not None
    assert "list" in lst["instruction"].lower() or "EVERY" in lst["instruction"]


def test_topic_summary_wording_gets_a_walkthrough_not_bare_names():
    from app.modules.student_learning.topic_progress import is_chapter_topics_list_query

    for q in (
        "Can you summarize the chapters topics present under this chapter?",
        "give me a summary of all topics",
        "summary of the topics in this chapter",
        "sumarize the chaptr plz",
        "chapter summary pls",
    ):
        assert is_chapter_overview_request(q), q
        assert not is_chapter_topics_list_query(q), q
    assert is_chapter_topics_list_query("what topics are present in this chapter?")
    assert not is_chapter_overview_request("what is urbanisation?")


def test_maths_chapter_summary_keeps_the_walkthrough_instructions():
    from app.services.chat_service.prompts import _build_chat_messages

    for level in ("CLASS_5", "CLASS_8", "CLASS_10"):
        messages = _build_chat_messages(
            "Can you summarize the chapters topics present under this chapter?",
            "CHAPTER TOPICS: 1. A 2. B",
            class_level=level,
            subject_name="Mathematics",
        )
        text = " ".join(str(m["content"]) for m in messages)
        assert "Write the full ordered chapter walkthrough now (every topic)" in text, level


def test_summary_request_covers_every_topic_even_without_ai(monkeypatch):
    """Live 2026-12-26: "Values and Dispositions" has 7 topics; the answer named 2 of them."""
    from types import SimpleNamespace

    import app.modules.student_learning.topic_progress as tp
    import app.services.chapter_topic_summary as cts

    topics = [{"key": f"t{i}", "title": f"Story {i}", "page": i} for i in range(7)]
    chunks = [SimpleNamespace(page_content=f"Text of story {i}.", metadata={"page": i}) for i in range(7)]
    monkeypatch.setattr(tp, "list_chapter_topics", lambda **k: topics)
    monkeypatch.setattr(tp, "_load_chapter_chunks", lambda **k: chunks)
    monkeypatch.setattr(tp, "resolve_chapter_meta_from_upload", lambda db, cid: {})
    cts._cache.clear()

    def ask(q="Can you summarize the chapters topics present under this chapter?", **k):
        return tp.try_chapter_topics_list_reply(object(), query=q, chapter_ids=["753"], chapter="Values", **k)

    def down(*a, **k):
        raise RuntimeError("no quota")

    monkeypatch.setattr("app.services.llm_client.complete_sync", down)
    assert all(f"{i + 1}. Story {i}" in ask() for i in range(7))

    # Topic 3 left out by the AI: still listed.
    lines = "\n".join(f"{i}| About story {i - 1}." for i in range(1, 8) if i != 3)
    monkeypatch.setattr("app.services.llm_client.complete_sync", lambda *a, **k: lines)
    text = ask()
    assert "1. **Story 0**: About story 0." in text
    assert "3. **Story 2**" in text
    assert "7. **Story 6**: About story 6." in text
    assert "Topic 7: Story 6. About story 6." in ask(spoken=True)
    assert ask("explain the whole chapter") is None
    assert ask("give a detailed summary of the chapter") is None
    assert "About" not in ask("list the topics")


def test_summary_text_budget_goes_to_long_topics():
    from app.services.chapter_topic_summary import _shares

    assert _shares([100, 5000, 9000], 6100) == [100, 3000, 3000]
    assert _shares([10, 20], 1000) == [10, 20]
