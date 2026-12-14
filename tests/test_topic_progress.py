"""Topic-coverage progress — match + topics-left answers."""

from __future__ import annotations

from app.modules.student_learning.topic_progress import (
    _is_usable_topic_title,
    _recompute_pct,
    format_topics_left_answer,
    is_topics_left_query,
    match_topic_keys_for_query,
    topic_key,
)


def test_topics_left_query_detection():
    assert is_topics_left_query("How many topics left?")
    assert is_topics_left_query("what topics are remaining in this chapter")
    assert not is_topics_left_query("what is the monsoon")


def test_match_topic_from_question():
    topics = [
        {"key": topic_key("The Monsoons"), "title": "The Monsoons"},
        {"key": topic_key("Climate Change"), "title": "Climate Change"},
        {"key": topic_key("Factors Determining the Climate"), "title": "Factors Determining the Climate"},
    ]
    keys = match_topic_keys_for_query("Explain the monsoons", topics)
    assert topic_key("The Monsoons") in keys


def test_progress_pct_bounds():
    assert _recompute_pct(10, ["a"], completed=False) == 10
    assert _recompute_pct(4, ["a", "b"], completed=False) == 50
    assert _recompute_pct(4, ["a", "b", "c", "d"], completed=True) == 100


def test_noise_topic_filter():
    assert not _is_usable_topic_title("LET'S REMEMBER")
    assert not _is_usable_topic_title("LET’S REMEMBER")  # curly apostrophe
    assert not _is_usable_topic_title("DON’T MISS OUT")
    assert not _is_usable_topic_title("Chapter")
    assert not _is_usable_topic_title("Mahabaleshwar, Mount Abu, Shimla, Nainital")
    # Cyclone / disaster pedagogy signal boxes — not chapter topics
    assert not _is_usable_topic_title("No Warning")
    assert not _is_usable_topic_title("Warning (Take Action)")
    assert not _is_usable_topic_title("Watch (Be Updated)")
    assert _is_usable_topic_title("The Monsoons")
    assert _is_usable_topic_title("Climate Change")
    assert not _is_usable_topic_title("The Big")  # too vague / incomplete
    assert not _is_usable_topic_title("by changing the direction")


def test_unnumbered_chapter_keeps_ideas_and_drops_map_labels():
    from app.modules.student_learning.topic_progress import is_unnumbered_teaching_heading

    chapter = "Chapter 1 - Natural Resources and Their Use"
    assert is_unnumbered_teaching_heading("Categories of Natural Resources", chapter_name=chapter)
    assert is_unnumbered_teaching_heading("Distribution of Natural Resources", chapter_name=chapter)
    assert is_unnumbered_teaching_heading("Resources: Stewardship", chapter_name=chapter)
    assert is_unnumbered_teaching_heading(
        "Responsible and Wise Use of Natural", chapter_name=chapter
    )
    assert not is_unnumbered_teaching_heading("and Their Use", chapter_name=chapter)
    assert not is_unnumbered_teaching_heading("Natural Resources", chapter_name=chapter)
    assert not is_unnumbered_teaching_heading("Mumbai High", chapter_name=chapter)
    assert not is_unnumbered_teaching_heading("Iron Ore", chapter_name=chapter)
    assert not is_unnumbered_teaching_heading("Fatehgarh Sahib", chapter_name=chapter)
    assert not is_unnumbered_teaching_heading("SBS Nagar", chapter_name=chapter)
    assert not is_unnumbered_teaching_heading("Taran Tarn", chapter_name=chapter)
    assert not is_unnumbered_teaching_heading("Yarlung Tsangpe", chapter_name=chapter)
    assert not is_unnumbered_teaching_heading(
        "Tom Rivett-Carnac in ‘The Future We Choose’", chapter_name=chapter
    )
    assert not is_unnumbered_teaching_heading(
        "A Note on History's Darker Periods", chapter_name=chapter
    )


def test_topics_missing_from_text_ignores_topics_already_named():
    from app.modules.student_learning.topic_progress import topics_missing_from_text

    topics = [
        {"title": "Electromagnets", "section_number": "4.1.1"},
        {"title": "How Does a Battery Generate Electricity?", "section_number": "4.3"},
    ]
    said = "4.1.1 Electromagnets are temporary magnets made with a coil and an iron core."
    missing = topics_missing_from_text(topics, said)
    assert [t["title"] for t in missing] == ["How Does a Battery Generate Electricity?"]
    assert topics_missing_from_text(topics, said + " How Does a Battery Generate Electricity?") == []
    assert not _is_usable_topic_title("Exercises")
    assert not _is_usable_topic_title("Questions")
    assert not _is_usable_topic_title("Summary")


def test_topics_left_answer_lists_remaining():
    ans = format_topics_left_answer(
        {
            "topics_total": 3,
            "progress_pct": 33,
            "covered": [{"key": "a", "title": "Rain"}],
            "remaining": [
                {"key": "b", "title": "Wind"},
                {"key": "c", "title": "Clouds"},
            ],
        },
        chapter_label="Weather",
    )
    assert "Topics left (2)" in ans
    assert "1. Wind" in ans
    assert "Clouds" in ans


_NR_TOPICS = [
    {"key": topic_key("When does Nature become a Resource?"), "title": "When does Nature become a Resource?"},
    {
        "key": topic_key("Categories of Natural Resources"),
        "title": "Categories of Natural Resources",
        "subtopics": [
            {"key": topic_key("Renewable resources"), "title": "Renewable resources"},
            {"key": topic_key("Non-renewable resources"), "title": "Non-renewable resources"},
        ],
    },
    {"key": topic_key("Distribution of Natural Resources"), "title": "Distribution of Natural Resources"},
    {"key": topic_key("The 'Paradox of Plenty'"), "title": "The 'Paradox of Plenty'"},
]


def test_tied_question_credits_scope_not_first_title():
    """'what is natural resources' fits 2 titles equally — the retrieved section decides."""
    assert match_topic_keys_for_query("what is natural resources", _NR_TOPICS) == []
    keys = match_topic_keys_for_query(
        "what is natural resources", _NR_TOPICS, scope_title="When does Nature become a Resource?"
    )
    assert keys == [topic_key("When does Nature become a Resource?")]


def test_subtopic_questions_are_credited():
    assert match_topic_keys_for_query("explain renewable resources", _NR_TOPICS) == [
        topic_key("Renewable resources")
    ]


def test_coverage_gives_partial_credit_for_subtopics():
    from app.modules.student_learning.topic_progress import coverage_pct

    half = [topic_key("Renewable resources")]
    assert coverage_pct(_NR_TOPICS, half, completed=False) == 12  # 0.5 of 1 topic out of 4
    every = [t["key"] for t in _NR_TOPICS if not t.get("subtopics")] + [
        topic_key("Renewable resources"),
        topic_key("Non-renewable resources"),
    ]
    assert coverage_pct(_NR_TOPICS, every, completed=False) == 100


def test_topic_list_answer_shows_subtopics():
    from app.modules.student_learning.topic_progress import format_chapter_topics_list_answer

    text = format_chapter_topics_list_answer(_NR_TOPICS, chapter_label="Natural Resources")
    assert "2. Categories of Natural Resources" in text
    assert "   - Renewable resources" in text


def test_more_progress_phrasings_detected():
    for q in [
        "how much of the chapter is left",
        "what's remaining",
        "how much have I completed",
        "show my progress",
        "what should I study next",
    ]:
        assert is_topics_left_query(q), q


def test_contiguous_sections_keep_real_late_sections():
    from app.modules.student_learning.topic_progress import _contiguous_sections

    rows = [{"key": str(i), "title": str(i), "section_number": f"1.{i}"} for i in range(1, 9)]
    rows.append({"key": "fig", "title": "caption", "section_number": "1.16"})
    kept = [r["section_number"] for r in _contiguous_sections(rows)]
    assert kept == [f"1.{i}" for i in range(1, 9)]


def test_tied_question_credits_topic_from_retrieved_pages():
    from app.modules.student_learning.topic_progress import topic_keys_for_pages

    topics = [
        {"key": "nature", "title": "When does Nature become a Resource?", "page": 1},
        {
            "key": "cat",
            "title": "Categories of Natural Resources",
            "page": 2,
            "subtopics": [
                {"key": "renew", "title": "Renewable resources", "page": 4},
                {"key": "nonrenew", "title": "Non-renewable resources", "page": 7},
            ],
        },
    ]
    assert topic_keys_for_pages(topics, [1, 1, 2]) == ["nature"]
    assert topic_keys_for_pages(topics, [4, 5, 5]) == ["renew"]
    assert topic_keys_for_pages(topics, [2, 3, 3]) == []  # intro of a topic with parts
    assert topic_keys_for_pages([{"key": "x", "title": "X", "section_number": "1.1"}], [3]) == []


def test_chapter_opening_page_maps_to_first_topic():
    from app.modules.student_learning.topic_progress import topic_keys_for_pages

    topics = [
        {"key": "nature", "title": "When does Nature become a Resource?", "page": 1},
        {"key": "dist", "title": "Distribution", "page": 7},
    ]
    assert topic_keys_for_pages(topics, [0]) == ["nature"]


def test_numbered_short_and_list_headings_are_topics():
    from app.modules.student_learning.topic_progress import _is_usable_topic_title as ok

    cn = "6. Pressure, Winds, Storms, and Cyclones"
    assert ok("Pressure", chapter_name=cn, numbered=True)
    assert ok("Cyclone", chapter_name=cn, numbered=True)
    assert ok("Formation of Wind", chapter_name=cn)
    assert ok("Storms, Thunderstorms, and Lightning", chapter_name=cn, numbered=True)
    # Unnumbered text keeps the stricter rules.
    assert not ok("Cyclone", chapter_name=cn)
    assert not ok("For example the", chapter_name=cn)


def test_list_out_topics_phrasings():
    from app.modules.student_learning.topic_progress import is_chapter_topics_list_query as f

    for q in ["list out the topics", "list out all the topics and sub topics", "topics list", "show me the topics"]:
        assert f(q), q
    assert not f("list the uses of coal")
    assert not f("how many topics are left")


_RESUME_TOPICS = [
    {"key": "nature", "title": "When does Nature become a Resource?"},
    {
        "key": "cat",
        "title": "Categories",
        "subtopics": [
            {"key": "life", "title": "Essential for life"},
            {"key": "renew", "title": "Renewable resources"},
            {"key": "nonrenew", "title": "Non-renewable resources"},
        ],
    },
    {"key": "dist", "title": "Distribution"},
]


def test_current_and_next_follow_study_order_and_book_order():
    from app.modules.student_learning.topic_progress import (
        current_topic_key,
        next_topic_pointer,
        pointer_label,
        topic_pointer,
    )

    covered = ["nature", "renew"]
    cur = current_topic_key(_RESUME_TOPICS, covered)
    assert cur == "renew"
    assert pointer_label(topic_pointer(_RESUME_TOPICS, cur)) == "Categories › Renewable resources"
    nxt = next_topic_pointer(_RESUME_TOPICS, set(covered), cur)
    assert nxt["subtopic_key"] == "nonrenew"
    # After the last unfinished part, wrap to the earliest one still open.
    nxt = next_topic_pointer(_RESUME_TOPICS, {"nature", "renew", "nonrenew", "dist"}, "dist")
    assert nxt["subtopic_key"] == "life"
    # Nothing studied: start at the first topic.
    assert next_topic_pointer(_RESUME_TOPICS, set(), None)["topic_key"] == "nature"
    assert next_topic_pointer(_RESUME_TOPICS, set(), None, completed=True) is None


def test_revisited_topic_becomes_current(monkeypatch):
    from types import SimpleNamespace

    from app.modules.student_learning import topic_progress as tp

    row = SimpleNamespace(covered_topics=["nature", "renew"], topics_total=3, status="in_progress",
                          progress_pct=0, completed_at=None)
    monkeypatch.setattr(tp, "ensure_progress_row", lambda *a, **k: row)
    db = SimpleNamespace(flush=lambda: None)
    tp.mark_topic_keys_covered(
        db, user_id=1, chapter_id=1, keys=["nature"], topics=_RESUME_TOPICS,
        subject_name="s", chapter_name="c", scope_key="",
    )
    assert row.covered_topics == ["renew", "nature"]
    assert tp.current_topic_key(_RESUME_TOPICS, row.covered_topics) == "nature"


def test_voice_welcome_says_where_student_stopped():
    from app.services.chat_service.prompts import build_session_greeting

    resume = {
        "topics_total": 6, "topics_covered": 2, "status": "in_progress",
        "current": {"topic": "Pressure", "subtopic": None},
        "next": {"topic": "Formation of Wind", "subtopic": None},
    }
    g = build_session_greeting(student_name="Asha K", chapter="Chapter 6", resume=resume)
    assert "2 of 6 topics" in g and "Last time you studied Pressure" in g
    assert g.endswith("Shall we continue with Formation of Wind?")
    from app.services.chat_service.dialogue import accepted_offer

    assert accepted_offer("yes", [{"role": "assistant", "content": g}])
    # No progress data: the old welcome.
    assert build_session_greeting(student_name="Asha", chapter="Chapter 6").startswith("Hi Asha, welcome back. What")
