"""Regression tests for problems found in the live chapter audit (2026-12-14).

Each test names the student turn that went wrong on production textbooks. No LLM, no network.
"""

from __future__ import annotations

import asyncio

import pytest

TOPICS = [
    {"key": "a", "title": "Reading and writing large numbers"},
    {"key": "b", "title": "Nearest Tens (10s), Hundreds (100s), and Thousands (1,000s)"},
    {"key": "c", "title": "Travelling, Now and Then"},
    {"key": "d", "title": "Activity"},
    {
        "key": "e",
        "title": "Mapping the Earth",
        "subtopics": [{"key": "e1", "title": "Latitudes"}, {"key": "e2", "title": "Longitudes"}],
    },
]


def _hist(*pairs):
    out = []
    for u, a in pairs:
        out += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    return out


# --- "ok, next" taught the same topic again (every subject) --------------------------------


@pytest.mark.parametrize(
    "q",
    ["ok, next", "Next topic please", "move on", "what's next?", "ok let's continue",
     "Let's continue from where we stopped last time.", "teach me the next topic"],
)
def test_next_requests_detected(q):
    from app.services.next_topic import is_next_topic_request

    assert is_next_topic_request(q)


@pytest.mark.parametrize(
    "q",
    ["next, what is a covalent bond", "I still don't understand", "What comes next in the food chain?",
     "explain latitudes"],
)
def test_topic_questions_are_not_next_requests(q):
    from app.services.next_topic import is_next_topic_request

    assert not is_next_topic_request(q)


def test_next_after_start_moves_to_second_topic():
    """Class 5 maths: the start reply used 'thousands' — that must not count as topic 2."""
    from app.services.next_topic import next_unit

    hist = _hist((
        "Let's start this chapter. Teach me from the beginning.",
        "Imagine 1,000 toy blocks. Keep adding 1,000s. Ten Thousands sits left of Thousands; "
        "13,520 has 1 Ten Thousand, 3 Thousands, 5 Hundreds, 2 Tens.",
    ))
    topic, unit, last = next_unit(TOPICS, hist)
    assert unit.startswith("Nearest Tens")
    assert last == "Reading and writing large numbers"


def test_junk_activity_topic_is_skipped_and_subtopics_follow_order():
    from app.services.next_topic import next_unit

    hist = _hist(
        ("start the chapter", "Reading and writing large numbers ..."),
        ("next", "Nearest tens, hundreds and thousands: rounding ..."),
        ("next", "Travelling now and then: long trips ..."),
    )
    topic, unit, _ = next_unit(TOPICS, hist)
    assert (topic, unit) == ("Mapping the Earth", "Latitudes")


def test_topic_list_reply_does_not_count_as_taught():
    from app.services.next_topic import next_unit

    listing = "Topics: Reading and writing large numbers; Travelling, Now and Then; Latitudes; Longitudes"
    topic, unit, last = next_unit(TOPICS, _hist(("which topics are there?", listing)))
    assert unit == "Reading and writing large numbers" and last == ""


def test_next_topic_query_rewrites_bare_next(monkeypatch):
    import app.services.next_topic as nt

    monkeypatch.setattr(nt, "chapter_topics", lambda *a, **k: TOPICS)
    hist = _hist(("Teach me from the beginning", "Reading and writing large numbers: lakhs ..."))
    q = nt.next_topic_query("ok, next", hist, chapter_ids=["886"])
    assert q and "Nearest Tens" in q and "do not repeat" in q.lower()
    assert nt.next_topic_query("What is a lakh?", hist, chapter_ids=["886"]) is None
    monkeypatch.setenv("NEXT_TOPIC_ROUTING", "0")
    assert nt.next_topic_query("ok, next", hist, chapter_ids=["886"]) is None


def test_new_chat_continue_uses_saved_progress(monkeypatch):
    import app.modules.student_learning.topic_progress as tp
    import app.services.next_topic as nt

    monkeypatch.setattr(
        tp,
        "resume_snapshot",
        lambda **k: {
            "topics_covered": 2,
            "current": {"topic": "Travelling, Now and Then", "subtopic": None},
            "next": {"topic": "Mapping the Earth", "subtopic": "Latitudes"},
        },
    )
    q = nt.next_topic_query(
        "Let's continue from where we stopped last time.", [], chapter_ids=["886"], student_key="42"
    )
    assert "Latitudes" in q and "Travelling, Now and Then" in q


# --- wrong interactive panels ---------------------------------------------------------------


def test_textbook_exercise_word_is_not_a_body_health_lab():
    """Class 10 carbon chapter opened 'human-body-system-3d' because of 'this simple exercise'."""
    from app.services.interactive_templates import extract_typed_params

    vt, _, _ = extract_typed_params(
        "Activity 4.1: list ten items. This simple exercise helps you see carbon compounds.", "science"
    )
    assert vt != "human-body-system-3d"
    vt, _, _ = extract_typed_params("Regular exercise and a balanced diet keep the body healthy.", "science")
    assert vt == "human-body-system-3d"


def _math_panel(text: str, cls: str = "CLASS_6") -> str | None:
    from app.services.math_lesson.service import build_fallback_math_lesson

    return (build_fallback_math_lesson(text, cls).get("visualization") or {}).get("visualizationType")


def test_each_time_or_last_time_is_not_a_clock_lesson():
    assert _math_panel("Use the same radius each time you draw the arcs to bisect the angle.") != "clock-time"
    assert _math_panel("Let's continue from where we stopped last time. 45,867 in words.") != "clock-time"
    assert _math_panel("What time does the clock show? The hour hand is at 3.", "CLASS_3") == "clock-time"


def test_income_tax_percentage_is_not_compound_interest():
    from app.services.math_lesson.visual_matcher import _AFFINITY

    def best(q: str) -> str | None:
        hits = [(w, t) for rx, t, w in _AFFINITY if rx.search(q)]
        return max(hits)[1] if hits else None

    assert best("Income 5,00,000 rupees, tax rate 12%. How much tax?") == "percent-circle"
    assert best("Find the compound interest on Rs 5000 at 10% compounded annually") == "compound-interest-visual"


# --- "Show me a picture from this lesson" repeated the previous answer word for word ---------


def test_picture_request_keeps_topic_but_asks_for_picture():
    from app.services.chapter_scope import resolve_chapter_awareness_turn

    prior = "What is the main message of 'I Can Take Care of Myself'?"
    early, effective, _a, guidance = asyncio.run(
        resolve_chapter_awareness_turn(
            "Show me a picture from this lesson.",
            docs=[],
            conversation_history=_hist((prior, "The main message is self-reliance.")),
            collection_name="STATE_BOARD_CLASS_8_ENGLISH",
            chapter_ids=["331"],
            chapter_names=["Chapter 7.C: Reading C. I Can Take Care of Myself"],
            board="STATE_BOARD",
            class_level="CLASS_8",
            subject_name="ENGLISH",
        )
    )
    assert early is None
    assert effective != prior and prior in effective and "picture" in effective.lower()
    assert "Never invent" in guidance


# --- junk chapter topics ("4.1 Activity", "4.5 Figure", State Board page header) -------------


@pytest.mark.parametrize(
    "title,ok",
    [
        ("4.1 Activity", False),
        ("4.5 Figure", False),
        ("Government's Gift for Students' Progress", False),
        ("SCERT, TELANGANA", False),
        ("Tables and Shares", True),
        ("Bonding In Carbon – The Covalent Bond", True),
    ],
)
def test_topic_title_noise(title, ok):
    from app.modules.student_learning.topic_progress import _is_usable_topic_title

    assert _is_usable_topic_title(title, numbered=True) is ok


def test_rewritten_next_question_triggers_no_shortcut(monkeypatch):
    """Live re-run: 'Teach me the next topic of this chapter: X' hit the topic-list shortcut,
    so every 'next' printed the topic list instead of teaching."""
    import app.modules.student_learning.topic_progress as tp
    import app.services.next_topic as nt
    from app.modules.student_learning.topic_progress import is_chapter_topics_list_query, is_topics_left_query
    from app.services.chapter_scope import is_gap_check_query, is_image_follow_up_request
    from app.services.voice_chapter_vocab import is_chapter_overview_request

    monkeypatch.setattr(nt, "chapter_topics", lambda *a, **k: TOPICS)
    monkeypatch.setattr(
        tp, "resume_snapshot",
        lambda **k: {"topics_covered": 1, "current": {"topic": "Travelling, Now and Then"},
                     "next": {"topic": "Mapping the Earth", "subtopic": "Latitudes"}},
    )
    hist = _hist(("Teach me from the beginning", "Reading and writing large numbers ..."))
    rewritten = [
        nt.next_topic_query("ok, next", hist, chapter_ids=["886"]),
        nt.next_topic_query("ok, next", [], chapter_ids=["886"]),
        nt.next_topic_query("continue", [], chapter_ids=["886"], student_key="7"),
    ]
    for q in rewritten:
        assert q
        assert not is_chapter_topics_list_query(q), q
        assert not is_topics_left_query(q), q
        assert not is_chapter_overview_request(q), q
        assert not is_gap_check_query(q), q
        assert not is_image_follow_up_request(q), q
        assert not nt.is_next_topic_request(q), q


def test_experiment_request_gets_one_activity_rule():
    """Class 10 carbon: 'show me an experiment for this chapter' got a chapter summary."""
    from app.services.chat_service.turn_rules import asks_for_experiment, build_turn_rules

    assert asks_for_experiment("Can you show me an experiment or lab for this chapter?")
    assert asks_for_experiment("Can you show me an experiment for this?")
    assert not asks_for_experiment("What is a covalent bond?")
    rules = build_turn_rules("Can you show me an experiment or lab for this chapter?")
    assert "EXPERIMENT REQUEST" in rules and "Do NOT summarise the chapter" in rules


def test_out_of_credit_fallback_goes_last(monkeypatch):
    """Live audit: each Groq 429 tried an OpenRouter key already parked for 402 (no credit)."""
    import app.services.llm_client as c
    from app.services import key_pool

    monkeypatch.setattr(c, "llm_base_url_for", lambda f: "https://groq.example/v1")
    monkeypatch.setattr(c, "llm_key_pool_for", lambda f: ["g1", "g2"])
    monkeypatch.setattr(c, "llm_model_for", lambda f: "m")
    monkeypatch.setattr(
        c, "llm_fallback_for",
        lambda f: {"base_url": "https://or.example/v1", "key": "o1", "keys": ["o1"], "model": "fb"},
    )
    key_pool.cool("https://or.example/v1", "o1", 300)
    try:
        order = [t["key"] for t in c._targets("chat")]
        assert order[-1] == "o1" and set(order[:2]) == {"g1", "g2"}
    finally:
        key_pool.cool("https://or.example/v1", "o1", 0)


# --- "what 1+2+3+4+5 =?" in the Quadrilaterals chapter opened a quadrilateral lab ----------

_QUAD_HISTORY = [
    {"role": "user", "content": "Explain trapeziums and kites"},
    {"role": "assistant", "content": "A trapezium is a quadrilateral with one pair of parallel sides."},
]
_SUM_ANSWER = (
    "**To Find**\nThe sum of 1, 2, 3, 4 and 5.\n\n**Concept Behind It**\nThis is a simple addition problem.\n\n"
    "**Solution**\n$$1+2=3$$\n$$3+3=6$$\n$$6+4=10$$\n$$10+5=15$$\n\n**Final Answer**\n**15**"
)


def _panel_type(answer: str, query: str, history) -> str | None:
    from app.services.math_lesson.service import finalize_math_answer

    _, lesson = finalize_math_answer(
        answer, query, class_level="CLASS_8", subject_name="Mathematics - I",
        conversation_history=history, allow_llm_pass2=False,
    )
    return ((lesson or {}).get("visualization") or {}).get("visualizationType")


def test_new_sum_question_ignores_earlier_quadrilateral_turns():
    """'This is a simple addition problem' in the answer made the matcher treat the turn as a
    vague follow-up and borrow 'trapeziums and kites' from history."""
    assert _panel_type(_SUM_ANSWER, "what 1+2+3+4+5 =?", _QUAD_HISTORY) != "quadrilateral-morph"
    assert _panel_type(_SUM_ANSWER, "what 1+2+3+4+5 =?", _QUAD_HISTORY) == _panel_type(
        _SUM_ANSWER, "what 1+2+3+4+5 =?", None
    )


def test_vague_follow_up_still_uses_history():
    from app.services.math_lesson.service import _history_for_visual

    assert _history_for_visual("show it on the lab", _QUAD_HISTORY) == _QUAD_HISTORY
    assert _history_for_visual("why?", _QUAD_HISTORY) == _QUAD_HISTORY
    assert _history_for_visual("what 1+2+3+4+5 =?", _QUAD_HISTORY) is None
    assert _history_for_visual("Find 25% of 80", _QUAD_HISTORY) is None


# --- lab picked for common maths questions (offline sweep 2026-12-14) -----------------------

@pytest.mark.parametrize(
    "cls,q,a,expected",
    [
        ("CLASS_8", "Find 25% of 80", "25% of 80 = 25/100 x 80 = 20.", "percent-circle"),
        ("CLASS_8", "A shirt costs Rs 500 with 10% discount. Find the sale price",
         "Discount = 50, sale price = 450.", "percent-circle"),
        ("CLASS_10", "Find sin 30°", "sin 30° = 1/2. This is a standard value.", "trig-basic"),
        ("CLASS_10", "Find the distance between (1,2) and (4,6)", "d = sqrt(9+16) = 5.", "coordinate"),
        ("CLASS_7", "Simplify 2/3 + 1/4", "2/3 + 1/4 = 8/12 + 3/12 = 11/12.", "fractions"),
        ("CLASS_8", "Find the compound interest on Rs 5000 at 10% per annum for 2 years",
         "A = 5000(1.1)^2 = 6050, CI = 1050.", "compound-interest-visual"),
        ("CLASS_8", "Solve 3x + 5 = 20", "3x = 15, so x = 5.", "algebra-stepper"),
        ("CLASS_9", "Find the hypotenuse if the other sides are 6 and 8", "h² = 36 + 64 = 100, h = 10.", "pythagoras"),
        # Never the per-class default ("Graphs" for all of Class 8). "Square root of 144" now names
        # its topic: Class 8 finds square roots by prime factorisation, so the factor tree (2026-12-15).
        ("CLASS_8", "What is the square root of 144?", "It is 12 because 12 x 12 = 144.", "factor-tree"),
    ],
)
def test_lab_for_common_questions(cls, q, a, expected):
    from app.services.math_lesson.service import finalize_math_answer

    for hist in (None, _QUAD_HISTORY):
        _, lesson = finalize_math_answer(
            a, q, class_level=cls, subject_name="Mathematics", conversation_history=hist, allow_llm_pass2=False
        )
        assert ((lesson or {}).get("visualization") or {}).get("visualizationType") == expected, (q, hist is not None)
