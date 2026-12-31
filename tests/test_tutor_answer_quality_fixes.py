"""Chat storage extras, delete/rename threads, chapter access, hybrid retrieval, query rewrite, sources."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from langchain_core.documents import Document

from app.modules.student_learning import chapter_access
from app.modules.student_learning.tutor_chat_storage import sanitize_chat_messages, parse_chat_storage
from app.services import hybrid_retrieval as hr
from app.services.query_rewrite import needs_rewrite


# --- chat storage ------------------------------------------------------------------------

def test_rich_extras_survive_save_and_unknown_keys_drop():
    out = sanitize_chat_messages(
        [
            {
                "id": "a1",
                "role": "assistant",
                "content": "Refraction is bending of light.",
                "extras": {
                    "related_images": [{"url": "/x.png", "caption": "Fig 9.10"}],
                    "sources": [{"section_number": "9.3", "section_title": "Refraction", "page": 12}],
                    "grounded": True,
                    "evil": "<script>",
                },
            }
        ]
    )
    assert out[0]["extras"]["related_images"][0]["url"] == "/x.png"
    assert out[0]["extras"]["sources"][0]["section_number"] == "9.3"
    assert "evil" not in out[0]["extras"]


def test_oversized_panels_are_dropped_but_text_kept():
    big = {"steps": ["x" * 1000] * 100}
    out = sanitize_chat_messages(
        [{"id": "a", "role": "assistant", "content": "ok", "extras": {"math_lesson": big, "grounded": True}}]
    )
    assert out[0]["content"] == "ok"
    assert "math_lesson" not in out[0]["extras"]
    assert out[0]["extras"]["grounded"] is True


def test_renamed_flag_roundtrips():
    doc = parse_chat_storage(
        {"v": 2, "active_thread_id": "t1", "threads": [{"id": "t1", "title": "Mine", "renamed": True, "messages": [{"id": "1", "role": "user", "content": "hi"}]}]}
    )
    assert doc["threads"][0]["renamed"] is True
    assert doc["threads"][0]["title"] == "Mine"


# --- chapter access ----------------------------------------------------------------------

def _user(role="STUDENT", uid=7):
    return SimpleNamespace(id=uid, role=role)


def test_student_blocked_outside_enrolled_chapters(monkeypatch):
    chapter_access.forget_user(7)
    monkeypatch.setattr(chapter_access, "allowed_chapter_ids", lambda db, u: frozenset({1, 2}))
    chapter_access.assert_chapter_access(None, _user(), ["1", "2"])
    with pytest.raises(HTTPException) as exc:
        chapter_access.assert_chapter_access(None, _user(), ["1", "99"])
    assert exc.value.status_code == 403


def test_tutor_not_restricted(monkeypatch):
    monkeypatch.setattr(chapter_access, "allowed_chapter_ids", lambda db, u: frozenset())
    chapter_access.assert_chapter_access(None, _user(role="TUTOR"), ["99"])


def test_lookup_failure_fails_open(monkeypatch):
    def boom(db, u):
        raise RuntimeError("db down")

    monkeypatch.setattr(chapter_access, "allowed_chapter_ids", boom)
    chapter_access.assert_chapter_access(None, _user(), ["99"])


# --- hybrid retrieval --------------------------------------------------------------------

def _doc(text, page=0, score=None):
    meta = {"textbook_upload_id": "5", "page": page}
    if score is not None:
        meta["_retrieval_score"] = score
    return Document(page_content=text, metadata=meta)


CHAPTER = [
    _doc("The emergent ray is parallel to the incident ray after passing a rectangular glass slab.", 3),
    _doc("A concave mirror forms a real and inverted image when the object is beyond the focus.", 5),
    _doc("Plants make food by photosynthesis using sunlight and chlorophyll.", 9),
    _doc("Snell's law: the ratio of sine of angle of incidence to sine of refraction is constant.", 4),
]


def test_bm25_finds_exact_terms_and_rejects_low_coverage():
    hits = hr.bm25_search("emergent ray glass slab", CHAPTER, cache_key="t1")
    assert hits and "emergent ray" in hits[0].page_content
    # Only one shared content word out of four: not enough coverage.
    assert hr.bm25_search("cricket world cup mirror", CHAPTER, cache_key="t1") == []
    # Results are copies: the cached chapter chunks are never mutated.
    assert "_bm25_score" not in CHAPTER[0].metadata


def test_rrf_fusion_merges_duplicates():
    dense = [CHAPTER[1], CHAPTER[0]]
    kw = [CHAPTER[0]]
    fused = hr.rrf_fuse(dense, kw)
    assert fused[0].page_content == CHAPTER[0].page_content
    assert len(fused) == 2


def test_hybrid_rank_fails_open_without_reranker(monkeypatch):
    monkeypatch.setattr(hr, "_get_reranker", lambda: None)
    out = hr.hybrid_rank("snell's law refraction", [CHAPTER[1]], CHAPTER, cache_key="t2", limit=5)
    assert any("Snell" in d.page_content for d in out)


# --- follow-up rewrite gate ----------------------------------------------------------------

HIST = [{"role": "user", "content": "what is refraction"}, {"role": "assistant", "content": "Refraction is..."}]


def test_rewrite_only_for_context_dependent_followups(monkeypatch):
    import app.services.query_rewrite as qr

    monkeypatch.setattr(qr, "ENABLED", True)
    assert needs_rewrite("why it bends tho??", HIST)
    assert not needs_rewrite("ok", HIST)
    assert not needs_rewrite("why it bends", [])
    assert not needs_rewrite(
        "explain the full process of image formation by a convex lens for all object positions please in detail",
        HIST,
    )


# --- sources -----------------------------------------------------------------------------

def test_sources_from_docs_dedupes_sections():
    from app.services.chat_service.qa import sources_from_docs

    docs = [
        Document(page_content="a", metadata={"section_number": "9.3", "section_title": "Refraction", "page": 11}),
        Document(page_content="b", metadata={"section_number": "9.3", "section_title": "Refraction", "page": 12}),
        Document(page_content="c", metadata={"page": 20}),
    ]
    src = sources_from_docs(docs)
    assert src[0] == {"section_number": "9.3", "section_title": "Refraction", "page": 12}
    assert src[1]["page"] == 21
    assert len(src) == 2


# --- live-test fixes (2026-11-29) ----------------------------------------------------------

def test_prompt_budget_trims_only_excerpts():
    from app.services.chat_service.llm import fit_prompt_budget

    system = {"role": "system", "content": "Rules mention CHAPTER CONTEXT. " * 300}
    user = {
        "role": "user",
        "content": "TEXTBOOK SCOPE: teach friction.\n\n" + ("Friction opposes motion. " * 800)
        + "\n\nSTUDENT'S QUESTION:\nwhy does a ball stop?\n\nAnswer:",
    }
    out = fit_prompt_budget([system, user], 18000)
    assert out[0]["content"] == system["content"]
    assert out[-1]["content"].endswith("Answer:") and "TEXTBOOK SCOPE" in out[-1]["content"]
    assert sum(len(m["content"]) for m in out) <= 18200


def test_heading_match_is_whole_word():
    from app.services.section_heading import title_match_score

    assert title_match_score("why does a ball stop rolling", "to") == 0.0
    assert title_match_score("tell me about floating and sinking", "Floating and Sinking") >= 85


def test_long_question_headings_kept_as_topics():
    from app.modules.student_learning.topic_progress import _looks_like_heading

    assert _looks_like_heading("What Can a Force Do to the Objects on Which It Is Applied?")
    assert not _looks_like_heading("Friction between two surfaces due to irregularities in them")


def test_science_lab_only_when_asked():
    from app.services.science_experiment.service import wants_science_lab

    assert not wants_science_lab("what is force exactly? like in simple words")
    assert wants_science_lab("show me how friction works")
    assert wants_science_lab("calculate pressure if force is 40 N on 200 cm2")


def test_fallback_skips_exercise_chunks():
    from app.services.chat_service.qa import _best_chunk_fallback

    docs = [
        Document(page_content="State whether True or False. Due to friction, the speed of the ball rolling on a flat ground increases always.", metadata={"page": 16}),
        Document(page_content="Friction is a force that opposes motion between two surfaces in contact with each other. It slows a rolling ball until it stops.", metadata={"page": 6}),
    ]
    out = _best_chunk_fallback("why does a ball stop rolling", docs)
    assert "opposes motion" in out and "True or False" not in out


# --- multi-subject test fixes (2026-11-30) ---------------------------------------------------

def test_figure_caption_cleaner():
    from app.services.image_service.caption_search import caption_after_figure_label, requested_kind

    assert caption_after_figure_label("Fig. 3.9. Chhatrapati Shivaji’s Kingdom R. Narmada", "3.9") == "Chhatrapati Shivaji’s Kingdom"
    assert caption_after_figure_label("(present-day Daulatabad … Fig. 3.4. Postal stamp showing Sant Tukaram", "3.4") == "Postal stamp showing Sant Tukaram"
    assert requested_kind("show me the map of the maratha empire") == "map"
    assert requested_kind("explain friction") is None


def test_lens_questions_get_the_optics_lab_on_the_lens():
    from app.services.science_experiment.experiment_catalog import match_science_experiment
    from app.services.science_experiment.service import finalize_science_answer

    q = "show me how a convex lens forms an image"
    assert match_science_experiment(q, "CLASS_8")["experiment"]["experimentType"] == "light-optics-bench"
    _clean, exp = finalize_science_answer("A convex lens bends light.", q, class_level="CLASS_8", subject_name="Science", allow_llm_pass2=False)
    setup = next(s for s in exp["experiment"]["sliders"] if s["id"] == "setup")
    assert setup["default"] == 2 and setup["choices"][2] == "Convex lens"


def test_lesson_theme_questions_are_in_chapter():
    from app.services.chapter_scope import is_current_lesson_query

    assert is_current_lesson_query("what is the main message of this lesson")
    assert not is_current_lesson_query("who won the cricket world cup")


def test_assistant_title_match_is_whole_word():
    from app.modules.student_assistant.service import _norm, _title_match_score

    q = _norm("explain refraction of light with an example")
    assert _title_match_score(q, "1: Wit and Wisdom") == 0
    assert _title_match_score(q, "10. Light: Mirrors and Lenses") >= 2


# --- open-items round (2026-11-30) ------------------------------------------------------------

def test_stock_checkin_tail_is_dropped_but_real_questions_stay():
    from app.services.chat_service.qa import _StockCheckinTail

    def run(text):
        t = _StockCheckinTail()
        out = "".join(t.feed(text[i:i + 5]) for i in range(0, len(text), 5))
        return out + t.flush()

    assert "make sense" not in run("Friction slows the ball. Does that make sense?")
    assert run("Friction slows it. So what slows the ball down?").endswith("down?")
    assert run("Friction slows it.\n\nWould you like an example?").endswith("example?")


def test_account_questions_skip_textbook_scope():
    from app.modules.student_assistant.service import _PLATFORM_QUERY_RE

    assert _PLATFORM_QUERY_RE.search("what subjects do i have and how am i doing?")
    assert not _PLATFORM_QUERY_RE.search("explain refraction of light")


def test_caption_tidy_and_broken_detection():
    from app.services.image_service.caption_search import better_caption, caption_looks_broken, tidy_caption

    assert tidy_caption(better_caption("Converging sunlight on", "Fig. 10.19: Converging sunlight on", "10.19")) == "Converging sunlight"
    assert caption_looks_broken("Diagram — otted square have double the quare? structions in")
    assert not caption_looks_broken("Doubling a Square")


def test_text_heavy_score_separates_text_from_figure():
    import io

    import numpy as np
    from PIL import Image, ImageDraw

    from app.services.image_service.text_heavy import THRESHOLD, text_row_fraction

    page = Image.new("RGB", (600, 400), "white")
    d = ImageDraw.Draw(page)
    for y in range(10, 390, 14):
        d.text((10, y), "The surface of the water drop is curved outward like a lens " * 2, fill="black")
    photo = Image.fromarray((np.random.default_rng(0).random((400, 600, 3)) * 80 + 120).astype("uint8"))
    as_bytes = lambda im: (lambda b: (im.save(b, "PNG"), b.getvalue())[1])(io.BytesIO())  # noqa: E731
    assert text_row_fraction(as_bytes(page)) >= THRESHOLD
    assert text_row_fraction(as_bytes(photo)) < THRESHOLD


def test_pythagoras_panel_opens_on_question_numbers():
    from app.services.math_lesson.service import safe_finalize_math_answer

    _c, lesson = safe_finalize_math_answer(
        "The hypotenuse is 10 cm because 6^2 + 8^2 = 100.",
        "find the hypotenuse if the two sides are 6 cm and 8 cm",
        class_level="CLASS_8",
        subject_name="Mathematics - II",
    )
    viz = lesson["visualization"]
    assert viz["visualizationType"] == "pythagoras"
    assert {s["id"]: s["default"] for s in viz["sliders"]} == {"a": 6.0, "b": 8.0}


def test_question_topic_beats_models_lab_pick():
    import json

    from app.services.science_experiment.service import finalize_science_answer

    fence = json.dumps({
        "conceptName": "x", "subject": "physics", "kind": "concept",
        "experiment": {"experimentType": "force-pressure-lab", "title": "t",
                       "sliders": [{"id": "force", "label": "F", "min": 1, "max": 10, "step": 1, "default": 5}],
                       "threeViews": {"realWorld": {"title": "a"}, "microscopic": {"title": "b"}, "scientific": {"title": "c"}}},
    })
    _c, exp = finalize_science_answer(
        f"Particles vibrate.\n```science-experiment\n{fence}\n```",
        "show me how particles move in solids, liquids and gases",
        class_level="CLASS_8", subject_name="Science", allow_llm_pass2=False,
    )
    assert exp["experiment"]["experimentType"] == "states-of-matter-lab"


# --- Quadrilaterals / voice / Quick Start fixes (2026-11-30) ---


def test_tts_speaks_unit_abbreviations():
    from app.services.tts_sanitize import sanitize_for_tts as f

    assert f("It holds 2 L and 500 mL.") == "It holds 2 L and 500 millilitres."
    assert f("Pour 1 mL now") == "Pour 1 millilitre now"
    assert "5 kilolitres" in f("5 kL of water")
    assert f("1 lt") == "1 litre"
    assert "24 square centimetres" in f("Area is 24 cm².")
    assert "1000 cubic centimetres" in f("Volume 1000 cm³")
    assert "4 square centimetres" in f("4 sq. cm")
    # Algebra stays algebra.
    assert f("m² + n²") == "m squared + n squared"


def test_quadrilateral_questions_get_quadrilateral_panel():
    from app.services.math_lesson.service import finalize_math_answer

    cases = {
        "What is a kite?": "Kite",
        "Explain the diagonals of a rectangle": "Rectangle",
        "Three angles of a quadrilateral are 90, 110 and 70 degrees. Find the fourth angle.": None,
        "What is a trapezium?": "Trapezium",
    }
    for q, shape in cases.items():
        _, lesson = finalize_math_answer(
            "A four-sided shape.", q, class_level="CLASS_8", subject_name="Mathematics - I", allow_llm_pass2=False
        )
        viz = (lesson or {}).get("visualization") or {}
        assert viz.get("visualizationType") == "quadrilateral-morph", q
        if shape:
            assert viz.get("initialShape") == shape, q
    _, lesson = finalize_math_answer(
        "They are equal.", "Explain the diagonals of a rectangle", class_level="CLASS_8",
        subject_name="Mathematics - I", allow_llm_pass2=False,
    )
    assert lesson["visualization"]["showDiagonals"] is True


def test_assistant_topic_terms_ignore_request_words():
    from app.modules.student_assistant.service import _topic_hits, _topic_terms

    assert _topic_terms("give me a problem on parallelograms") == ["parallelogram"]
    assert _topic_hits(["parallelogram"], "In a parallelogram ABCD, opposite sides…") == 1


def test_assistant_scope_follows_latest_chapter_in_history():
    from types import SimpleNamespace as NS

    from app.modules.student_assistant import service as svc

    ch3 = NS(id=1, chapter="3. A Story of Numbers", file_name="")
    ch4 = NS(id=2, chapter="4. Quadrilaterals", file_name="")
    overview = NS(subjects=[NS(subject_name="Mathematics - I", chapters=[ch3, ch4], board="CBSE", class_level="CLASS_8")])
    hist = [
        {"role": "user", "content": "Give me a practice problem on 3. A Story of Numbers"},
        {"role": "assistant", "content": "…"},
        {"role": "user", "content": "Give me a practice problem on 4. Quadrilaterals"},
        {"role": "assistant", "content": "…"},
    ]
    _, _, ch = svc._latest_history_match(overview, hist, None)
    assert ch is ch4


def test_practice_prompt_hints_before_revealing():
    from app.modules.student_assistant.service import _PRACTICE_PROMPT

    assert "do NOT reveal the answer yet" in _PRACTICE_PROMPT


def test_image_select_flags_exercise_figures():
    from app.services.image_service.llm_image_select import _candidate_lines

    line = _candidate_lines([{"figure_number": "", "caption": "Diagram: If not, what is the correct relation (i) What is"}])
    assert "exercise=true" in line


def test_practice_answer_check_evaluates_exactly():
    from app.services.practice_check import safe_eval, student_numbers

    assert safe_eval("360-(80+95+110)") == 75
    assert safe_eval("__import__('os').system('x')") is None
    assert safe_eval("sqrt(6**2+8**2)") == 10
    assert student_numbers("is it 85 degrees?") == [85.0]
    assert student_numbers("give me 2 more") == []


def test_practice_answer_check_block(monkeypatch):
    from app.services import llm_client, practice_check

    monkeypatch.setattr(llm_client, "complete_sync", lambda *a, **k: '{"expressions": ["360-(80+95+110)"], "unit": "°"}')
    hist = [{"role": "assistant", "content": "Three angles are 80°, 95° and 110°. Find the fourth angle."}]
    block = practice_check.answer_check_block("is it 85 degrees?", hist)
    assert "75°" in block and "is WRONG" in block
    assert "is CORRECT" in practice_check.answer_check_block("75", hist)


def test_practice_answer_check_multi_value(monkeypatch):
    from app.services import llm_client, practice_check

    monkeypatch.setattr(
        llm_client, "complete_sync",
        lambda *a, **k: '{"expressions": ["2*360/12", "3*360/12", "4*360/12", "3*360/12"], "unit": "°"}',
    )
    hist = [{"role": "assistant", "content": "Angles are in the ratio 2 : 3 : 4 : 3. Find each angle."}]
    assert "NOT all correct" in practice_check.answer_check_block("60, 90, 120 and 100", hist)
    assert "all CORRECT" in practice_check.answer_check_block("60, 90, 120, 90", hist)


def test_prompt_budget_keeps_latest_turns():
    from app.services.chat_service.llm import fit_prompt_budget

    msgs = [
        {"role": "system", "content": "S" * 15000},
        {"role": "user", "content": "old question " * 100},
        {"role": "assistant", "content": "old answer " * 100},
        {"role": "user", "content": "Give me a word problem on squares"},
        {"role": "assistant", "content": "A square garden has a side of 7 metres. How much fencing?"},
        {"role": "user", "content": "CHAPTER CONTEXT (use this first):\n" + "x " * 3000 + "\nSTUDENT'S QUESTION:\nexplain with the formula"},
    ]
    out = fit_prompt_budget(msgs, 18000)
    text = " ".join(m["content"] for m in out)
    assert "square garden has a side of 7 metres" in text
    assert "explain with the formula" in text


def test_voice_maths_answer_layout():
    from app.services.math_lesson.worked_solution import display_text, normalize_worked_solution, wants_layout

    board = normalize_worked_solution({
        "title": "Perimeter of a square", "formula": "P = 4 × s",
        "given": [{"label": "side s", "value": "5 m"}],
        "steps": [{"text": "Put s = 5 in the formula", "show": "P = 4 × 5", "expression": "4*5", "unit": "m"}],
        "reveal_answer": True,
    })
    assert board["steps"][0]["result"] == "20 m"
    text = display_text(
        "No worries. Let's use the formula. Perimeter equals 4 times the side. Your side is 5 meters. "
        "So, 4 times 5 is 20. The fencing needed is 20 meters. Simple, right?",
        board,
    )
    assert "**Formula:** P = 4 × s" in text and "**Given:** side s = 5 m" in text
    assert "P = 4 × 5 = **20 m**" in text and "**Answer:** The fencing needed is **20 meters**." in text
    assert text.startswith("No worries. Let's use the formula.") and text.endswith("Simple, right?")
    assert wants_layout("Can you explain me with the formula?")
    assert not wants_layout("Give me a word problem on the perimeter of a square.")
    # Live voice test 2027-01-01: questions about the idea came back as a calculation.
    assert not wants_layout("Wait, wait, when answer, wait, can you explain what is cube?")
    assert not wants_layout(
        "But my friend told me that cube is a 3D object where there will be 3 dimensions and in coordinate "
        "properties there will be 3 angles. I know these concepts but I don't know the connectivity between "
        "them. Could you please sort out for me and explain what the cube is exactly?"
    )
    assert wants_layout("Can you explain what is the volume of a cube of side 3 cm?")
    assert wants_layout("I don't understand, how do I solve it?")
