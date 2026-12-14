"""Chapter topic lists: State Board fixes (2026-12-14). No LLM, no network.

Before: 'Changes around us' had 1 topic, 'Budget and Taxation' 2, and titles were cut off
("How did the headmen of") or were captions ("Structure of ethene").
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def _doc(text: str, page: int = 0):
    return SimpleNamespace(page_content=text, metadata={"page": page})


def test_wrapped_sentence_lines_are_not_heading_candidates():
    from app.services.chapter_outline import _candidate_lines

    doc = _doc(
        "Priya wanted to write an article about\n"
        "colours for school magazine. She started observing\n"
        "Satavahanas, who managed to build a large\n"
        "empire which included many parts of the Deccan and more lands too\n"
        "How did the headmen of\n"
        "some clans become kings?\n"
        "Activity-1: Comparing milk and curd\n"
        "Magnets of different shapes\n"
        "We have seen many magnets.\n"
    )
    lines = [t for _, t in _candidate_lines([doc])]
    assert not any(t.startswith("Priya wanted") for t in lines)
    assert not any(t.startswith("Satavahanas") for t in lines)
    assert "How did the headmen of some clans become kings?" in lines
    assert "Activity-1: Comparing milk and curd" in lines
    assert "Magnets of different shapes" in lines


def test_skeleton_over_budget_still_reaches_the_last_page(monkeypatch):
    import app.services.chapter_outline as co

    monkeypatch.setattr(co, "_MAX_SKELETON_CHARS", 600)
    docs = [_doc("\n".join(f"Short Heading Number {p} {i}" for i in range(6)), page=p) for p in range(12)]
    skeleton, _ = co.build_skeleton(docs)
    assert len(skeleton) <= 600
    assert "p11:" in skeleton  # the old code cut the tail: only the first pages reached the model


def test_outline_cache_version_bumped():
    from app.services.chapter_outline import OUTLINE_VERSION, _cache_key

    assert OUTLINE_VERSION >= 3 and "/v3/" in _cache_key(148)


@pytest.mark.parametrize(
    "title,raw,expected",
    [
        ("How did the headmen of", ["How did the headmen of", "some clans become small", "kings?", "Body."],
         "How did the headmen of some clans become small kings?"),
        ("What was Ashoka’s", ["What was Ashoka’s", "dhamma?", "He said"], "What was Ashoka’s dhamma?"),
        ("Conducting Rallies and", ["Conducting Rallies and", "Public Gatherings", "Parties must"],
         "Conducting Rallies and Public Gatherings"),
        ("Big and Small", ["Big and Small", "Look around"], "Big and Small"),
    ],
)
def test_cut_off_titles_are_completed(title, raw, expected):
    from app.services.chapter_outline import _repair_title

    assert _repair_title(title, raw) == expected


def test_section_number_on_its_own_line_is_joined():
    from app.modules.student_learning.topic_progress import _joined_number_lines

    out = _joined_number_lines("11.2\n   Expenditures by the Government\n11.3.1. Direct Taxes\nBody 2.5 kg")
    assert out == ["11.2 Expenditures by the Government", "11.3.1 Direct Taxes", "Body 2.5 kg"]


def test_gap_bridged_only_by_numbers_that_exist():
    from app.modules.student_learning.topic_progress import _contiguous_sections

    rows = [{"section_number": f"11.{n}", "title": t} for n, t in
            [(1, "Role"), (2, "Expenditures"), (3, "Taxes"), (6, "Collection and Evasion of Taxes")]]
    assert [r["section_number"] for r in _contiguous_sections(rows)] == ["11.1", "11.2", "11.3"]
    kept = _contiguous_sections(rows, bridge={4, 5})  # 11.4.1 and "11.5 Project work" exist
    assert [r["section_number"] for r in kept] == ["11.1", "11.2", "11.3", "11.6"]


def test_caption_only_titles_are_dropped(monkeypatch):
    import app.modules.student_learning.topic_progress as tp

    text = ("4.5 Soaps And Detergents Soaps clean.\nFigure 4.7 Figure 4.7 Structure of ethene\n"
            "Figure 4.12 Formation of micelles\nEthanol is used widely.")
    monkeypatch.setattr(tp, "_load_chapter_chunks", lambda **k: [_doc(text)])
    rows = [{"key": "a", "title": "Soaps And Detergents"}, {"key": "b", "title": "Structure of ethene"},
            {"key": "c", "title": "Ethanol", "subtopics": [{"key": "d", "title": "Formation of micelles"}]}]
    out = tp._drop_caption_topics(rows, chapter_id=1)
    assert [r["title"] for r in out] == ["Soaps And Detergents", "Ethanol"]
    assert out[1]["subtopics"] == []


def test_repaired_titles_keep_their_progress_key(monkeypatch):
    import app.modules.student_learning.topic_progress as tp

    monkeypatch.setattr(
        tp, "_load_chapter_chunks",
        lambda **k: [_doc("How did the headmen of\nsome clans become kings?\nThey fought.")],
    )
    rows = [{"key": "how-did-the-headmen-of", "title": "How did the headmen of"}]
    out = tp._repair_topic_titles(rows, chapter_id=1)
    assert out == [{"key": "how-did-the-headmen-of", "title": "How did the headmen of some clans become kings?"}]


@pytest.mark.parametrize(
    "title,ok",
    [("Activity-1: Comparing milk and curd", True), ("4.1 Activity", False), ("Activities", False)],
)
def test_activity_titles(title, ok):
    from app.modules.student_learning.topic_progress import _is_usable_topic_title

    assert _is_usable_topic_title(title, numbered=True) is ok


def test_outline_is_built_at_temperature_zero(monkeypatch):
    import app.services.chapter_outline as co
    import app.services.llm_client as llm

    seen = {}

    def fake(messages, **kw):
        seen.update(kw)
        return '{"topics": []}'

    monkeypatch.setattr(llm, "complete_sync", fake)
    co._llm_pick("p1: Magnets", chapter_name="c", subject_name="s", class_level="CLASS_6")
    assert seen.get("temperature") == 0.0
