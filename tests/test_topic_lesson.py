"""Topic lesson plans: which topic, its exact text, and a grounded plan (no network)."""

from __future__ import annotations

import json

import pytest

import app.services.topic_lesson as tl

TITLES = [
    "Introduction",
    "Population Density in Cities",
    "How do Cities Become Centres of Economic Activities?",
    "What Leads to Urbanisation?",
    "Cities as Cultural Hubs",
    "Challenges Faced by Cities",
    "Planning Our Cities",
]


@pytest.mark.parametrize(
    "ref,current,want",
    [
        ("Let's start with topic 4.", None, 3),
        ("start topic four", None, 3),
        ("teach me the fourth topic", None, 3),
        ("next topic", 3, 4),
        ("next topic", 6, None),
        ("last topic", None, 6),
        ("topic 9", None, None),
        ("Explain What Leads to Urbanisation?", None, 3),
        ("Explain Cities as Cultural Hubs", None, 4),
        ("Explain Population Density in Cities", None, 1),
        # A concept inside a topic is a question, not a lesson.
        ("explain urbanisation", None, None),
        ("what is population density", None, None),
    ],
)
def test_resolve_topic_index(ref, current, want):
    assert tl.resolve_topic_index(ref, TITLES, current) == want


class _Doc:
    def __init__(self, page, text):
        self.page_content = text
        self.metadata = {"page": page}


CHUNKS = [
    _Doc(0, "Playing with Magnets\nAll of you have seen magnets.\n2.1 Magnets\nMagnets attract iron. Fig. 1 shows a magnet."),
    _Doc(1, "Natural magnets are called lodestone.\n2.2 Magnets of different shapes\nBar, horseshoe and ring magnets."),
    _Doc(2, "2.3. Poles of a Bar Magnet\nIron filings gather at the two ends, the poles. Fig. 3 shows this.\nKeywords\nmagnet, pole"),
]


def test_locate_and_slice_by_headings():
    full = tl.chapter_text(CHUNKS)
    titles = ["Magnets", "Magnets of different shapes", "Poles of a Bar Magnet"]
    spans = tl.locate_topics(titles, full)
    assert all(s is not None for s in spans)
    first, pages0 = tl.topic_slice(full, spans, 0)
    assert "All of you have seen magnets" in first  # chapter opening joins topic 1
    assert "lodestone" in first and "horseshoe" not in first
    assert pages0 == [0, 1]
    second, _ = tl.topic_slice(full, spans, 1)
    assert second.startswith("[page 1]") and "horseshoe" in second and "filings" not in second
    last, pages2 = tl.topic_slice(full, spans, 2)
    assert "the poles" in last and "Keywords" not in last  # end matter cut
    assert pages2 == [2]


def test_missing_heading_is_none():
    full = tl.chapter_text(CHUNKS)
    spans = tl.locate_topics(["Electromagnets"], full)
    assert spans == [None]
    assert tl.topic_slice(full, spans, 0) is None


SOURCE = "[page 5]\nSakchi was a village near rich iron ore deposits. It became Jamshedpur in 1919. See Fig. 7.8.\n"


def _plan(**over):
    step = {
        "title": "Jamshedpur",
        "pages": [5],
        "explain": "Sakchi was a village near iron ore. It became Jamshedpur in 1919 and later had 4500 workers.",
        "example": "",
        "connect": "",
        "figures": ["7.8", "9.9"],
        "key_points": ["Steel city near iron ore"],
        "key_terms": [{"term": "Sakchi", "meaning": "old village"}, {"term": "Megalopolis", "meaning": "invented"}],
        "misconception": "",
        "check": {"type": "recall", "question": "Why was Sakchi chosen?", "answer": "Iron ore nearby"},
        "reteach": "Simpler.",
    }
    step.update(over)
    return {
        "hook": "Why do towns grow?",
        "steps": [step, {"title": "bad", "explain": "", "check": {}}],
        "explain_back": {"prompt": "", "points": ["a"]},
        "summary": ["s"],
        "exam_questions": [{"marks": 4, "question": "Q?", "answer_points": ["p"]}, {"marks": 1, "question": ""}],
    }


def test_validate_plan_keeps_only_grounded_parts():
    plan, warnings = tl.validate_plan(_plan(), SOURCE, {"7.8"})
    assert len(plan["steps"]) == 1  # step without explain/check dropped
    s = plan["steps"][0]
    assert s["figures"] == ["7.8"]  # 9.9 is not in the text
    assert [t["term"] for t in s["key_terms"]] == ["Sakchi"]
    assert any("4500" in w for w in warnings)  # number not in the textbook is reported
    assert plan["exam_questions"] == [{"marks": 3, "question": "Q?", "answer_points": ["p"]}]
    assert plan["explain_back"]["prompt"]  # default prompt filled in
    assert s["move"] == "explain"
    assert s["checklist_ids"] == ["c1"]
    assert "interactive" not in s
    assert plan["content_checklist"] == [
        {"id": "c1", "kind": "definition", "text": "Jamshedpur", "page": 5, "required": True}
    ]
    assert plan["hard_terms"] == [] and plan["goals"] == []
    assert any("every check is recall" in w for w in warnings)


def test_validate_plan_rejects_empty():
    plan, _ = tl.validate_plan({"steps": []}, SOURCE, set())
    assert plan is None


def _step(i: int, **over):
    step = {
        "title": f"Idea {i}",
        "pages": [5],
        "explain": "Sakchi was a village near iron ore. It became Jamshedpur in 1919.",
        "connect": "A shop grows when the road reaches it.",
        "check": {"type": "understand", "question": "What was Sakchi?", "answer": "A village near iron ore"},
    }
    step.update(over)
    return step


def test_validate_plan_keeps_new_planner_fields_and_ten_steps():
    steps = [
        _step(
            1,
            move="worked_example",
            goal_id="g1",
            checklist_ids=["c1", "missing"],
            interactive={"kind": "math_lesson", "query": "Show how a town grows", "topicKey": "growth"},
            check={"type": "do", "question": "Point to Sakchi on the map.", "answer": "The village near iron ore"},
        )
    ]
    steps += [_step(i, move="case_compare" if i == 2 else "explain") for i in range(2, 11)]
    raw = {
        "hook": "Why do towns grow?",
        "content_checklist": [
            {"id": "c1", "kind": "case", "text": "Sakchi became Jamshedpur in 1919", "page": "5", "required": True},
            {"id": "c2", "kind": "figure", "text": "Fig. 7.8", "required": "false"},
        ],
        "hard_terms": [
            {"term": "Sakchi", "meaning": "the old village name", "first_step": 0},
            {"term": "Megalopolis", "meaning": "not in the text", "first_step": 1},
        ],
        "goals": [
            {
                "id": "g1",
                "objective": "Say how Sakchi became Jamshedpur",
                "checklist_ids": ["c1", "nope"],
                "mastery": "say",
            }
        ],
        "steps": steps,
        "exam_questions": [
            {"marks": 1, "question": "Name the village.", "answer_points": ["Sakchi"], "checklist_ids": ["c1", "nope"]}
        ],
    }
    plan, warnings = tl.validate_plan(raw, SOURCE, {"7.8"})
    assert plan is not None and len(plan["steps"]) == 10
    assert not any("prefer 5-10" in w for w in warnings)
    first = plan["steps"][0]
    assert first["move"] == "worked_example"
    assert first["check"]["type"] == "do"
    assert first["goal_id"] == "g1"
    assert first["checklist_ids"] == ["c1"]
    assert first["interactive"] == {"kind": "math_lesson", "query": "Show how a town grows", "topicKey": "growth"}
    assert "interactive" not in plan["steps"][1]
    assert plan["content_checklist"][0]["page"] == 5
    assert plan["content_checklist"][1]["required"] is False
    assert [t["term"] for t in plan["hard_terms"]] == ["Sakchi"]
    assert plan["hard_terms"][0]["first_step"] == 0
    assert plan["goals"][0]["checklist_ids"] == ["c1"]
    assert plan["exam_questions"][0]["checklist_ids"] == ["c1"]
    assert any("Megalopolis" in w for w in warnings)


def test_validate_plan_warns_on_cliche_connects_and_recall_only():
    raw = {
        "steps": [
            _step(1, connect="Think of a village beside a mine.", check={"type": "recall", "question": "What was Sakchi?", "answer": "A village"}),
            _step(2, connect="Think of a shop beside a mill.", check={"type": "recall", "question": "When did it change?", "answer": "In 1919"}),
        ]
    }
    plan, warnings = tl.validate_plan(raw, SOURCE, set())
    assert plan is not None and len(plan["steps"]) == 2
    assert any("Think of" in w for w in warnings)
    assert any("every check is recall" in w for w in warnings)


def test_validate_plan_drops_bad_interactive_and_unknown_move():
    plan, _ = tl.validate_plan(
        {"steps": [_step(1, move="lecture", interactive={"kind": "slideshow", "query": "no"}, check={"type": "apply", "question": "Why Sakchi?", "answer": "Iron ore nearby"})]},
        SOURCE,
        set(),
    )
    step = plan["steps"][0]
    assert step["move"] == "explain"
    assert step["check"]["type"] == "apply"
    assert "interactive" not in step


def test_eleven_steps_are_kept_with_a_warning():
    plan, warnings = tl.validate_plan({"steps": [_step(i) for i in range(1, 12)]}, SOURCE, set())
    assert plan is not None and len(plan["steps"]) == 11
    assert any("prefer 5-10" in w for w in warnings)


def test_lesson_chat_context_names_the_current_step():
    plan, _ = tl.validate_plan(
        {
            "steps": [_step(1), _step(2, title="The steel plant")],
            "hard_terms": [{"term": "Sakchi", "meaning": "old village name", "first_step": 0}],
        },
        SOURCE,
        set(),
    )
    block = tl.lesson_chat_context(plan, "What Leads to Urbanisation?", 1)
    assert "Topic: What Leads to Urbanisation?" in block
    assert "1. Idea 1" in block and "2. The steel plant" in block
    assert "Current step: 2. The steel plant" in block
    assert "Sakchi (old village name)" in block


def test_lesson_context_is_injected_into_chat_prompt():
    from app.services.chat_service.prompts import _build_chat_messages, active_topic_lesson_block

    assert active_topic_lesson_block("  ") == ""
    assert "End on a statement" in active_topic_lesson_block("TOPIC: X")
    msgs = _build_chat_messages(
        "what is a pole?",
        "Magnets have two poles.",
        subject_name="Science",
        class_level="CLASS_8",
        turn_guidance=None,
        lesson_context="Topic: Poles\nSteps:\n1. Two ends",
    )
    system = msgs[0]["content"]
    assert "ACTIVE TOPIC LESSON" in system
    assert "do not invent that the topic has no steps" in system
    assert "Topic: Poles" in system
    assert tl.LESSON_VERSION == 6


def test_plan_topic_caches(monkeypatch):
    tl._mem.clear()
    saved = {}
    monkeypatch.setattr(tl, "_load", lambda key: tl._mem.get(key))
    monkeypatch.setattr(tl, "_save", lambda key, data: (saved.__setitem__(key, data), tl._mem.__setitem__(key, data)))
    calls = []

    def fake_complete(messages, **kw):
        calls.append(kw.get("feature"))
        if "editor" in messages[0]["content"]:
            return messages[1]["content"]  # polish: lesson unchanged
        return "```json\n" + json.dumps(_plan()) + "\n```"

    args = dict(
        upload_id="1",
        topic_title="Jamshedpur",
        chapter_name="c",
        subject_name="Social",
        class_level="CLASS_8",
        figure_keys={"7.8"},
        complete=fake_complete,
    )
    plan, _ = tl.plan_topic(SOURCE, **args)
    first = len(calls)
    again, _ = tl.plan_topic(SOURCE, **args)
    # Plan + polish the first time; nothing on the second open (cached).
    assert plan == again and len(calls) == first >= 2
    assert set(calls) == {"topic_lesson"}
    assert len(saved) == 1


def test_plan_topic_retries_then_gives_up(monkeypatch):
    tl._mem.clear()
    monkeypatch.setattr(tl, "_load", lambda key: None)
    monkeypatch.setattr(tl, "_save", lambda key, data: None)
    calls = []

    def bad(messages, **kw):
        calls.append(1)
        return "sorry"

    plan, warnings = tl.plan_topic(
        SOURCE,
        upload_id="1",
        topic_title="X",
        chapter_name="c",
        subject_name="s",
        class_level="CLASS_8",
        figure_keys=set(),
        complete=bad,
    )
    assert plan is None and len(calls) == 2


def test_fit_plan_source_keeps_prompt_under_input_limit():
    overhead = "x" * 8800  # instructions + header, about the real size
    long_text = ("A square number is a number times itself. " * 400).strip()  # ~17k chars
    out = tl.fit_plan_source(long_text, overhead, budget_tokens=6500)
    assert len(out) < len(long_text)
    assert out.endswith(".")  # cut at a sentence end
    # Real math text runs ~3 chars/token: the whole prompt stays under Groq's 7,000.
    assert (len(overhead) + len(out)) / 3.0 < 7000
    short = "Short topic text."
    assert tl.fit_plan_source(short, overhead, budget_tokens=6500) == short


def test_plan_topic_sends_trimmed_text_for_long_topic(monkeypatch):
    tl._mem.clear()
    monkeypatch.setattr(tl, "_load", lambda key: None)
    monkeypatch.setattr(tl, "_save", lambda key, data: None)
    sent = []

    def fake_complete(messages, **kw):
        if "editor" in messages[0]["content"]:
            return messages[1]["content"]
        sent.append(sum(len(m["content"]) for m in messages))
        return "```json\n" + json.dumps(_plan()) + "\n```"

    long_source = SOURCE + (" Sakchi grew into a steel town." * 700)
    tl.plan_topic(
        long_source, upload_id="1", topic_title="Jamshedpur", chapter_name="c", subject_name="Social",
        class_level="CLASS_8", figure_keys={"7.8"}, complete=fake_complete,
    )
    assert sent and sent[0] / 3.0 < 7000


def test_point_covered_offline():
    assert tl.point_covered(
        "Sakchi was chosen for Asia's first steel plant due to proximity to iron ore.",
        "Sakchi had iron ore, so Tata set up a steel plant",
    )
    assert not tl.point_covered(
        "Tata family developed it into a township with modern facilities.",
        "Sakchi had iron ore, so Tata set up a steel plant",
    )


@pytest.mark.asyncio
async def test_grading_parses_model_output(monkeypatch):
    import app.services.llm_client as llm

    replies = iter(['```json\n{"grade":"CORRECT"}\n```', '<think>hmm</think>{"covered":[2, "1", 9]}',
        '{"attempt":false,"covered":[]}', '{"attempt":false,"covered":[1]}', '{"attempt":true,"covered":[]}'])

    async def fake(messages, **kw):
        return next(replies)

    monkeypatch.setattr(llm, "complete", fake)
    assert await tl.grade_check("Q?", "iron ore nearby", "iron ore") == "CORRECT"
    assert await tl.grade_points("Q?", ["a b", "c d"], "x") == ([0, 1], False)
    # A question or remark is not an attempt; a right point always counts.
    assert await tl.grade_points("Q?", ["a b"], "can we say he?") == ([], True)
    assert await tl.grade_points("Q?", ["a b"], "a b, right?") == ([0], False)
    assert await tl.grade_points("Q?", ["a b"], "wrong try") == ([], False)


@pytest.mark.asyncio
async def test_grading_falls_back_offline(monkeypatch):
    import app.services.llm_client as llm

    async def down(messages, **kw):
        raise RuntimeError("429")

    monkeypatch.setattr(llm, "complete", down)
    # Shared words are not proof ("opens all" / "closes every 2nd"): not checked, never praised.
    assert await tl.grade_check("Why Sakchi?", "Due to proximity to rich iron ore deposits", "near rich iron ore") == "UNCERTAIN"
    assert await tl.grade_check("Which points?", "B and D.", "b and d") == "CORRECT"
    assert await tl.grade_points("Q", ["Mumbai has the Bombay Stock Exchange", "Bengaluru software firms"], "Bengaluru has software firms") == ([1], False)


def test_side_fields_with_unknown_names_are_dropped():
    src = "[page 6]\nSakchi in the Chota Nagpur Plateau became Jamshedpur in 1919 because of iron ore. Fig. 7.8."
    plan, warnings = tl.validate_plan(
        _plan(
            misconception="Students think it was named after a resident; it was renamed to honor Jamshedji Tata.",
            example="Sakchi became Jamshedpur because of iron ore.",
            connect="It is like a bakery next to a flour mill.",
            reteach="Think of Mumbai and its port.",
            key_points=["Sakchi grew near iron ore", "Tata Motors came later"],
        ),
        src,
        {"7.8"},
    )
    step = plan["steps"][0]
    assert step["misconception"] == ""  # Jamshedji is not in the text
    assert step["example"].startswith("Sakchi became Jamshedpur")
    assert step["connect"]  # everyday comparison, no names
    assert step["reteach"] == ""  # Mumbai is not in this text
    assert step["key_points"] == ["Sakchi grew near iron ore"]
    assert any("Jamshedji" in w for w in warnings)


def test_unsupported_names_ignores_sentence_starts():
    assert tl.unsupported_names("Imagine a market. Think of a shop near Delhi.", "a shop near delhi") == []
    assert tl.unsupported_names("It is like Paris.", "nothing here") == ["Paris"]


def _polish_fixture():
    plan, _ = tl.validate_plan(_plan(), SOURCE, {"7.8"})
    return plan


def test_polish_keeps_plain_rewrites_with_same_facts():
    plan = _polish_fixture()
    step = plan["steps"][0]

    def fake(messages, **kw):
        view = json.loads(messages[1]["content"])
        view["steps"][0]["explain"] = "Sakchi had iron ore, which means rock with iron in it, so it became Jamshedpur in 1919."
        return json.dumps(view)

    out, notes = tl.polish_plan(plan, SOURCE, "CLASS_8", fake)
    assert out["steps"][0]["explain"].startswith("Sakchi had iron ore, which means")
    assert out["steps"][0]["check"] == step["check"]  # answers are never rewritten
    assert any("polish kept" in n for n in notes)


def test_polish_rejects_new_facts_and_keeps_the_original():
    plan = _polish_fixture()
    original = plan["steps"][0]["explain"]

    def fake(messages, **kw):
        view = json.loads(messages[1]["content"])
        view["steps"][0]["explain"] = "Jamshedji Tata built it in 1907 near Sakchi."  # new name + new year
        return json.dumps(view)

    out, _ = tl.polish_plan(plan, SOURCE, "CLASS_8", fake)
    assert out["steps"][0]["explain"] == original


def test_polish_failure_never_breaks_the_lesson():
    plan = _polish_fixture()

    def boom(messages, **kw):
        raise RuntimeError("429")

    out, notes = tl.polish_plan(plan, SOURCE, "CLASS_8", boom)
    assert out == plan and "polish failed" in notes[0]
    out, notes = tl.polish_plan(plan, SOURCE, "CLASS_8", lambda m, **k: json.dumps({"steps": []}))
    assert out == plan and "shape changed" in notes[0]


def test_needs_simpler_flags_long_sentences_and_unexplained_words():
    assert tl.needs_simpler("Most of India has abundant sunshine.") == ["hard word 'abundant'"]
    assert tl.needs_simpler("Soil replenishes, which means fills up again, on its own.") == []
    long = " ".join(["word"] * 20) + "."
    assert tl.needs_simpler(long) == ["long sentence (20 words)"]
    assert tl.needs_simpler("Rain fills rivers. Forests grow back.") == []
    assert tl.needs_simpler("Soil replenishes on its own. Replenish means to fill up again.") == []
    assert tl.needs_simpler("This fixes the ecosystem. An ecosystem is all living things in one place.") == []
    assert tl.needs_simpler("We call them ecosystem services. Ecosystem services are benefits from nature.") == []


def test_second_polish_only_for_parts_still_hard():
    plan = _polish_fixture()
    plan["steps"][0]["explain"] = "Sakchi had abundant iron ore deposits, so it became Jamshedpur in 1919."
    seen = []

    def fake(messages, **kw):
        view = json.loads(messages[1]["content"])
        seen.append(len(view["steps"]))
        if len(seen) == 2:  # second, stricter pass fixes the word
            view["steps"][0]["explain"] = "Sakchi had plenty of iron ore, so it became Jamshedpur in 1919."
        return json.dumps(view)

    out, notes = tl.polish_plan(plan, SOURCE, "CLASS_8", fake)
    assert seen == [len(plan["steps"]), 1]
    assert "plenty of iron ore" in out["steps"][0]["explain"]
    assert not any("still hard" in n for n in notes)


def test_polish_rejects_a_shorter_explain_that_drops_examples():
    plan = _polish_fixture()
    plan["steps"][0]["explain"] = (
        "Sakchi was a small village near rich iron ore deposits in the plateau. "
        "Because of the ore, a steel plant came up there, and the village became Jamshedpur in 1919."
    )
    original = plan["steps"][0]["explain"]

    def fake(messages, **kw):
        view = json.loads(messages[1]["content"])
        if view["steps"]:
            view["steps"][0]["explain"] = "Sakchi became Jamshedpur in 1919."  # examples and reasons gone
        return json.dumps(view)

    out, _ = tl.polish_plan(plan, SOURCE, "CLASS_8", fake)
    assert out["steps"][0]["explain"] == original


def test_failed_polish_is_retried_on_next_open(monkeypatch):
    tl._mem.clear()
    monkeypatch.setattr(tl, "_load", lambda key: tl._mem.get(key))
    monkeypatch.setattr(tl, "_save", lambda key, data: tl._mem.__setitem__(key, data))
    calls = []

    def flaky(messages, **kw):
        calls.append(len(calls))
        if "editor" in messages[0]["content"] and len(calls) == 2:
            raise RuntimeError("429 Too Many Requests")
        if "editor" in messages[0]["content"]:
            return messages[1]["content"]  # polish returns the lesson unchanged
        return json.dumps(_plan())

    args = dict(upload_id="1", topic_title="J", chapter_name="c", subject_name="S", class_level="CLASS_8", figure_keys={"7.8"}, complete=flaky)
    plan, _ = tl.plan_topic(SOURCE, **args)
    assert plan and list(tl._mem.values())[0]["polished"] is False
    again, _ = tl.plan_topic(SOURCE, **args)  # polish retried, plan not rebuilt
    assert again and list(tl._mem.values())[0]["polished"] is True
    assert len(calls) == 3
    tl.plan_topic(SOURCE, **args)  # now fully cached
    assert len(calls) == 3


# --- review fixes: figures per step, deeper checks -------------------------------------------

def test_fit_step_figures_adds_panels_and_drops_unrelated():
    from app.services.topic_lesson import fit_step_figures

    plan = {"steps": [
        {"title": "Two Ways to Draw the World", "explain": "Mercator projection keeps shapes. Robinson projection is a compromise.", "figures": ["1.2"], "check": {}},
        {"title": "Precise Locations", "explain": "Professionals use latitude and longitude grid lines.", "figures": ["1.4"], "check": {}},
    ]}
    figs = {
        "1.2": {"caption": "(1) The Mercator Projection — Preserves shape"},
        "1.2(2)": {"caption": "(2) Robinson Projection — A compromise map"},
        "1.4": {"caption": "The blue whale, the largest mammal"},
    }
    out = fit_step_figures(plan, figs)
    assert [s["figures"] for s in out["steps"]] == [["1.2", "1.2(2)"], []]
    assert plan["steps"][0]["figures"] == ["1.2"]  # cached plan untouched


def test_fit_step_figures_moves_misplaced_figure_to_matching_step():
    from app.services.topic_lesson import fit_step_figures

    plan = {"steps": [
        {"title": "Why Earth is Blue", "explain": "Oceans hold water. From tiny plankton to giant blue whales.", "figures": [], "check": {}},
        {"title": "Ocean Currents", "explain": "Currents move warm water.", "figures": ["1.4"], "check": {}},
    ]}
    figs = {"1.4": {"caption": "The blue whale, the largest mammal"}}
    out = fit_step_figures(plan, figs)
    assert [s["figures"] for s in out["steps"]] == [["1.4"], []]


# Chapter 1 "World Geography" (Class 8): the plankton and whale photos sit at the top of the
# page that starts topic 2, so in reading order their captions fall at the end of topic 1.
_T1 = (
    "[page 2]\nCartographers draw maps. The Mercator projection keeps shape and direction. "
    "Fig. 1.2. (1) The Mercator Projection — Preserves shape\n\n"
    "[page 3]\nFig. 1.3. Fluorescent plankton (very small organisms that float on water) on a beach  "
    "Fig. 1.4. The blue whale, the largest mammal in the world, can be over 30 metres in length  "
    "As we saw, world map projections are tricky. Professionals use latitude and longitude."
)
_T2 = (
    "[page 3]\n# The Blue of the Blue Planet, the Oceans\n Plankton: Microscopic organisms that have "
    "chlorophyll. The ocean covers 71 per cent of the Earth. They support life, from tiny plankton "
    "to giant blue whales. The Bay of Bengal is the world’s largest bay.\n\n[page 4]\nFig. 1.5. The five oceans with some key features."
)


def test_figure_owners_moves_page_top_captions_to_the_topic_they_illustrate():
    owners = tl.figure_owners([_T1, _T2])
    assert owners["1.3"] == {1} and owners["1.4"] == {1}
    assert owners["1.2"] == {0} and owners["1.5"] == {1}


def test_rehome_figure_captions_moves_caption_text_between_topics():
    owners = tl.figure_owners([_T1, _T2])
    t1 = tl.rehome_figure_captions([_T1, _T2], 0, owners)
    t2 = tl.rehome_figure_captions([_T1, _T2], 1, owners)
    assert tl.figures_cited(t1) == ["1.2"]
    assert tl.figures_cited(t2)[:2] == ["1.3", "1.4"]
    assert t2.startswith("[page 3]\nFig. 1.3.")  # placed on the page it is printed on
    assert tl.figure_page_of([_T1, _T2], "1.4") == 3


def test_figure_owners_keeps_caption_when_text_cannot_tell():
    a = "[page 5]\nRivers flow. Fig. 2.1. A picture  More text here."
    b = "[page 5]\n# Next topic\nHills rise."
    assert tl.figure_owners([a, b])["2.1"] == {0}


def test_figure_owners_body_reference_decides():
    a = "[page 5]\nFig. 2.1. A mountain stream in spring  Rivers flow from mountains and streams."
    b = "[page 5]\n# Next\nLook at Fig. 2.1 to see a stream."
    assert tl.figure_owners([a, b])["2.1"] == {1}


def _check_step(question, answer, ctype="recall"):
    return {
        "title": "Maps",
        "explain": "A cartographer is a person who makes maps. Mercator keeps direction, so sailors use it.",
        "example": "",
        "key_points": [],
        "check": {"type": ctype, "question": question, "answer": answer},
    }


def test_copyable_checks_keep_one_warm_up():
    from app.services.topic_lesson import checks_to_deepen, copyable_check

    plan = {"steps": [
        _check_step("What is a person who makes maps called?", "A cartographer"),
        _check_step("Which map do sailors use for direction?", "Mercator", "understand"),
        _check_step("If a map shows a huge Greenland, what should you suspect?", "Size is stretched", "apply"),
    ]}
    assert copyable_check(plan["steps"][0]) and copyable_check(plan["steps"][1])
    assert not copyable_check(plan["steps"][2])
    assert checks_to_deepen(plan) == [1]


def test_deepen_checks_rewrites_and_keeps_easier():
    from app.services.topic_lesson import deepen_checks

    plan = {"steps": [
        _check_step("What is a person who makes maps called?", "A cartographer"),
        _check_step("Which map do sailors use for direction?", "Mercator", "understand"),
    ]}
    reply = json.dumps({"checks": [{"id": 1, "type": "apply", "question": "A ship must hold a steady course. Which projection helps it, and why?", "answer": "Mercator, because it keeps true direction"}]})
    src = "A cartographer is a person who makes maps. Mercator keeps direction, so sailors use it."
    out, notes = deepen_checks(plan, src, "Class 8", lambda *a, **k: reply)
    check = out["steps"][1]["check"]
    assert check["type"] == "apply" and check["question"].startswith("A ship")
    assert check["easier"] == {"question": "Which map do sailors use for direction?", "answer": "Mercator"}
    assert out["steps"][0]["check"]["question"] == "What is a person who makes maps called?"
    assert notes == ["deepened checks for steps [2] of [2]"]


def test_deepen_checks_rejects_invented_names_and_reports_failure():
    from app.services.topic_lesson import deepen_checks

    plan = {"steps": [_check_step("Q0?", "A cartographer"), _check_step("Which map do sailors use for direction?", "Mercator", "understand")]}
    src = "A cartographer is a person who makes maps. Mercator keeps direction, so sailors use it."
    bad = json.dumps({"checks": [{"id": 1, "type": "apply", "question": "Why did Magellan pick it?", "answer": "Magellan liked Mercator"}]})
    out, _ = deepen_checks(plan, src, "Class 8", lambda *a, **k: bad)
    assert out["steps"][1]["check"]["question"] == "Which map do sailors use for direction?"

    def boom(*a, **k):
        raise RuntimeError("429")

    _, notes = deepen_checks(plan, src, "Class 8", boom)
    assert notes[0].startswith("deepen failed")


def test_match_topic_by_content_finds_the_topic_that_teaches_a_question():
    from app.services.topic_lesson import match_topic_by_content

    titles = ["What Leads to Urbanisation?", "Cities as Cultural Hubs", "Problems of Big Cities"]
    texts = [
        "People move from villages to towns for jobs. This movement is called urbanisation. Migrants ...",
        "Cities have theatres, museums and festivals that bring many cultures together.",
        "Slums, traffic and pollution grow when a city grows too fast. Housing is costly.",
    ]
    assert match_topic_by_content("what is urbanisation?", titles, texts) == 0
    assert match_topic_by_content("why are there slums and pollution in cities", titles, texts) == 2
    assert match_topic_by_content("tell me about museums", titles, texts) == 1
    assert match_topic_by_content("what is photosynthesis", titles, texts) is None
    assert match_topic_by_content("", titles, texts) is None


def test_filler_words_do_not_open_a_topic():
    from app.services.topic_lesson import match_topic_by_content

    texts = ["Do you want to give a sign to each number? Tell the answer."]
    assert match_topic_by_content("in want to give ans for expersion 1,2,3,4\n\n1+2-3-4", ["Is This a Multiple Of?"], texts) is None
    assert match_topic_by_content("I want to know about signs", ["Is This a Multiple Of?"], texts) == 0


def test_everyday_questions_do_not_open_a_lesson():
    """Learning mode 2026-12-29: these opened lessons such as "TO MY GRANDSON"."""
    from app.services.topic_lesson import match_topic_by_content

    titles = ["To My Grandson", "Don't Quit"]
    filler = "In those days people of India had to go on and the minister came one day with time to eat. " + "word " * 400
    texts = [filler, "Rest if you must, but don't quit. " + "word " * 400]
    for q in (
        "who is the prime minister of india?", "what should I eat today?", "what time is it?",
        "who won the match yesterday?", "can you help me with my homework?", "I don't want to study now",
    ):
        assert match_topic_by_content(q, titles, texts) is None, q


def test_match_topic_by_content_folds_lens_and_lenses_together():
    """Live voice test 2026-12-21: "lenses" stemmed to "lens" but the title's "Lens" to "len"."""
    from app.services.topic_lesson import match_topic_by_content

    titles = [
        "What Are Spherical Mirrors?",
        "What Are the Characteristics of Images Formed by Spherical Mirrors?",
        "What Are the Laws of Reflection?",
        "What Is a Lens?",
    ]
    texts = [
        "mirror curved spoon image",
        "image formed mirror concave convex image erect inverted",
        "angle incidence reflection",
        "lens convex concave lens image formed rays converge lens focus",
    ]
    assert match_topic_by_content("Teach me how lenses form images", titles, texts) == 3
    assert match_topic_by_content("images formed by mirrors", titles, texts) == 1


def test_add_scenes_retries_a_refused_picture_once_with_the_reason() -> None:
    import json as _json

    from app.services.topic_lesson import add_scenes

    calls: list[list[dict]] = []

    def fake_complete(messages, **_kw):
        calls.append(messages)
        if len(calls) == 1:
            return _json.dumps({"scenes": [{"step": 1, "scene": {"template": "no_such_template", "params": {}}}]})
        return _json.dumps({"scenes": []})

    plan = {"steps": [{"title": "Square numbers", "explain": "4 is 2 times 2.", "example": "", "check": {}}]}
    out, notes = add_scenes(plan, "CLASS_8", "Mathematics - I", fake_complete)
    assert len(calls) == 2
    retry_payload = calls[1][-1]["content"]
    assert "unknown template" in retry_payload and "refused_picture" in retry_payload
    assert not out["steps"][0].get("scene")
    assert any(n.startswith("scene dropped") for n in notes)


def test_add_scenes_asks_again_when_no_pictures_and_reports_unreadable_replies() -> None:
    from app.services.topic_lesson import add_scenes

    plan = {"steps": [{"title": "Square numbers", "explain": "4 is 2 times 2.", "example": "", "check": {}}]}

    def run(reply: str) -> tuple[int, list[str]]:
        calls = []

        def fake(messages, **_kw):
            calls.append(messages)
            return reply

        notes = add_scenes(plan, "CLASS_8", "Mathematics", fake)[1]
        return len(calls), notes

    assert run('{"scenes": []}') == (2, [])
    # Cut off mid-JSON: not saved as "done", so it is tried again later.
    n, notes = run('{"scenes": [{"step": 1, "scene": {"templ')
    assert n == 2 and notes == ["scene pass failed: unreadable reply"]


def test_a_joke_is_allowed():
    from app.services.chat_service.turn_rules import build_turn_rules

    assert "FRIENDLY BREAK" in build_turn_rules("can you tell me a joke?")
    assert "FRIENDLY BREAK" not in build_turn_rules("what is a covalent bond?")
