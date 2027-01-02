"""Named parts of a topic lesson, and the text a long topic's lesson was not written from."""

import json

import app.services.lesson_parts as lp
import app.services.topic_lesson as tl


def _step(title, text="", notes=None):
    return {"title": title, "explain": text, "example": "", "key_points": notes if notes is not None else [f"{title} is the main idea here."]}


STEPS = [_step("The Locker Puzzle"), _step("Factors and Lockers"), _step("Units Digit Patterns"), _step("Zeros in Squares"), _step("What is a Square Root?")]


def _raw(parts, setup=""):
    return json.dumps({"parts": parts, "setup": setup})


GOOD = [{"title": "The locker puzzle", "first": 1, "last": 2, "remember": "2a"}, {"title": "Patterns in squares", "first": 3, "last": 5, "remember": "1a"}]


def test_parts_cover_every_step_once_in_order():
    rows = lp.read_parts(_raw(GOOD), STEPS, "Square Numbers")
    assert [(r["first"], r["count"]) for r in rows] == [(0, 2), (2, 3)]
    # The note to remember is one of that part's own notes; one from another part is not used.
    assert rows[0]["remember"] == "Factors and Lockers is the main idea here." and "remember" not in rows[1]


def test_a_bad_grouping_is_refused():
    gap = [GOOD[0], {**GOOD[1], "first": 4}]
    short = [GOOD[0], {**GOOD[1], "last": 4}]
    same = [GOOD[0], {**GOOD[1], "title": "the locker puzzle"}]
    topic = [{**GOOD[0], "title": "Square numbers"}, GOOD[1]]
    foreign = [{**GOOD[0], "title": "Photosynthesis"}, GOOD[1]]
    for bad in (gap, short, same, topic, foreign, []):
        assert lp.read_parts(_raw(bad), STEPS, "Square Numbers") == []
    assert lp.read_parts("sorry", STEPS, "Square Numbers") == []


def test_setup_only_says_what_the_book_says():
    src = "Queen Ratnamanjuri has a puzzle with 100 lockers and 100 people."
    assert lp.read_setup(_raw([], "There is a puzzle with 100 lockers and 100 people."), src)
    assert lp.read_setup(_raw([], "There is a puzzle with 200 lockers and 100 people."), src) == ""
    assert lp.read_setup(_raw([], "There is a puzzle that Queen Elizabeth made with 100 lockers."), src) == ""


def test_book_sub_topics_take_the_steps_that_teach_them():
    steps = [
        _step("Resources that refill", "Renewable resources like sunlight and wind refill naturally."),
        _step("Wind and water", "Wind and flowing water are renewable and refill."),
        _step("Resources that run out", "Coal and petroleum take millions of years, so they run out."),
    ]
    sections = [("r", "Renewable resources", "Renewable resources such as sunlight, wind and water refill naturally."),
                ("n", "Non-renewable resources", "Coal and petroleum form over millions of years and run out."),
                ("z", "Stewardship", "Communities protect sacred groves.")]
    rows = lp.book_parts(steps, sections)
    assert [(r["key"], r["first"], r["count"]) for r in rows] == [("r", 0, 2), ("n", 2, 1)]


def test_an_added_lesson_never_renames_the_parts_before_it(monkeypatch):
    store = {}
    monkeypatch.setattr(tl, "_load", lambda k: store.get(k))
    monkeypatch.setattr(tl, "_save", lambda k, d: store.__setitem__(k, d))
    base = {"hook": "", "steps": STEPS}
    args = dict(upload_id="1", topic_key="squares", topic_title="Square Numbers")
    one = lp.divide(base, **args, segments=[5], sources=["x"], complete=lambda *a, **k: _raw(GOOD))
    more = {**base, "steps": STEPS + [_step("Estimating Square Roots"), _step("Prime Factors for Roots")]}
    extra = [{"title": "Finding square roots", "first": 1, "last": 2}]
    two = lp.divide(more, **args, segments=[5, 2], sources=["x", "y"], complete=lambda *a, **k: _raw(extra))
    assert [p["key"] for p in two["parts"]][:2] == [p["key"] for p in one["parts"]]
    assert two["parts"][2]["first"] == 5
    # Saved: the next opening needs no AI, and the student can ask for the part by name.
    assert lp.divide(more, **args, segments=[5, 2], sources=["x", "y"])["parts"] == two["parts"]
    assert lp.find_part("1", "teach me finding square roots", ["other", "squares"]) == (1, 5)
    assert lp.find_part("1", "teach me square roots", ["other", "squares"]) == (1, 5)
    assert lp.find_part("1", "what is a square", ["other", "squares"]) is None
    assert lp.find_part("1", "start topic 2", ["other", "squares"]) is None


def test_a_short_lesson_is_not_divided():
    plan = {"hook": "", "steps": STEPS[:3]}
    assert lp.divide(plan, upload_id="1", topic_key="k", topic_title="t", segments=[3], sources=["x"]) is plan


def test_long_topic_text_after_the_cut_is_returned():
    body = " ".join(f"Sentence number {i} explains one more idea about squares." for i in range(600))
    texts = tl.left_out_texts(body[:16000], body, "CLASS_8", "Maths", "Squares", "Square Numbers")
    system, head = tl._plan_prompt("CLASS_8", "Maths", "Squares", "Square Numbers")
    used = tl.fit_plan_source(body[:16000], system + head)
    assert texts and body.startswith(used) and body[len(used) :].strip().startswith(texts[0][:200])
    assert all(len(t) <= len(used) for t in texts)
    assert tl.left_out_texts("short text", "short text", "CLASS_8", "Maths", "c", "t") == []


def test_merged_lesson_keeps_ids_apart():
    a = {"steps": [{**STEPS[0], "checklist_ids": ["c1"]}], "summary": ["a"], "exam_questions": [], "explain_back": {"prompt": "p", "points": ["1"]}, "hard_terms": [{"term": "toggle", "first_step": 0}]}
    b = {"steps": [{**STEPS[4], "checklist_ids": ["c1"]}, STEPS[0]], "summary": ["b"], "exam_questions": [], "explain_back": {"prompt": "q", "points": ["2"]}, "hard_terms": [{"term": "root", "first_step": 0}, {"term": "Toggle", "first_step": 0}]}
    m = tl.merge_plans(a, [b])
    assert [s["title"] for s in m["steps"]] == ["The Locker Puzzle", "What is a Square Root?"]  # the repeated step once
    assert m["steps"][1]["checklist_ids"] == ["x1c1"] and m["explain_back"] == {"prompt": "p", "points": ["1", "2"]}
    assert [(t["term"], t["first_step"]) for t in m["hard_terms"]] == [("toggle", 0), ("root", 1)]
    assert len(a["steps"]) == 1  # the saved lesson is never changed in place


def _mark(monkeypatch, covered, **kw):
    from types import SimpleNamespace

    import app.modules.student_learning.topic_progress as tp

    row = SimpleNamespace(covered_topics=covered, topics_total=2, status="in_progress", progress_pct=0, completed_at=None)
    monkeypatch.setattr(tp, "ensure_progress_row", lambda *a, **k: row)
    topics = [{"key": "a", "title": "A", "subtopics": [{"key": "a1", "title": "A1"}, {"key": "a2", "title": "A2"}]}, {"key": "b", "title": "B"}]
    tp.mark_topic_keys_covered(SimpleNamespace(flush=lambda: None), user_id=1, chapter_id=1, topics=topics, subject_name="s", chapter_name="c", scope_key="", **kw)
    return row


def test_parts_are_marked_one_by_one(monkeypatch):
    row = _mark(monkeypatch, [], keys=["a1"], weak={"a1": True})
    assert set(row.covered_topics) == {"a1", "weak:a1"} and row.progress_pct == 25
    row = _mark(monkeypatch, row.covered_topics, keys=["a1", "b::intro"], weak={"a1": False, "b::intro": False})
    assert set(row.covered_topics) == {"a1", "b::intro"} and row.progress_pct == 25
