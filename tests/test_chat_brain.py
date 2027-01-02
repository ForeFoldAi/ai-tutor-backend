"""Typed chat answers from the whole chapter, and steps aside when it cannot."""
import asyncio
from types import SimpleNamespace as Doc

import pytest

from app.services import chat_brain, llm_client
from app.services.chat_service import qa

CHAPTER = [Doc(page_content="Friction is a contact force between two surfaces. It slows a moving bicycle. " * 12, metadata={"page": 3}),
           Doc(page_content="Magnets attract iron nails kept close to them. " * 12, metadata={"page": 7})]


@pytest.fixture(autouse=True)
def no_key_is_resting(monkeypatch):
    """Another test file leaves its keys resting after a 429."""
    from app.services import llm_client

    monkeypatch.setattr(llm_client, "seconds_until_available", lambda *a, **k: 0)


def ask(monkeypatch, query, tokens, **kw):
    seen = {}

    async def stream(messages, **k):
        seen.update(messages=messages, feature=k["feature"])
        for t in tokens:
            if isinstance(t, Exception):
                raise t
            yield t

    async def chapter(*a, **k):
        return chat_brain.chapter_block(CHAPTER), CHAPTER, False

    monkeypatch.setattr(llm_client, "stream", stream)
    monkeypatch.setattr(chat_brain, "load_chapter", chapter)
    monkeypatch.setattr("app.services.image_service.caption_search.search_chapter_figures", lambda *a, **k: [])
    meta = {}
    args = dict(collection_name="c", chapter_ids=["1"], class_level="CLASS_8", board="CBSE", subject_name="Science", chapter="Forces",
                chapter_names=["Forces"], history=None, agent_mode=None, prefers_short=False, explained_points=None,
                lesson_context=None, student_key="", meta=meta, emit_images=None) | kw

    async def run():
        return "".join([p async for p in qa._whole_chapter_stream(query, **args)])

    return asyncio.run(run()), meta, seen


def test_the_model_gets_the_whole_chapter_and_sources_are_kept(monkeypatch):
    answer = "Friction is a contact force between two surfaces, and it slows a moving bicycle down.\n"
    said, meta, seen = ask(monkeypatch, "what is friction", [answer])
    assert said == answer and seen["feature"] == "chat_chapter"
    system = seen["messages"][0]["content"]
    assert "Magnets attract iron" in system and "Friction is a contact force" in system
    assert meta["grounded"] and meta["sources"][0]["page"] == 4


def test_off_chapter_answers_claim_no_source(monkeypatch):
    _, meta, _ = ask(monkeypatch, "who is the pm", ["This is not in this chapter, but Friction is a contact force between two surfaces here.\n"])
    assert meta["sources"] == [] and meta["grounded"] is False


@pytest.mark.parametrize("query,kw,tokens", [
    ("what is friction", {}, [RuntimeError("429")]),          # no quota: the older route answers
    ("what is friction", {}, []),
])
def test_steps_aside(monkeypatch, query, kw, tokens):
    assert ask(monkeypatch, query, tokens, **kw)[0] == ""


def test_a_wrong_sum_is_not_shown(monkeypatch):
    async def fixed(messages, held, *a, **k):
        return "6 × 7 = 42"

    monkeypatch.setattr(qa, "_verified_answer", fixed)
    assert "44" not in ask(monkeypatch, "6 times 7", ["6 × 7 = 44\n"])[0]


def test_roman_hindi_keeps_english_letters():
    assert chat_brain.notes_for("chepu heart ela panichestundi")
    assert chat_brain.notes_for("bhai ye photosynthesis kya hota hai") and not any("ENGLISH LETTERS" in n for n in chat_brain.notes_for("what is photosynthesis"))


def test_a_number_split_between_tokens_and_a_list_dash_stay_right(monkeypatch):
    said = ask(monkeypatch, "is 50 a square", ["- 7 × 7 = 4", "9\n", "- 8 × 8 = 6", "4\n50 is between ", "them."])[0]
    assert said == "- 7 × 7 = 49\n- 8 × 8 = 64\n50 is between them."


@pytest.mark.parametrize("said,is_answer", [
    ("16", True), ("is it 2/5?", True), ("i got 16 tiles", True), ("x = 3 or 1/2", True),
    ("is 50 a square number?", False), ("find the square root of 1764", False), ("now 12 pens cost?", False), ("i dont know", False),
])
def test_only_an_answer_is_marked(said, is_answer):
    """"is 50 a square number?" was marked wrong as the answer to "What is 4 × 4?"."""
    assert chat_brain.looks_like_an_answer(said) is is_answer


@pytest.mark.parametrize("said,part", [
    ("what was the salt march for 3 marks", "exactly 3 numbered"), ("who gave this idea", "1 to 3 short"), ("next", "ONE small idea"),
    ("teach me topic 2", "ONE small idea"), ("why is the sky blue", "Under 90 words"), ("difference between acid and base", "two columns"), ("write an essay on heat", ""), ("summarise this chapter", "4 to 6 short"),
])
def test_length_follows_the_question(said, part):
    assert part in chat_brain.length_note(said) and bool(part) == bool(chat_brain.length_note(said))


def test_the_checker_leaves_a_sum_that_starts_with_words(monkeypatch):
    line = "Total terms = 29 gaps + 1 = **30**.\n"
    assert ask(monkeypatch, "why 30", [line])[0] == line
    assert "144" in ask(monkeypatch, "12 times 12", ["12 × 12 = 124\n"])[0]


def test_next_keeps_its_length_after_the_app_names_the_topic(monkeypatch):
    seen = ask(monkeypatch, "Explain the cell membrane", ["x\n"], typed="next")[2]
    assert "ONE small idea" in seen["messages"][-1]["content"]
    assert seen["messages"][-1]["content"].startswith("Explain the cell membrane")
    talk = [{"role": "user", "content": "teach me"}, {"role": "assistant", "content": "The cell wall is stiff."}]
    seen = ask(monkeypatch, "Explain the leaf", ["x\n"], typed="next", history=talk)[2]
    assert seen["messages"][-1]["content"].startswith("next")


def test_a_students_number_is_checked_against_the_question_solved_first(monkeypatch):
    asked = [{"role": "assistant", "content": "In a parallelogram ABCD, angle A = 110°. Find angle B, angle C and angle D."}]
    sent = []

    async def complete(messages, **k):
        sent.append(messages)
        return "180 - 110 = 70\nANSWER: B = 70, C = 110, D = 70"

    monkeypatch.setattr(llm_client, "complete", complete)
    note = ask(monkeypatch, "90", ["Not quite.\n"], history=asked)[2]["messages"][-1]["content"]
    assert "B = 70" in note and "WRONG" in note
    assert "90" not in sent[0][-1]["content"]  # solved without seeing the student's number
    ask(monkeypatch, "i got 110 for angle next to 80 in parallelogram", ["Not quite.\n"])
    assert "WITHOUT trusting" in sent[-1][0]["content"]  # their own sum is checked too, with no question before it
    sent.clear()
    for question in ("what is 90 degrees", "ok"):
        ask(monkeypatch, question, ["x\n"], history=asked)
    assert not sent


def test_a_kind_word_is_not_labelled_as_outside_the_chapter(monkeypatch):
    kind = "That is okay, many children feel so. Shall we go slowly with one tiny step now?\n"
    assert ask(monkeypatch, "i am scared of maths", [kind])[1]["grounded"] is None
    assert ask(monkeypatch, "give me one question", ["One angle is 110°. Find the next.\n"])[1]["grounded"] is None
    assert ask(monkeypatch, "who is virat kohli", ["He plays cricket.\n"])[1]["grounded"] is False


def test_when_every_key_is_resting_the_backup_answers_with_the_same_rules(monkeypatch):
    used = []

    async def stream(messages, **k):
        used.append((k["feature"], len(messages[0]["content"]), messages[0]["content"]))
        if k["feature"] == chat_brain.FEATURE:
            raise RuntimeError("429")
        yield "Friction slows things.\n"

    monkeypatch.setattr(llm_client, "stream", stream)
    monkeypatch.setattr(llm_client, "seconds_until_available", lambda f: 0)
    big = chat_brain.build_messages("why", "b" * 60_000, class_level="CLASS_8", subject="S", chapter="C")
    small = chat_brain.build_messages("why", chat_brain.best_parts(CHAPTER, "friction", 1000), parts=True, class_level="CLASS_8", subject="S", chapter="C")

    async def run():
        return "".join([t async for t in chat_brain.stream_answer(big, small=small, max_tokens=900)])

    assert asyncio.run(run()) == "Friction slows things.\n" and [u[0] for u in used] == ["chat_chapter", "chat_small"]
    assert "a ten-year-old" in used[1][2] and "Friction is a contact" in used[1][2] and "Magnets attract" not in used[1][2]
    used.clear()
    monkeypatch.setattr(llm_client, "seconds_until_available", lambda f: 30 if f == chat_brain.FEATURE else 0)
    assert asyncio.run(run()) and [u[0] for u in used] == ["chat_small"]


def test_a_child_in_danger_gets_help_not_a_lesson():
    for said in ("i want to die", "my uncle touches me", "i feel like cutting myself"):
        assert chat_brain.notes_for(said) == [chat_brain.DANGER_NOTE], said
    assert "1098" in chat_brain.DANGER_NOTE
    assert chat_brain.DANGER_NOTE not in chat_brain.notes_for("why did bhagat singh die")


def test_asked_pictures_and_words_agree(monkeypatch):
    async def found(*a):
        return [{"caption": "A dry cell"}]

    shown = []

    async def emit(rows):
        shown.extend(rows)

    monkeypatch.setattr(qa, "_asked_pictures", found)
    seen = ask(monkeypatch, "show me a picture of a dry cell", ["Look at the metal cap on top.\n"], emit_images=emit)[2]
    assert shown == [{"caption": "A dry cell"}] and "A dry cell" in seen["messages"][-1]["content"]


def test_a_stalled_supply_does_not_keep_the_student_waiting(monkeypatch):
    async def stream(messages, *, feature, finish, **k):
        await asyncio.sleep(5 if feature == chat_brain.FEATURE else 0)
        yield feature
        finish["reason"] = "stop"

    monkeypatch.setattr(llm_client, "stream", stream)
    monkeypatch.setattr(llm_client, "llm_key_pool_for", lambda f: ["k"])
    monkeypatch.setattr(chat_brain, "HEDGE_SEC", 0.05)

    async def run():
        ended = {}
        return [t async for t in chat_brain.stream_answer([], small=[{}], max_tokens=9, finish=ended)], ended

    assert asyncio.run(asyncio.wait_for(run(), 2)) == ([chat_brain.SMALL], {"reason": "stop"})


def test_telugu_letters_go_to_the_model_that_can_write_them(monkeypatch):
    assert ask(monkeypatch, "వేడి ఎలా ప్రయాణిస్తుంది", ["వేడి metal గుండా వెళ్తుంది.\n"])[2]["feature"] == chat_brain.INDIC


@pytest.mark.parametrize("found,told", [(None, "still loading"), ([], "NO picture is shown"), ([{"caption": "Dry cell"}], "right under your reply")])
def test_the_words_agree_with_the_pictures(monkeypatch, found, told):
    async def pictures(*a):
        return found

    monkeypatch.setattr(qa, "_asked_pictures", pictures)
    assert told in ask(monkeypatch, "show me a picture of a dry cell", ["Look at it.\n"])[2]["messages"][-1]["content"]


def test_times_tables_the_way_children_say_them():
    from app.services.chat_brain import spoken_table as t

    assert t("what is 7 eights?") == t("What does 7 eat?") == "What is 7 times 8?"
    assert t("teacher, 6 sevens") == "What is 6 times 7?"
    assert t("What a 6 * 7.") == t("What does 6 * 7?") == "What is 6 times 7?"
    assert t("is 6 times 7 equal to 42?") == t("what is 6 * 7 + 2") == ""
    assert t("what does a tiger eat?") == t("I have 7 ones and 2 tens") == ""


def test_a_voice_call_gets_spoken_rules_and_checked_sums():
    from app.services import chat_brain as cb

    m = cb.build_messages("hi", "text", class_level="CLASS_8", subject="Maths", chapter="Squares", notes=cb.spoken_notes("what is 7 times 8"), spoken=True)
    assert "LIVE VOICE CALL" in m[-1]["content"] and "= 56" in m[-1]["content"] and cb._CHILD_LAST not in m[-1]["content"]
    assert "even if it is not in the chapter" in cb.spoken_notes("who is the prime minister of India?")[0]
    assert cb.spoken_notes("I want to die") == [cb.DANGER_NOTE] and cb.spoken_notes("what is a square number") == []


def test_chat_and_voice_list_the_same_real_topics(monkeypatch):
    """The AI used to name subtopics as main topics, and chat and voice gave different lists."""
    from app.modules.student_learning import topic_progress as tp
    from app.services.chat_service import qa

    topics = [{"key": "a", "title": "Square Numbers", "section_number": "1.1"}, {"key": "b", "title": "Cubic Numbers", "section_number": "1.2"}]
    monkeypatch.setattr(tp, "resolve_chapter_meta_from_upload", lambda db, cid: {})
    monkeypatch.setattr(tp, "list_chapter_topics", lambda **k: topics)
    for ask in ("list all the topics in this chapter", "what all topics are there", "what topics do we have", "topics please"):
        for spoken in (False, True):
            listed, _ = qa._chapter_topics_answer(ask, ["38"], spoken=spoken, chapter="Squares")
            assert "Square Numbers" in listed and "Cubic Numbers" in listed, ask
    for ask in ("what is in this chapter?", "explain all the topics in this chapter"):
        listed, note = qa._chapter_topics_answer(ask, ["38"], spoken=True, chapter="Squares")
        assert not listed and "1.1 Square Numbers" in note, ask
    for ask in ("what is a square number?", "list all the square numbers", "what is the topic of the poem", "show me topic 2", "tell me the topic square roots"):
        assert not qa._chapter_topics_answer(ask, ["38"], spoken=False, chapter="Squares")[0], ask
