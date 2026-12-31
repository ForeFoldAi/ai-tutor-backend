"""Answers are checked before the student sees or hears them, never changed afterwards."""

import asyncio

from app.services.answer_guard import CheckVerdict
from app.services.live_check import LiveCheck, rest_of_answer


def _run(live, pieces, resolve=None):
    async def go():
        out = [await live.feed(p) for p in pieces]

        async def same(_sent, held):
            return held

        out.append(await live.finish(resolve or same))
        return out

    return asyncio.run(go())


def test_right_sentences_go_out_at_once_and_unchanged():
    pieces = ["Let's find the area. ", "Area = 5 × 4 = 20. ", "So it is 20.\n"]
    assert _run(LiveCheck(), pieces) == [*pieces, ""]


def test_a_wrong_number_is_right_before_it_goes_out():
    out = _run(LiveCheck(), ["Multiply them. ", "7 × 8 = 54. ", "Well done."])
    assert out[1] == "7 × 8 = 56. "


def test_from_a_wrong_step_the_rest_waits_and_is_worked_out_again():
    seen = []

    async def resolve(sent, held):
        seen.append((sent, held))
        return "x = 4."

    out = _run(LiveCheck(), ["Solve 2x + 3 = 11. ", "So x = 5. ", "Easy!"], resolve)
    assert out == ["Solve 2x + 3 = 11. ", "", "", "x = 4."]
    assert seen == [("Solve 2x + 3 = 11. ", "So x = 5. Easy!")]


def test_praise_for_a_wrong_answer_never_goes_out():
    v = CheckVerdict(verdict="INCORRECT", question="7 × 8?", expected="56")
    out = "".join(_run(LiveCheck(verdict=v, query="54"), ["That's correct! ", "Great job! ", "Think of 7 × 8 again. "]))
    assert "correct!" not in out and "Great" not in out
    assert out.count("Not quite") == 1 and "Think of" in out


def test_repeated_opening_is_dropped():
    assert rest_of_answer("First, add. ", "First, add. Then stop.") == "Then stop."
    assert rest_of_answer("First, add. ", "Then stop.") == "Then stop."


def _stream(monkeypatch, pieces, *, again="", voice=True, query="Solve 2x + 3 = 11", messages_hook=None, **kw):
    from app.services import chat_service as cs, llm_client
    from app.services.chat_service import qa

    async def fake_stream(messages, **k):
        for w in pieces:
            log.append(("ai", w))
            yield w

    async def call(messages, **k):
        return again

    async def nothing(*a, **k):
        return ""

    log, clean = [], []
    monkeypatch.setattr(cs, "_stream_mistral_async", fake_stream)
    monkeypatch.setattr(cs, "_call_mistral_async", call)
    monkeypatch.setattr(llm_client, "complete", nothing)

    async def on_clean(text):
        clean.append(text)

    async def run():
        async for t in qa.chapter_aware_qa_stream(
            query, collection_name="", subject_name=kw.pop("subject", "Mathematics"), class_level="Class 8",
            voice_mode=voice, emit_clean_answer=on_clean, **kw,
        ):
            if t:
                log.append(("student", t))

    asyncio.run(run())
    return log, clean


def test_spoken_maths_starts_before_the_answer_is_finished(monkeypatch):
    log, clean = _stream(monkeypatch, ["First take 3 away. ", "2x = 8. ", "Then halve it. ", "So x = 4. ", "Done now."])
    first = next(i for i, (who, _) in enumerate(log) if who == "student")
    assert ("ai", "Done now.") in log[first:]
    assert not clean


def test_spoken_mistake_is_corrected_before_it_is_spoken(monkeypatch):
    log, clean = _stream(
        monkeypatch, ["Take 3 away: 2x + 3 = 11. ", "So x = 5. ", "That is all."], again="Now halve 8, so x = 4."
    )
    said = "".join(t for who, t in log if who == "student")
    assert "x = 4" in said and "x = 5" not in said and said.count("Take 3 away") == 1
    assert not clean


def test_shown_chat_answer_is_not_rewritten_afterwards(monkeypatch):
    hard = (
        "Urbanisation primarily encompasses the comprehensive and multifaceted migration of people from villages "
        "to cities, whereby they furthermore seek work, schools and hospitals in very large numbers every year. "
    )
    log, clean = _stream(monkeypatch, [hard, "Cities grow. "], again="Something else.", voice=False,
                         query="What is urbanisation?", subject="Social Science")
    said = "".join(t for who, t in log if who == "student")
    assert "Urbanisation primarily" in said and not any("Something else" in c for c in clean)


def test_busy_ai_never_blames_the_textbook(monkeypatch):
    for voice in (True, False):
        log, _ = _stream(monkeypatch, [], voice=voice, query="What is a cube?")
        said = "".join(t for who, t in log if who == "student")
        assert said and "couldn't find" not in said
