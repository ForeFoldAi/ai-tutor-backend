"""Regressions from the chat / voice audit: late text, double speech, held connections, open endpoints."""
from __future__ import annotations

import asyncio
import inspect

import pytest


def _first_emit(text: str) -> str:
    from app.services.chat_service.qa import _StockCheckinTail

    t, out = _StockCheckinTail(), []
    for i in range(0, len(text), 4):
        got = t.feed(text[i : i + 4])
        if got:
            out.append(got)
    assert "".join(out) + t.flush() == text
    return out[0] if out else ""


def test_lists_and_formulas_are_sent_line_by_line():
    assert _first_emit("**Parts of a plant**\n- Root takes in water\n- Stem carries water\n").strip() == "**Parts of a plant**"
    assert _first_emit("Area of the square\n$A = s \\times s$\n$A = 36$").strip() == "Area of the square"


def test_spoken_maths_with_a_sentence_count_is_sent_once(monkeypatch):
    from app.services import chat_service as cs, llm_client
    from app.services.chat_service import qa

    async def fake_stream(messages, **k):
        for w in ("Make the bottoms the same first. ", "Then add the tops to get 5/6. ", "Keep the bottom. "):
            yield w

    async def nothing(*a, **k):
        return ""

    monkeypatch.setattr(cs, "_stream_mistral_async", fake_stream)
    monkeypatch.setattr(cs, "_call_mistral_async", nothing)
    monkeypatch.setattr(llm_client, "complete", nothing)

    async def run():
        return [
            t
            async for t in qa.chapter_aware_qa_stream(
                "Explain in two sentences how to solve 1/2 + 1/3",
                collection_name="",
                subject_name="Mathematics",
                class_level="Class 6",
                voice_mode=True,
            )
            if t
        ]

    assert "".join(asyncio.run(run())).count("Make the bottoms") == 1


def test_a_broken_stream_keeps_the_partial_answer_and_marks_it(monkeypatch):
    from app.services import chat_service as cs, llm_client
    from app.services.chat_service import qa

    async def fake_stream(messages, **k):
        yield "Friction slows the ball. "
        yield "It acts against "
        raise RuntimeError("connection lost")

    async def nothing(*a, **k):
        return ""

    monkeypatch.setattr(cs, "_stream_mistral_async", fake_stream)
    monkeypatch.setattr(llm_client, "complete", nothing)
    meta: dict = {}

    async def run():
        return [
            t
            async for t in qa.chapter_aware_qa_stream(
                "What is friction?", collection_name="", subject_name="Science", voice_metadata_out=meta
            )
            if t
        ]

    assert "".join(asyncio.run(run())).strip() == "Friction slows the ball."
    assert meta["truncated"] is True


def test_user_dependency_gives_the_connection_back():
    from app.modules.auth.dependencies import get_current_user_released

    class Db:
        closed = False

        def close(self):
            self.closed = True

    db, user = Db(), object()
    assert get_current_user_released(user, db) is user
    assert db.closed


def test_ngrok_sites_are_not_trusted_by_default():
    import re

    from app import main

    cors = next(m for m in main.app.user_middleware if m.cls.__name__ == "CORSMiddleware")
    pattern = cors.kwargs["allow_origin_regex"]
    assert re.fullmatch(pattern, "http://localhost:3000")
    assert not re.fullmatch(pattern, "https://someone.ngrok-free.app")


@pytest.mark.parametrize("name", ["auth_voice_enroll", "auth_voice_verify", "voice_barge_check", "auth_voice_session_end"])
def test_voice_endpoints_need_a_login(name):
    from app import voice_api

    params = inspect.signature(getattr(voice_api, name)).parameters
    assert "current_user" in params or "_authorized" in params
    assert "student_key" not in params
