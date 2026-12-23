"""All Groq keys get their chance before the secondary provider (Mistral) answers."""

import asyncio

import httpx
import pytest

from app.main import app  # noqa: F401 — app import order avoids circular imports
from app.services import key_pool, llm_client as c

GROQ = "https://groq.test/v1"
KEYS = ["g1", "g2", "g3", "g4", "g5"]


@pytest.fixture
def llm(monkeypatch):
    key_pool.reset()
    seen: list[str] = []
    replies: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers["authorization"].removeprefix("Bearer ")
        seen.append(auth)
        reply = replies.get(auth, 200)
        if isinstance(reply, Exception):
            raise reply
        if reply == 200:
            return httpx.Response(200, json={"choices": [{"message": {"content": f"from {auth}"}}]})
        return httpx.Response(reply, headers={"Retry-After": "30"}, json={})

    monkeypatch.setattr(c, "llm_base_url_for", lambda feature="chat": GROQ)
    monkeypatch.setattr(c, "llm_key_pool_for", lambda feature="chat": list(KEYS))
    monkeypatch.setattr(c, "llm_model_for", lambda feature="chat": "m")
    monkeypatch.setattr(
        c,
        "llm_fallback_for",
        lambda feature="chat": {"base_url": "https://mistral.test/v1", "key": "m1", "keys": ["m1"], "model": "m"},
    )
    monkeypatch.setattr(c, "_TRANSPORT", httpx.MockTransport(handler))
    monkeypatch.setattr(c, "ensure_llm_config", lambda feature="chat": None)
    c._loop_state.clear()

    def ask() -> str:
        return asyncio.run(c.complete([{"role": "user", "content": "x"}], feature="assistant"))

    yield seen, replies, ask
    key_pool.reset()


def test_rate_limited_groq_keys_are_all_tried_before_mistral(llm):
    seen, replies, ask = llm
    replies.update({k: 429 for k in KEYS})
    assert ask() == "from m1"
    assert sorted(seen[:5]) == KEYS and seen[5] == "m1"


def test_revoked_groq_key_moves_to_next_groq_key(llm):
    seen, replies, ask = llm
    replies.update({k: 401 for k in KEYS[:4]})
    assert ask() == "from g5"
    assert "m1" not in seen


def test_groq_outage_skips_remaining_groq_keys(llm):
    seen, replies, ask = llm
    replies.update({k: httpx.ConnectError("down") for k in KEYS})
    assert ask() == "from m1"
    assert seen[-1] == "m1" and len(seen) == 2


def test_request_too_large_for_groq_goes_to_mistral(llm):
    seen, replies, ask = llm
    replies.update({k: 413 for k in KEYS})
    assert ask() == "from m1"
    assert len(seen) == 2


def test_groq_key_free_within_a_moment_beats_mistral(llm):
    seen, replies, ask = llm
    for k in KEYS:
        key_pool.cool(GROQ, k, 0.5 if k == "g3" else 30.0)
    targets = [t["key"] for t in c._targets("assistant")]
    assert targets[0] == "g3" and targets[1] == "m1"


# --- complete_sync (lesson plans): a daily-quota 429 must not put a student on hold ----------


@pytest.fixture
def sync_llm(llm, monkeypatch):
    seen, _, _ = llm
    retry_after: dict[str, str] = {}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers["authorization"].removeprefix("Bearer ")
        seen.append(auth)
        if auth in retry_after:
            return httpx.Response(429, headers={"Retry-After": retry_after[auth]}, json={})
        return httpx.Response(200, json={"choices": [{"message": {"content": f"from {auth}"}}]})

    monkeypatch.setattr(c, "_sync_client", httpx.Client(transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(c, "_next_start_at", {})
    monkeypatch.setattr(c.time, "sleep", sleeps.append)

    def ask() -> str:
        return c.complete_sync([{"role": "user", "content": "x"}], feature="topic_lesson")

    return seen, retry_after, sleeps, ask


def test_sync_gives_up_at_once_when_every_key_is_out_of_daily_quota(sync_llm):
    seen, retry_after, sleeps, ask = sync_llm
    retry_after.update({k: "1745" for k in KEYS})
    with pytest.raises(httpx.HTTPStatusError):
        ask()
    assert sorted(seen) == KEYS  # each key tried once
    assert sum(sleeps) == 0
    # The next call is not made to wait out the quota either.
    retry_after.clear()
    assert ask().startswith("from g")
    assert max(sleeps, default=0) <= c._SYNC_MAX_WAIT_SEC


def test_sync_tries_the_last_key_too(sync_llm):
    _, retry_after, sleeps, ask = sync_llm
    retry_after.update({k: "1745" for k in KEYS[:4]})
    assert ask() == "from g5"
    assert sum(sleeps) == 0


def test_sync_still_waits_out_a_short_limit(sync_llm):
    _, retry_after, sleeps, ask = sync_llm
    retry_after.update({k: "1745" for k in KEYS})
    retry_after["g3"] = "4"
    with pytest.raises(httpx.HTTPStatusError):
        ask()
    assert any(3 < s <= 4 for s in sleeps)  # the soonest key sets the wait, not 1745 s
    assert max(sleeps) <= c._SYNC_MAX_WAIT_SEC
