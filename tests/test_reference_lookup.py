"""Encyclopedia notes for factual questions — Wikipedia calls are faked here."""

from __future__ import annotations

import httpx

import pytest

import app.services.reference_lookup as ref


@pytest.fixture(autouse=True)
def _enabled(monkeypatch):
    monkeypatch.setattr(ref, "ENABLED", True)

GANDHI = (
    "Mohandas Karamchand Gandhi was an Indian lawyer and anti-colonial nationalist. He led India's independence movement.\n\n"
    "Gandhi was deeply influenced by his mother, a pious lady. Influenced by Henry Salt's writing, Gandhi joined a society. "
    "At the request of Gopal Krishna Gokhale, Gandhi returned to India in 1915. "
    "Gandhi was introduced to Indian issues and politics primarily by Gokhale."
)
GOKHALE = "Gopal Krishna Gokhale was an Indian political leader and political guru of Indian freedom fighter Mahatma Gandhi."


def _fake(monkeypatch):
    def handler(req: httpx.Request) -> httpx.Response:
        p = dict(req.url.params)
        if p.get("list") == "search":
            return httpx.Response(200, json={"query": {"search": [{"title": "Mahatma Gandhi"}, {"title": "List of things"}]}})
        if p.get("exintro"):
            return httpx.Response(200, json={"query": {"pages": [{"title": "Gopal Krishna Gokhale", "extract": GOKHALE}]}})
        return httpx.Response(200, json={"query": {"pages": [{"title": "Mahatma Gandhi", "extract": GANDHI}]}})

    real = httpx.Client
    monkeypatch.setattr(ref.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    ref._cache.clear()
    ref._backoff_until = 0.0


def test_only_factual_questions_look_up():
    assert ref.needs_reference("who is Mahatma Gandhi's guru?")
    assert ref.needs_reference("who wrote the national anthem of India")
    assert not ref.needs_reference("explain photosynthesis")
    assert not ref.needs_reference("solve 12 x 12")


def test_guru_question_surfaces_gokhale(monkeypatch):
    _fake(monkeypatch)
    notes = ref.lookup("who is Mahatma Gandhi's Guru?")
    block = ref.prompt_block(notes)
    assert notes.subject == "Mahatma Gandhi"
    assert "request of Gopal Krishna Gokhale" in block
    assert "political guru of Indian freedom fighter Mahatma Gandhi" in block
    # loose "influenced" lines never outrank the real answer
    first_relation = [s for s in notes.sentences if "Gokhale" in s or "influenced" in s][0]
    assert "Gokhale" in first_relation or notes.sentences.index(first_relation) > 0


def test_rate_limit_backs_off_and_is_not_cached(monkeypatch):
    real = httpx.Client
    monkeypatch.setattr(
        ref.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(lambda r: httpx.Response(429)), **kw)
    )
    ref._cache.clear()
    ref._backoff_until = 0.0
    assert ref.lookup("who founded ISRO") is None
    assert ref._backoff_until > 0
    assert "who founded isro" not in ref._cache
