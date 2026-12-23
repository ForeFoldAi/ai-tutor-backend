"""Progress a waiting student sees: real stages, never backwards, never a made-up 100%."""

import asyncio

import httpx
import pytest

from app import main
from app.services import lesson_progress as lp, topic_lesson as tl


@pytest.fixture
def clock(monkeypatch):
    t = [1000.0]
    monkeypatch.setattr(lp.time, "monotonic", lambda: t[0])
    lp._builds.clear()
    yield t
    lp._builds.clear()


def test_percent_only_goes_up_and_stops_before_100(clock):
    lp.begin("759", 1)
    seen = []
    for name in lp.STAGES:
        lp.stage(name)
        for _ in range(4):
            seen.append(lp.snapshot("759", 1)["percent"])
            clock[0] += 20
    assert seen == sorted(seen) and seen[-1] < 100
    lp.finish("ready")
    assert lp.snapshot("759", 1)["percent"] == 100


def test_second_open_keeps_the_running_builds_progress(clock):
    lp.begin("759", 1)
    lp.stage("pictures")
    lp.begin("759", 1)
    assert lp.snapshot("759", 1)["percent"] >= 83


def test_waiting_counts_down(clock):
    lp.begin("759", 1)
    lp.finish("waiting", 600)
    clock[0] += 60
    assert lp.snapshot("759", 1) == {"status": "waiting", "percent": 0, "stage": "", "retry_in": 540}


def _call(monkeypatch, build):
    monkeypatch.setattr("app.modules.student_learning.chapter_access.assert_chapter_access_new_session", lambda *a: None)
    monkeypatch.setattr(tl, "build_topic_lesson", build)
    monkeypatch.setattr(tl, "ready_topics", lambda **k: [{"topic_index": 2, "topic_title": "Digits in Disguise"}])
    monkeypatch.setattr("app.services.llm_client.seconds_until_available", lambda f: 610.0)
    req = main.TopicLessonRequest(board="CBSE", class_level="CLASS_8", subject_name="M", chapter_ids=["759"], topic_index=1)
    return asyncio.run(main.topic_lesson(req, None))


def test_busy_ai_says_when_to_retry_and_what_is_ready(monkeypatch, clock):
    def busy(**k):
        r = httpx.Response(429, request=httpx.Request("POST", "https://x"))
        r.raise_for_status()

    out = _call(monkeypatch, busy)
    assert out["found"] is False
    assert out["progress"]["status"] == "waiting" and out["progress"]["retry_in"] == 610
    assert out["ready_topics"][0]["topic_index"] == 2


def test_other_failure_is_not_called_waiting(monkeypatch, clock):
    out = _call(monkeypatch, lambda **k: None)
    assert out["progress"]["status"] == "failed"
