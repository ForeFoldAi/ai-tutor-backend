"""How far a topic lesson being built has got, for the student waiting on it.

The percent follows the real stages of the build (read the topic, write the steps, simplify, ...).
Inside a stage it creeps toward the stage's end, slower and slower, so it moves but never claims
work that has not happened. In memory: a restart simply starts the build again.
"""

from __future__ import annotations

import contextvars
import math
import threading
import time

# stage -> (percent at its start, percent at its end, usual seconds, words for the student)
STAGES: dict[str, tuple[int, int, float, str]] = {
    "reading": (3, 10, 3.0, "Reading your textbook"),
    "writing": (10, 60, 15.0, "Writing the lesson steps"),
    "simplifying": (60, 75, 8.0, "Making the words simple"),
    "questions": (75, 83, 5.0, "Making practice questions"),
    "pictures": (83, 90, 8.0, "Drawing pictures"),
    "checking": (90, 93, 4.0, "Checking everything"),
    "clarity": (93, 99, 20.0, "Making every step easy to understand"),
}
_KEEP_SEC = 3600.0

_lock = threading.Lock()
_builds: dict[tuple[str, int], dict] = {}
_current: contextvars.ContextVar[tuple[str, int] | None] = contextvars.ContextVar("lesson_build", default=None)


def begin(chapter_id: str, topic_index: int) -> None:
    """This thread builds this topic. A build already running for it keeps its progress."""
    key = (str(chapter_id), topic_index)
    _current.set(key)
    now = time.monotonic()
    with _lock:
        for k in [k for k, b in _builds.items() if now - b["at"] > _KEEP_SEC]:
            del _builds[k]
        b = _builds.get(key)
        if not b or b["status"] != "building":
            _builds[key] = {"status": "building", "stage": "reading", "at": now}


def stage(name: str) -> None:
    key = _current.get()
    if key is None:
        return
    with _lock:
        _builds[key] = {"status": "building", "stage": name, "at": time.monotonic()}


def finish(status: str, retry_in: float = 0.0) -> None:
    """``status``: ready | waiting (the AI is busy, free again in ``retry_in`` s) | failed."""
    key = _current.get()
    if key is None:
        return
    now = time.monotonic()
    with _lock:
        _builds[key] = {"status": status, "at": now, "retry_at": now + retry_in}
    _current.set(None)


def snapshot(chapter_id: str, topic_index: int) -> dict:
    now = time.monotonic()
    with _lock:
        b = dict(_builds.get((str(chapter_id), topic_index)) or {})
    if not b:
        return {"status": "none", "percent": 0, "stage": ""}
    if b["status"] == "building":
        lo, hi, usual, words = STAGES[b["stage"]]
        done = 1 - math.exp(-(now - b["at"]) / usual)
        return {"status": "building", "percent": int(lo + (hi - lo) * done), "stage": words}
    if b["status"] == "waiting":
        return {"status": "waiting", "percent": 0, "stage": "", "retry_in": max(0, round(b["retry_at"] - now))}
    return {"status": b["status"], "percent": 100 if b["status"] == "ready" else 0, "stage": ""}
