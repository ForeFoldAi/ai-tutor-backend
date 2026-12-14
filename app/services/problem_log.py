"""Collect real answer problems so they become test questions (Phase 5, item 26).

A turn is logged when:
  * the student pushes back ("that's wrong", "you made a mistake", "no, it's 15"),
  * the tutor apologises for an error ("my mistake", "I was wrong"),
  * an equation in the answer was still wrong after the re-solve,
  * the tutor praised a wrong answer and the guard had to remove it,
  * the student gave the answer a thumbs-down (feedback endpoint).

Each line in the JSONL file holds the question, the tutor's previous and current
answers and why it was logged — no names, ids or other personal details, so the
file can be shared with whoever maintains the test set (scripts/eval).
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from pathlib import Path

logger = logging.getLogger(__name__)

_LOCK = threading.Lock()
_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "problem_log.jsonl"

_PUSHBACK_RE = re.compile(
    r"\b(?:that'?s|that is|it'?s|it is|you'?re|you are)\s+(?:wrong|incorrect|not (?:right|correct))\b|"
    r"\byou (?:made|have made) (?:a )?mistake\b|\bwrong answer\b|\bthat'?s not what i (?:asked|said)\b|"
    r"^\s*no[,!. ]+(?:it'?s|it is|the answer is)\b",
    re.I,
)
_APOLOGY_RE = re.compile(
    r"\b(?:my mistake|i made (?:a|an) (?:mistake|error)|i was wrong|i apologi[sz]e|"
    r"sorry,? (?:i|that was) (?:was )?(?:wrong|incorrect|a mistake)|you'?re right,? (?:it|that)'?s)\b",
    re.I,
)


def _path() -> Path:
    return Path(os.environ.get("PROBLEM_LOG_PATH") or _DEFAULT_PATH)


def _enabled() -> bool:
    return os.environ.get("PROBLEM_LOG", "1").strip().lower() not in ("0", "false", "no", "off")


def _last_assistant(history: list[dict] | None) -> str:
    for turn in reversed(history or []):
        if (turn.get("role") or "") == "assistant":
            return (turn.get("content") or "").strip()
    return ""


def reasons_for(query: str, answer: str, meta: dict | None = None) -> list[str]:
    out: list[str] = []
    if _PUSHBACK_RE.search(query or ""):
        out.append("student_pushback")
    if _APOLOGY_RE.search(answer or ""):
        out.append("tutor_apology")
    if meta:
        if meta.get("equations_verified") is False:
            out.append("equation_still_wrong")
        if meta.get("false_praise_removed"):
            out.append("false_praise_removed")
    return out


def record(
    reasons: list[str],
    *,
    query: str,
    answer: str,
    previous_answer: str = "",
    subject: str = "",
    class_level: str = "",
    chapter: str = "",
    channel: str = "chat",
    answer_mode: str = "",
    note: str = "",
) -> None:
    """Append one problem row. Never raises."""
    if not reasons or not _enabled():
        return
    row = {
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "reasons": reasons,
        "channel": channel,
        "subject": subject,
        "class_level": class_level,
        "chapter": chapter,
        "answer_mode": answer_mode,
        "question": (query or "")[:1000],
        "previous_answer": (previous_answer or "")[:3000],
        "answer": (answer or "")[:3000],
        "note": (note or "")[:500],
    }
    try:
        path = _path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK, path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        logger.info("[PROBLEM_LOG] %s", ",".join(reasons))
    except Exception as exc:
        logger.warning("problem log write failed: %s", exc)


def log_turn(
    query: str,
    answer: str,
    history: list[dict] | None,
    meta: dict | None = None,
    **context: str,
) -> None:
    """Check one finished turn and log it if anything went wrong."""
    reasons = reasons_for(query, answer, meta)
    if reasons:
        record(reasons, query=query, answer=answer, previous_answer=_last_assistant(history), **context)
