#!/usr/bin/env python3
"""Score a live_chapter_audit.py result for the problems found on 2026-12-14 (no LLM, no quota).

  .venv/bin/python scripts/eval/score_live_audit.py /path/audit.json [more.json ...]

Exit code 1 when any hard check fails, so it can gate a re-run.
Hard checks: same lesson after "next" (loop), picture request repeating the last answer,
quota fallback text, crash, a clock / body-health panel on a turn that is not about them.
Soft (reported): off-chapter disclaimers, picture requests with no picture, chapter with no image.
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path

_NEXT_RE = re.compile(r"^(?:ok,?\s*)?next\b|continue|move on", re.I)
_PICTURE_RE = re.compile(r"\b(?:show|picture|image|figure|diagram)\b", re.I)
_FALLBACK_RE = re.compile(r"I'?m a little slow right now|try again in a moment", re.I)
_OFF_CHAPTER_RE = re.compile(r"This isn'?t in your chapter", re.I)


def _sim(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, (a or "")[:700], (b or "")[:700]).ratio()


def score(chapters: list[dict]) -> tuple[list[str], list[str]]:
    hard: list[str] = []
    soft: list[str] = []
    for ch in chapters:
        name = ch.get("chapter", "?")
        turns = ch.get("turns") or []
        if not any(t.get("images") for t in turns):
            soft.append(f"{name}: no textbook image in {len(turns)} turns")
        for i, t in enumerate(turns):
            q, a = t.get("q", ""), t.get("answer", "")
            tag = f"{name} T{i + 1} {q[:45]!r}"
            # A resumed session starts fresh: the turn before it belongs to another session.
            prev = turns[i - 1].get("answer", "") if i and not t.get("resume_from") else ""
            if t.get("error"):
                hard.append(f"{tag}: error {t['error']}")
            if _FALLBACK_RE.search(a):
                hard.append(f"{tag}: quota fallback text")
            if prev and _NEXT_RE.search(q) and _sim(a, prev) > 0.6:
                hard.append(f"{tag}: same lesson again after 'next' (similarity {_sim(a, prev):.2f})")
            if prev and _PICTURE_RE.search(q) and _sim(a, prev) > 0.8:
                hard.append(f"{tag}: picture request repeated the previous answer")
            if _PICTURE_RE.search(q) and not t.get("images"):
                soft.append(f"{tag}: picture asked, none shown")
            if t.get("math_lesson") == "clock-time" and not re.search(r"\b(clock|o'clock|a\.m|p\.m)", q + a, re.I):
                hard.append(f"{tag}: clock panel on a non-clock turn")
            if t.get("lab") == "human-body-system-3d" and not re.search(r"\b(body|health|organ|diet)", q, re.I):
                hard.append(f"{tag}: body-health lab on an unrelated turn")
            if _OFF_CHAPTER_RE.search(a):
                soft.append(f"{tag}: says 'not in your chapter' (check it is true)")
    return hard, soft


def main() -> int:
    chapters: list[dict] = []
    for p in sys.argv[1:]:
        chapters += json.loads(Path(p).read_text())
    hard, soft = score(chapters)
    turns = sum(len(c.get("turns") or []) for c in chapters)
    tokens = sum(t.get("tokens") or 0 for c in chapters for t in c.get("turns") or [])
    print(f"{len(chapters)} chapters, {turns} turns, {tokens} tokens")
    print(f"\nHARD ({len(hard)})")
    for h in hard:
        print("  ✗", h)
    print(f"\nSOFT ({len(soft)})")
    for s in soft:
        print("  ·", s)
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main())
