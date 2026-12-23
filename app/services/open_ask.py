"""Questions with many right answers ("Write one expression using 1, 2, 3, 4 with a minus sign").

The saved answer is only one example, so another right expression must not be compared with its value.
Same rules as open-ask.ts in the voice server.
"""

from __future__ import annotations

import re

_USING = re.compile(r"\b(?:using|with|from)\s+(?:the\s+)?(?:numbers?\s+|digits?\s+)?(\d+(?:\s*(?:,|and|,\s*and)\s*\d+)+)", re.I)
_MAKE = re.compile(r"\b(?:write|make|give|form|create|find|say|tell)\b[^.?!]*\b(?:expression|sum|way|combination)s?\b", re.I)
_ANY = re.compile(r"\b(?:any (?:one|two|three|number|example|pair|expression)|one possible|another example|an example of|one example)\b", re.I)
_TARGET = re.compile(r"\b(?:equals?|equal to|gives?|value|result|total|answer is|to get|to make|so that|divisible|multiple|even|odd)\b", re.I)


def _asked_numbers(question: str) -> list[str]:
    m = _USING.search(question or "")
    return re.findall(r"\d+", m.group(1)) if m and _MAKE.search(question) else []


def is_open_ask(question: str) -> bool:
    return bool(_asked_numbers(question)) or bool(_ANY.search(question or ""))


def grade_open_ask(question: str, answer: str) -> str | None:
    """CORRECT / INCORRECT when code can tell, else None (the AI decides)."""
    want = _asked_numbers(question)
    if not want or _TARGET.search(question):
        return None
    t = re.sub(r"[−–]", "-", (answer or "").lower())
    t = re.sub(r"\b(?:minus|negative|subtract)\b", "-", t)
    t = re.sub(r"\bplus\b", "+", t)
    t = re.sub(r"^\s*(?:it'?s|it is|my (?:expression|answer) is|i think|the (?:expression|answer) is)\s+", "", t)
    if re.search(r"[^\d\s,.+\-()]", t) or re.search(r"\d\.\d", t):
        return None
    if sorted(re.findall(r"\d+", t)) != sorted(want):
        return None
    minus, plus = "-" in t, "+" in t
    need_minus = bool(re.search(r"\b(?:minus|subtract\w*|negative)\b", question, re.I))
    need_plus = bool(re.search(r"\b(?:plus|add\w*)\b", question, re.I))
    if (need_minus and not minus) or (need_plus and not plus):
        # Signs were written, but not the one asked for. With no sign at all it may be lost speech.
        only_other = (plus or minus) and not re.search(r"\d[\s,.]+\d", t)
        return "INCORRECT" if only_other else None
    return "CORRECT" if minus or plus else None
