"""Exact comparison of a student's answer with the correct one (Phase 1, item 4).

The LLM grader marks by meaning and can call 14 "correct" for 15. Whenever the
correct answer is a number or an algebraic expression we compare exactly:

* numbers: 15, "fifteen", 3/4 = 0.75 = "three fourths", 1 1/2 = 3/2, 1,50,000
* expressions: 2x + 3 = 3 + 2x, a^2 + 2ab + b^2 = b² + 2ab + a²
* "x = 4" matches 4, units are ignored ("20 cm²" = 20)

Returns CORRECT / INCORRECT, or None when either side can't be read exactly —
then the caller keeps its LLM grade.
"""

from __future__ import annotations

import re

from app.services.equation_check import _parse  # SymPy reader shared with the equation checker

try:
    import sympy
except Exception:  # pragma: no cover
    sympy = None  # type: ignore[assignment]

_ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
    "eighty": 80, "ninety": 90,
}
_SCALES = {"hundred": 100, "thousand": 1000, "lakh": 100000, "lakhs": 100000, "million": 10**6}
_ORDINAL_DEN = {
    "half": 2, "halves": 2, "third": 3, "thirds": 3, "fourth": 4, "fourths": 4, "quarter": 4,
    "quarters": 4, "fifth": 5, "fifths": 5, "sixth": 6, "sixths": 6, "seventh": 7, "sevenths": 7,
    "eighth": 8, "eighths": 8, "ninth": 9, "ninths": 9, "tenth": 10, "tenths": 10,
}
_FILLER_RE = re.compile(
    r"\b(?:i think|i guess|maybe|the answer is|answer is|answer|it is|it's|its|is it|that is|"
    r"that's|equals|equal to|we get|i got|i get|so|um+|uh+|hmm+|okay|ok|well|sir|ma'?am|miss)\b",
    re.I,
)
_VERDICT_WORDS = re.compile(r"\b(?:correct|right|wrong|yes|no)\b", re.I)


def words_to_number(text: str) -> str:
    """'twenty five' -> '25', 'three fourths' -> '3/4', 'one and a half' -> '3/2'."""
    t = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", (text or "").lower())  # twenty-five, not -3

    def number_run(m: re.Match[str]) -> str:
        total, current = 0, 0
        for w in m.group(0).split():
            if w == "and":
                continue
            if w in _ONES:
                current += _ONES[w]
            elif w in _TENS:
                current += _TENS[w]
            elif w in _SCALES:
                current = max(current, 1) * _SCALES[w]
                if _SCALES[w] >= 1000:
                    total, current = total + current, 0
        return str(total + current)

    words = "|".join(list(_ONES) + list(_TENS) + list(_SCALES))
    t = re.sub(rf"\b(?:{words})(?:\s+(?:and\s+)?(?:{words}))*\b", number_run, t)
    t = re.sub(r"\b(\d+)\s+and\s+a\s+half\b", lambda m: f"{int(m.group(1)) * 2 + 1}/2", t)
    t = re.sub(r"\ba\s+half\b|\bone\s+half\b", "1/2", t)
    dens = "|".join(_ORDINAL_DEN)
    t = re.sub(rf"\b(\d+)\s+({dens})\b", lambda m: f"{m.group(1)}/{_ORDINAL_DEN[m.group(2)]}", t)
    t = re.sub(r"\bminus\s+(?=\d)|\bnegative\s+(?=\d)", "-", t)
    t = re.sub(r"\bpoint\s+(\d+)", r".\1", t)
    t = re.sub(r"(\d)\s+\.(\d)", r"\1.\2", t)
    t = re.sub(r"\bplus\b", "+", t)
    t = re.sub(r"\btimes\b|\bmultiplied by\b|\binto\b", "*", t)
    t = re.sub(r"\bover\b|\bdivided by\b|\bby\b", "/", t)
    t = re.sub(r"\s*\bto\s+the\s+power(?:\s+of)?\s*", "^", t)
    t = re.sub(r"\s*\braised\s+to(?:\s+the\s+power(?:\s+of)?)?\s*", "^", t)
    t = re.sub(r"\bsquared\b", "^2", t)
    t = re.sub(r"\bcubed\b", "^3", t)
    return t


def _mixed(text: str) -> str:
    """'1 1/2' -> '(1+1/2)' (a mixed number, not 1 × 1/2)."""
    return re.sub(r"(?<![\d/.])(\d+)\s+(\d+)\s*/\s*(\d+)", r"(\1+\2/\3)", text)


def _candidates(student: str) -> list[str]:
    """Plausible answer strings in the reply, best first."""
    s = words_to_number(student)
    s = _FILLER_RE.sub(" ", s)
    s = _VERDICT_WORDS.sub(" ", s)
    s = re.sub(r"[?!]|\.(?!\d)|,(?!\d{2,3}\b)", " ", s).strip()
    out: list[str] = []
    # "15. We get 15 when we add 4 + 5 + 6": a number said first, on its own, is the answer.
    lead = re.match(r"\s*(-?\d+(?:\.\d+)?(?:\s*/\s*\d+)?)\s*(?:$|[.,!;:])", words_to_number(student))
    if lead:
        out.append(lead.group(1))
    if "=" in s:
        out.append(s.rsplit("=", 1)[1])  # "x = 4", "2x + 3 = 11 so x = 4"
    out.append(s)
    # Just the last number / fraction ("first 9, then 15" -> 15).
    nums = re.findall(r"-?\d+(?:,\d{2,3})*(?:\.\d+)?(?:\s*/\s*\d+)?", s)
    if nums:
        out.append(nums[-1])
    return [_mixed(c.strip()) for c in out if c.strip()]


def _value(text: str):
    if sympy is None:
        return None
    t = _mixed(words_to_number(text))
    if "=" in t:
        t = t.rsplit("=", 1)[1]
    return _parse(t)


def exact_verdict(expected: str, student: str) -> str | None:
    """CORRECT / INCORRECT when both sides read exactly, else None."""
    if sympy is None or not (expected or "").strip() or not (student or "").strip():
        return None
    # "1+2+3+4+5=?" is a new question — never grade it as "5" against the last expected answer.
    if re.search(r"=\s*\?\s*$", (student or "").strip()):
        return None
    plain = words_to_number(expected.replace("*", ""))
    if re.search(r"\b(?:or|and)\b|[,;±]", plain) or re.search(r"[a-z]{3,}", plain):
        return None  # several answers ("x = -2 or x = 2") or a worded answer
    exp = _value(expected.replace("*", "").strip())
    if exp is None:
        return None
    numeric = not exp.free_symbols
    for cand in _candidates(student):
        got = _parse(cand)
        if got is None:
            continue
        if numeric and got.free_symbols:
            continue
        try:
            if sympy.simplify(got - exp) == 0:
                return "CORRECT"
            if numeric:
                places = re.search(r"\.(\d+)", cand)
                if places and abs(float(got) - float(exp)) <= 0.5 * 10 ** (-len(places.group(1))):
                    return "CORRECT"  # 0.33 for 1/3
        except Exception:
            continue
        return "INCORRECT"
    return None
