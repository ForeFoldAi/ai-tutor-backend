"""Why was the answer wrong? (Phase 4, item 18 — Python twin of the voice server's
mistake-diagnosis.ts, used for chat check-ins and chat quizzes.)

The question's arithmetic is recomputed the common wrong ways; when the student's
number matches one, the hint names that slip without giving the answer.
"""

from __future__ import annotations

import re
from fractions import Fraction

from app.services.answer_match import words_to_number

_NUM = r"-?\d+(?:\.\d+)?"
_EXPR_RE = re.compile(rf"{_NUM}(?:\s*[-+*/×÷x]\s*{_NUM})+")
_TERM_RE = re.compile(rf"([-+*/])?\s*({_NUM})")


def _terms(question: str) -> list[tuple[str, float]] | None:
    text = words_to_number(question or "").replace("×", "*").replace("÷", "/").replace("−", "-")
    text = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", text)
    found = _EXPR_RE.findall(text)
    if not found:
        return None
    expr = max(found, key=len)
    terms = [("+" if i == 0 else (op or "+"), float(v)) for i, (op, v) in enumerate(_TERM_RE.findall(expr))]
    return terms if len(terms) >= 2 else None


def _evaluate(terms: list[tuple[str, float]], override: str | None = None) -> float:
    vals = [v for _, v in terms]
    ops = ["+"] + [override or op for op, _ in terms[1:]]
    sums, signs = [vals[0]], ["+"]
    for op, v in zip(ops[1:], vals[1:]):
        if op in "*/":
            last = sums.pop()
            sums.append(last * v if op == "*" else last / v)
        else:
            sums.append(v)
            signs.append(op)
    total = sums[0]
    for sg, v in zip(signs[1:], sums[1:]):
        total = total - v if sg == "-" else total + v
    return total


def _same(a: float, b: float) -> bool:
    return abs(a - b) < 1e-9


def _fraction_slip(question: str, student: str) -> str | None:
    q = re.search(r"(\d+)\s*/\s*(\d+)\s*([+-])\s*(\d+)\s*/\s*(\d+)", question or "")
    s = re.search(r"(-?\d+)\s*/\s*(\d+)", words_to_number(student or ""))
    if not q or not s:
        return None
    a, b, op, c, d = int(q[1]), int(q[2]), q[3], int(q[4]), int(q[5])
    n, m = int(s[1]), int(s[2])
    top = a + c if op == "+" else a - c
    if n == top and m == b + d:
        return (
            "It looks like you added the bottom numbers too. With fractions we first make the "
            "denominators the same, then add only the tops."
        )
    if n == top and m == b * d and b != d:
        return (
            "You found a common denominator, but the top numbers need to be changed to match it "
            "before you add them."
        )
    return None


def diagnose_mistake(question: str, expected: str, student: str) -> str | None:
    """A short, answer-free hint naming the likely slip, or None."""
    frac = _fraction_slip(question, student)
    if frac:
        return frac
    terms = _terms(question)
    said = re.findall(_NUM, words_to_number(student or ""))
    if not terms or not said:
        return None
    got = float(said[-1])
    try:
        right = float(Fraction(str(expected).replace("*", "").strip()))
    except (ValueError, ZeroDivisionError):
        right = _evaluate(terms)
    if _same(got, right):
        return None
    if len(terms) >= 3:
        for i in range(len(terms)):
            rest = [t for j, t in enumerate(terms) if j != i]
            rest[0] = ("+", rest[0][1])
            if _same(_evaluate(rest), got):
                return f"It looks like one of the numbers was left out. Check that you used all {len(terms)} of them."
    ops = {op for op, _ in terms[1:]}
    if len(ops) == 1:
        op = next(iter(ops))
        if op in "*/" and _same(_evaluate(terms, "+"), got):
            return (
                "It looks like you added the numbers. This one asks you to multiply."
                if op == "*"
                else "It looks like you added. This one asks you to divide."
            )
        if op == "+" and _same(_evaluate(terms, "*"), got):
            return "It looks like you multiplied. This one asks you to add."
        if op == "-" and _same(_evaluate(terms, "+"), got):
            return "It looks like you added. This one asks you to subtract."
        if op == "-" and len(terms) == 2 and _same(terms[1][1] - terms[0][1], got):
            return "Check the order: we take the second number away from the first, so watch the sign of the answer."
    if _same(got, -right):
        return "The size of your answer is right, but check the sign — is it positive or negative?"
    diff = abs(got - right)
    if _same(diff, 10) or _same(diff, 100):
        return "You're close. Check the carrying or borrowing between the columns."
    if _same(diff, 1):
        return "So close — you're just one away. Add it once more, slowly."
    return None
