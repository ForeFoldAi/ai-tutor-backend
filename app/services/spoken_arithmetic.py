"""Plain arithmetic a tutor asks aloud: "Let's try adding 4 plus 5 plus 6. What do you get?"

The voice LLM writes sums in words and often puts them in the sentence *before* the
question mark, so SymPy on the question sentence alone ("What do you get?") finds
nothing. Used for the voice answer key and to seed the number-line lab with the
numbers actually being asked about.

Mirrors Voice/backend src/modules/tutor/arithmetic-question.ts — keep in sync.
"""

from __future__ import annotations

import re
from fractions import Fraction

_NUM = r"-?\d+(?:\.\d+)?"
# Bounded so "2 + 3^2", "√4 + 5" or "(2 + 3) × 4" are never read as a plain "2 + 3".
_EXPR_RE = re.compile(
    rf"(?<![\w.^)√/]){_NUM}(?:\s*[+\-*/]\s*{_NUM})+(?![\w.]*\d|\s*[\^²³(!%]|\s*\))"
)
_STATED_AFTER = re.compile(r"^\s*(?:=|is|equals|makes|gives)\s*-?\d", re.I)
_LIST_RE = re.compile(
    r"\b(?:add|adding|sum\s+of|total\s+of)\s+(\d+(?:\s*,\s*\d+)*(?:\s*,?\s*and\s+\d+)?)"
)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


def _normalize(text: str) -> str:
    s = (text or "").lower()
    s = re.sub(r"(\d),(\d{3})\b", r"\1\2", s)
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("✕", "*").replace("·", "*")
    s = s.replace("÷", "/").replace("²", "^2").replace("³", "^3")
    s = _LIST_RE.sub(
        lambda m: " + ".join(p for p in re.split(r"\s*(?:,\s*and|,|and)\s*", m.group(1)) if p), s
    )
    s = re.sub(r"\b(?:subtract|take\s+away)\s+(\d+)\s+from\s+(\d+)", r"\2 - \1", s)
    s = re.sub(r"\bmultiplied\s+by\b|\btimes\b|(?<=\d)\s*x\s*(?=\d)", " * ", s)
    s = re.sub(r"\bdivided\s+by\b", " / ", s)
    s = re.sub(r"\bmultiply\s+(\S+)\s+(?:by|and)\s+(?=\d)", r"\1 * ", s)
    s = re.sub(r"\bdivide\s+(\S+)\s+by\s+(?=\d)", r"\1 / ", s)
    # "3 by 4" is how Indian classrooms say the fraction 3/4 — but not "increase 5 by 2".
    s = re.sub(
        r"(?<!increase )(?<!decrease )(?<!reduce )(?<!multiply )(?<!divide )(?<!raise )"
        r"(?<![/\d])(\b\d+)\s+by\s+(?=\d)",
        r"\1/",
        s,
    )
    s = re.sub(r"\bplus\b", " + ", s)
    # A leading "minus 19" is a negative number, not a subtraction from nothing.
    s = re.sub(r"(^|\b(?:is|of|from|was|at)\s+|[(=]\s*)minus\s+(?=\d)", r"\1-", s)
    s = re.sub(r"\bminus\b", " - ", s)
    return re.sub(r"\s+", " ", s)


def _tokens(expr: str) -> list[Fraction | str]:
    out: list[Fraction | str] = []
    for t in re.findall(r"-?\d+(?:\.\d+)?|[+\-*/]", expr.replace(" ", "")):
        if re.match(r"-?\d", t):
            if out and not isinstance(out[-1], str):
                out.append("+")  # "10-4" tokenised as 10, -4
            out.append(Fraction(t))
        else:
            out.append(t)
    return out


def _evaluate(expr: str) -> Fraction | None:
    """Exact value (fractions stay fractions: 1/3 − 1/2 = −1/6)."""
    terms: list[Fraction] = []
    sign, cur, mul = Fraction(1), None, ""
    for it in _tokens(expr):
        if not isinstance(it, str):
            if cur is None:
                cur = it
            elif mul == "*":
                cur *= it
            elif mul == "/":
                if it == 0:
                    return None
                cur /= it
            mul = ""
        elif it in "*/":
            mul = it
        else:
            if cur is not None:
                terms.append(sign * cur)
            cur, sign = None, Fraction(-1 if it == "-" else 1)
    if cur is not None:
        terms.append(sign * cur)
    return sum(terms) if terms else None


def asked_expression(sentence: str) -> str:
    """Last unanswered arithmetic expression in a sentence ("4 + 5 + 6"), or ""."""
    s = _normalize(sentence)
    found = ""
    for m in _EXPR_RE.finditer(s):
        if _STATED_AFTER.match(s[m.end():]):
            continue  # "4 + 5 = 9" is worked, not asked
        found = m.group(0)
    return found


def _question_sentences(reply: str) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_RE.split(reply or "") if s.strip()]
    qi = max((i for i, s in enumerate(sentences) if "?" in s), default=-1)
    if qi < 0:
        return []
    return [s for s in (sentences[qi], sentences[qi - 1] if qi > 0 else "") if s]


def _format(value: Fraction, expr: str) -> str:
    """15 · 3/4 (the question had fractions) · 2.75 (it had decimals) · "" when unclear."""
    if value.denominator == 1:
        return str(value.numerator)
    if re.search(r"\d/\d", expr):  # written fractions (1/3, "1 by 3"); "7 ÷ 2" is division
        return f"{value.numerator}/{value.denominator}"
    if "." in expr:
        return f"{float(value):.6f}".rstrip("0").rstrip(".")
    return ""  # a whole-number sum that came out fractional: a misread, don't grade on it


def spoken_arithmetic_answer(reply: str) -> str:
    """Exact answer to the arithmetic the reply's open question asks, or ""."""
    for s in _question_sentences(reply):
        expr = asked_expression(s)
        if not expr:
            continue
        value = _evaluate(expr)
        if value is None:
            return ""
        return _format(value, expr)
    return ""


def first_operation(text: str) -> tuple[float, float] | None:
    """(start, signed jump) of the first + / − step in the text's arithmetic: "4 plus 5 plus 6" → (4, 5).

    Only sums and differences — a product on a number line is a different picture.
    """
    s = _normalize(text)
    for m in _EXPR_RE.finditer(s):
        expr = m.group(0)
        if re.search(r"[*/]", expr):
            continue
        toks = _tokens(expr)
        if len(toks) >= 3 and not isinstance(toks[0], str) and not isinstance(toks[2], str):
            jump = toks[2] if toks[1] == "+" else -toks[2]
            return float(toks[0]), float(jump)  # type: ignore[arg-type]
    return None
