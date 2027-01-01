"""Correct wrong arithmetic claims in a tutor answer before the student keeps it.

The model is reliable at explaining but not at arithmetic inside an analogy: asked to explain
2⁵ "more simply" it wrote "2⁵ = 64" (Student-understanding eval, 2026-11-23). A wrong number in
an explanation teaches the wrong thing, so simple, fully-numeric claims are recomputed:

  power claims     2⁵ = 64 · 2^5 is 64 · 2 to the power 5 equals 64 · 2**5 = 64
  product chains   2 × 2 × 2 × 2 × 2 = 64 · 3 x 3 x 3 = 9
  sum chains       5² + 12² = 144 + 144 = 169 → 5² + 12² = 25 + 144 = 169 · 3 + 4 = 8 → 7

Only exact integer claims are touched; anything ambiguous is left alone.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")
# A plain integer that is not part of 1,000 / 2.5 (those are left alone).
_NUM = r"(?<![\d,.])\d{1,6}(?![.,]?\d)"
_RESULT = r"(\**\s*)(\d{1,3}(?:,\d{2,3})+|\d{1,12})(\s*\**)(?!\d|[⁰¹⁴⁵⁶⁷⁸⁹⁻]|\s*(?:[\^²³×✕*/·÷:√(]|x\s*\d|\\times|\\cdot|\\div|[+\-−]\s*\d))"
_EQ = r"\s*(?:=|is|equals|gives(?:\s+you)?|makes)\s*"

_POWER_RE = re.compile(
    rf"\b({_NUM})\s*(?:\^|\*\*|([⁰¹²³⁴⁵⁶⁷⁸⁹]+)|\s+to\s+the\s+power(?:\s+of)?\s+)\s*({_NUM})?"
    rf"(\**){_EQ}{_RESULT}",
    re.I,
)
_PRODUCT_RE = re.compile(
    rf"\b({_NUM}(?:\s*[×✕*]\s*{_NUM}|\s+x\s+{_NUM})+)\s*=\s*{_RESULT}",
    re.I,
)

_MAX_EXP = 30


def _as_int(text: str) -> int:
    return int(text.replace(",", ""))


def _inside_longer_expression(m: re.Match[str]) -> bool:
    """True when the match is one piece of a bigger sum ("5^2 + 12^2 = 169": not "12^2 = 169")."""
    before = m.string[: m.start()].rstrip()
    if re.search(r"(?:(?<!\*)\*|[}×✕/·÷:√+\-−(^]|\d\s*x|\\times|\\cdot|\\div)$", before):
        return True
    return False


def _fix_power(m: re.Match[str]) -> str:
    if _inside_longer_expression(m):
        return m.group(0)
    base = int(m.group(1))
    exp_txt = (m.group(2) or "").translate(_SUP) or (m.group(3) or "")
    if not exp_txt.isdigit():
        return m.group(0)
    exp = int(exp_txt)
    if exp > _MAX_EXP:
        return m.group(0)
    right = base ** exp
    claimed = _as_int(m.group(6))
    if claimed == right:
        return m.group(0)
    logger.info("arithmetic_check: %s^%s claimed %s, corrected to %s", base, exp, claimed, right)
    start, end = m.span(6)
    s0 = m.start(0)
    whole = m.group(0)
    return whole[: start - s0] + str(right) + whole[end - s0 :]


def _fix_product(m: re.Match[str]) -> str:
    if _inside_longer_expression(m):
        return m.group(0)
    factors = [int(x) for x in re.findall(r"\d+", m.group(1))]
    right = 1
    for f in factors:
        right *= f
    claimed = _as_int(m.group(3))
    if claimed == right:
        return m.group(0)
    logger.info("arithmetic_check: %s claimed %s, corrected to %s", m.group(1), claimed, right)
    start, end = m.span(3)
    s0 = m.start(0)
    whole = m.group(0)
    return whole[: start - s0] + str(right) + whole[end - s0 :]


# One term: 12 · 5^2 · 5² · 5^{2} · 3 × 4 · 3 \\times 4 (integers only).
_POW = r"\d{1,6}(?:\s*\^\s*\{?\s*\d\s*\}?|[²³])?"
_TERM = rf"{_POW}(?:\s*(?:×|✕|\*|\\times|\\cdot|·)\s*{_POW})*"
_EXPR = rf"{_TERM}(?:\s*[+\-−]\s*{_TERM})*"
_CHAIN_RE = re.compile(rf"(?<![\w^.,{{}}/])({_EXPR}(?:\s*=\s*{_EXPR})+)(?![\w.,]?\d|[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]|\s*[/(^×*÷:√])")
_SPLIT_TERMS_RE = re.compile(r"\s*([+\-−])\s*")


def _term_value(term: str) -> int:
    value = 1
    for factor in re.split(r"\s*(?:×|✕|\*|\\times|\\cdot|·)\s*", term.strip()):
        f = factor.replace("²", "^2").replace("³", "^3")
        m = re.fullmatch(r"(\d+)\s*(?:\^\s*\{?\s*(\d)\s*\}?)?", f.strip())
        if not m:
            raise ValueError(term)
        value *= int(m.group(1)) ** int(m.group(2) or 1)
    return value


def _terms(expr: str) -> tuple[list[str], list[str]]:
    """(terms, signs) of 'a + b − c' — signs[0] is '+'."""
    parts = _SPLIT_TERMS_RE.split(expr.strip())
    terms, signs = [parts[0]], ["+"]
    for i in range(1, len(parts), 2):
        signs.append(parts[i])
        terms.append(parts[i + 1])
    return terms, signs


def _value(expr: str) -> int:
    terms, signs = _terms(expr)
    return sum(_term_value(t) * (-1 if sg in "-−" else 1) for t, sg in zip(terms, signs))


def _has_operation(expr: str) -> bool:
    return bool(re.search(r"[+\-−×✕*^²³·]|\\times|\\cdot", expr))


def _fix_chain(m: re.Match[str]) -> str:
    """Make every step of 'a = b = c' agree with the first step, which states the sum."""
    chain = m.group(1)
    before = m.string[: m.start()].rstrip()
    if re.search(r"(?:(?<!\*)\*|[}×✕/·÷:√+\-−(^=]|\d\s*x|\\times|\\cdot|\\div)$", before):
        return m.group(0)  # the middle of a longer expression: "\frac{1}{2} × 4 × 16 = 32"
    after = m.string[m.end():].lstrip()
    if re.match(r"(?:\*(?!\*)|[×✕/·÷:√+\-−^(]|x\s*\d|\\times|\\cdot|\\div)", after):
        return m.group(0)
    segments = re.split(r"(\s*=\s*)", chain)
    exprs, seps = segments[0::2], segments[1::2]
    first = exprs[0]
    if not _has_operation(first):
        return m.group(0)
    try:
        target = _value(first)
        first_terms, first_signs = _terms(first)
        first_values = [_term_value(t) for t in first_terms]
    except (ValueError, IndexError):
        return m.group(0)
    changed = False
    out = [first]
    for expr in exprs[1:]:
        try:
            ok = _value(expr) == target
        except (ValueError, IndexError):
            return m.group(0)
        if ok:
            out.append(expr)
            continue
        terms, signs = _terms(expr)
        lead = expr[: len(expr) - len(expr.lstrip())]
        trail = expr[len(expr.rstrip()):]
        if len(terms) == 1 and not _has_operation(expr) and target >= 0:
            out.append(f"{lead}{target}{trail}")
        elif len(terms) == len(first_terms) and signs == first_signs and len(terms) > 1:
            # The step that works out each term: "144 + 144" → "25 + 144".
            body = str(first_values[0])
            for sg, v in zip(signs[1:], first_values[1:]):
                body += f" {sg} {v}"
            out.append(f"{lead}{body}{trail}")
        else:
            return m.group(0)
        changed = True
    if not changed:
        return m.group(0)
    fixed = "".join(e + (seps[i] if i < len(seps) else "") for i, e in enumerate(out))
    logger.info("arithmetic_check: %r corrected to %r", chain, fixed)
    return m.group(0).replace(chain, fixed, 1)


def hide_list_dashes(text: str) -> str:
    """A list dash is not a minus sign: "- 7 × 7 = 49" was "corrected" to -49. Same length; undo with replace."""
    return re.sub(r"(?m)^([ \t]*)- (?=\S)", "\\1\x00 ", text)


def fix_arithmetic_claims(text: str) -> str:
    """Return ``text`` with wrong power / product results replaced by the correct value."""
    if not text or not re.search(r"\d", text):
        return text
    try:
        out = hide_list_dashes(text)
        out = _POWER_RE.sub(_fix_power, out)
        out = _PRODUCT_RE.sub(_fix_product, out)
        return _CHAIN_RE.sub(_fix_chain, out).replace("\x00", "-")
    except Exception as exc:  # never break an answer over a checker bug
        logger.warning("arithmetic_check failed: %s", exc)
        return text


_ABBREV_RE = re.compile(r"\b(?:fig|figs|e\.g|i\.e|etc|dr|mr|mrs|ms|no|vs|ch|pg|p|approx)\.$", re.I)
_SENTENCE_END_RE = re.compile(r"[.!?…)\]\"'”’*`$]\s*$")


def trim_incomplete_tail(text: str) -> str:
    """Cut an answer that stops mid-sentence (token limit) back to its last full sentence.

    "…**Quick check**: If you look at Fig. 2.30 (a Vijayan" → ends at the previous sentence.
    Left alone when the cut would drop more than 40% of the answer.
    """
    t = (text or "").rstrip()
    if not t or _SENTENCE_END_RE.search(t) or t.endswith("```"):
        return text
    ends = [
        m.end() for m in re.finditer(r"[.!?](?=\s|$)|[.!?]\*\*(?=\s|$)", t)
        if not _ABBREV_RE.search(t[: m.start() + 1])
    ]
    if not ends:
        return text
    cut = t[: ends[-1]].rstrip()
    # Drop a dangling list bullet / heading left at the end.
    if len(cut) < 0.6 * len(t):
        return text
    return cut
