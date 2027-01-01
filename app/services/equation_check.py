"""Check every equation in a tutor answer with SymPy (Phase 1, items 3 and 5).

``arithmetic_check.fix_arithmetic_claims`` repairs simple whole-number sums. This
module goes further and reads every ``=`` claim it can parse:

* fractions, decimals, percentages, brackets, powers, square roots, LaTeX
  (``\\frac{3}{4} + \\frac{1}{2} = \\frac{5}{4}``, ``2.5 × 4 = 10``, ``√49 = 7``)
* chains (``3/4 + 1/2 = 6/8 + 4/8 = 10/8``): every step must equal the first
* worked solutions in one variable (``2x + 3 = 11 … x = 4``): the stated
  value must satisfy the equations that came before it

A wrong single-number result is corrected in place. A wrong step that cannot be
rewritten safely (an expression, or a solution that doesn't fit) is reported, so
the caller can regenerate the answer instead of showing it.

Anything it cannot parse is left alone — it never blocks an answer on a parser gap.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from fractions import Fraction

logger = logging.getLogger(__name__)

try:  # SymPy is a hard dependency of the maths engine; stay importable without it.
    import sympy
    from sympy.parsing.sympy_parser import (
        convert_xor,
        implicit_multiplication_application,
        parse_expr,
        rationalize,
        standard_transformations,
    )

    _TRANSFORMS = standard_transformations + (
        implicit_multiplication_application,
        convert_xor,
        rationalize,
    )
except Exception:  # pragma: no cover
    sympy = None  # type: ignore[assignment]

_VARS = "xyzabnmpqt"
_SUP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻", "0123456789-")
_UNITS = (
    r"(?:sq\.?\s*(?:cm|m|km|mm)|cm²|cm³|m²|m³|km²|mm²|cm2|cm3|m2|m3|km/h|km|cm|mm|kg|mg|ml|"
    r"litres?|liters?|metres?|meters?|grams?|rupees|rs\.?|paise|hours?|hrs?|minutes?|mins?|"
    r"seconds?|secs?|days?|years?|units?|degrees|°|₹)"
)
# One maths run: numbers, single-letter variables, operators, LaTeX commands, units, spaces.
_RUN_RE = re.compile(
    r"(?:\\frac|\\dfrac|\\sqrt|\\times|\\cdot|\\div|\\left|\\right|\\[()\[\]]|\$|"
    rf"\b{_UNITS}(?![a-z])|"
    r"\d+(?:,\d{2,3})*(?:\.\d+)?|"
    rf"(?<![A-Za-z])[{_VARS}](?![A-Za-z])|"
    # 2ab, ab², (ab): a variable product — never a bare English word like "at" / "an".
    rf"(?<=[\d)])[{_VARS}]{{2,3}}(?![A-Za-z])|(?<![A-Za-z])[{_VARS}]{{2,3}}(?=\s*[\^²³(])|"
    rf"(?<=[+\-−*×=(]\s)[{_VARS}]{{2,3}}(?=\s*[+\-−*×=)])|"
    r"[+\-−–*/^()×✕÷·=√²³⁰¹⁴⁵⁶⁷⁸⁹⁻%{}\[\]]|[ \t])+",
    re.I,
)
_LITERAL_RE = re.compile(
    r"\\d?frac\{\s*-?\d+\s*\}\{\s*\d+\s*\}|-?\d+(?:,\d{2,3})*(?:\.\d+)?(?:\s*/\s*\d+)?"
)


@dataclass
class EquationReport:
    text: str
    checked: int = 0
    fixed: list[str] = field(default_factory=list)
    wrong: list[str] = field(default_factory=list)  # wrong steps we could not rewrite

    @property
    def ok(self) -> bool:
        return not self.wrong


def _normalize(side: str) -> str:
    s = side
    s = re.sub(r"\\[()\[\]]|\$|\\left|\\right", "", s)
    s = re.sub(r"\*\*(?=\s*\d|\s*$)|(?<=\d)\*\*", "", s) if "**" in s and not re.search(r"\d\s*\*\*\s*\d", s) else s
    s = re.sub(rf"\b{_UNITS}(?![a-z])", " ", s, flags=re.I)
    for _ in range(3):
        s = re.sub(r"\\d?frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"√\s*(\d+(?:\.\d+)?|\([^()]*\))", r"sqrt(\1)", s)
    s = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁻]+", lambda m: "^(" + m[0].translate(_SUP) + ")", s)
    s = re.sub(r"\\times|\\cdot|[×✕·]", "*", s)
    s = re.sub(r"\\div|÷", "/", s)
    s = s.replace("−", "-").replace("–", "-")
    s = re.sub(r"(?<=\d)\s+x\s+(?=\d)", "*", s)  # "3 x 4" is a product, not a variable
    s = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", s)  # 1,00,000 / 1,000
    s = re.sub(r"(?<![\d./^])(\d+)\s+(\d+/\d+)(?!\d)", r"(\1+\2)", s)  # 7 1/2 is seven and a half
    s = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1/100)", s)
    s = s.replace("{", "(").replace("}", ")").replace("[", "(").replace("]", ")")
    return s.strip()


def _parse(side: str):
    text = _normalize(side)
    if not text or not re.search(rf"[\d{_VARS}]", text):
        return None
    if text.count("(") != text.count(")"):
        return None
    if re.search(r"[+\-*/^]\s*$|^\s*[*/^]", text):
        return None
    try:
        expr = parse_expr(text, transformations=_TRANSFORMS, evaluate=True)
    except Exception:
        return None
    return expr


def _is_literal(side: str) -> bool:
    if re.search(r"\d\s+\d", side):
        return False  # a mixed number: too many ways to write it back
    core = re.sub(r"\\[()\[\]]|\$|\*\*|\s", "", side)
    core = re.sub(rf"{_UNITS}$", "", core, flags=re.I)
    return bool(core) and bool(_LITERAL_RE.fullmatch(core))


def _has_op(side: str) -> bool:
    n = _normalize(side)
    return bool(re.search(r"[+*/^]|(?<=\S)\s*-|sqrt", n))


def _decimals(side: str) -> int | None:
    m = re.search(r"\d\.(\d+)", side)
    return len(m.group(1)) if m else None


def _format_like(value, claim_side: str) -> str | None:
    """Write the correct value in the same style as the wrong claim."""
    try:
        frac = Fraction(str(sympy.nsimplify(value))) if value.is_rational else None
    except Exception:
        frac = None
    places = _decimals(claim_side)
    if frac is not None:
        if frac.denominator == 1:
            return _group(frac.numerator, claim_side)
        if "frac" in claim_side:
            sign = "-" if frac < 0 else ""
            return f"{sign}\\frac{{{abs(frac.numerator)}}}{{{frac.denominator}}}"
        if "/" in claim_side:
            return f"{frac.numerator}/{frac.denominator}"
        if places is not None:
            return f"{float(frac):.{places}f}"
        return None  # a whole-number claim for a fraction result: don't guess the style
    if places is not None:
        try:
            return f"{float(value):.{places}f}"
        except Exception:
            return None
    return None


def _equal(a, b, claim_side: str) -> bool:
    try:
        diff = sympy.simplify(a - b)
        if diff == 0:
            return True
        places = _decimals(claim_side)
        if places is not None and a.is_number and b.is_number:
            # 22/7 = 3.14, 10/3 = 3.33: a rounded decimal claim is fine.
            return abs(float(a) - float(b)) <= 0.5 * 10 ** (-places) + 1e-12
        return False
    except Exception:
        return True  # can't tell → don't flag


def _replace_literal(side: str, new: str) -> str:
    m = _LITERAL_RE.search(side)
    if not m:
        return side
    return side[: m.start()] + new + side[m.end() :]


def check_equations(text: str) -> EquationReport:
    """Verify (and where safe, correct) every equation in ``text``."""
    report = EquationReport(text=text or "")
    if sympy is None or not text or "=" not in text or not re.search(r"\d", text):
        return report
    from app.services.arithmetic_check import hide_list_dashes

    try:
        report.text = hide_list_dashes(text)
        report = _check(report)
        report.text = report.text.replace("\x00", "-")
        return report
    except Exception as exc:  # never break an answer over a checker bug
        logger.warning("equation_check failed: %s", exc)
        return EquationReport(text=text)


def _check(report: EquationReport) -> EquationReport:
    text = report.text
    edits: list[tuple[int, int, str]] = []
    pending: list[tuple[object, str]] = []  # (equation, source) waiting for "x = value"
    for m in _RUN_RE.finditer(text):
        run = m.group(0)
        if run.count("=") < 1 or not re.search(r"\d", run):
            continue
        before = text[text.rfind("\n", 0, m.start()) + 1 : m.start()].rstrip()
        if run.lstrip()[:1] in "+-−–×÷*/·" and before and before[-1] not in "=(:,;":
            continue  # "29 gaps + 1 = 30": the sum starts before the word, so "+ 1" is not its left side
        # Split on "=" keeping offsets (ignore "==", "<=", ">=").
        if re.search(r"==|[<>]=|=[<>]", run):
            continue
        parts, pos = [], 0
        for piece in run.split("="):
            parts.append((pos, piece))
            pos += len(piece) + 1
        # "Area = 5 cm × 4 cm = 20 cm²": the word before the first "=" is not maths.
        while parts and not parts[0][1].strip():
            parts.pop(0)
        if len(parts) < 2 or any(not p.strip() for _, p in parts):
            continue
        exprs = [_parse(p) for _, p in parts]
        if any(e is None for e in exprs):
            continue
        free = set().union(*(e.free_symbols for e in exprs))
        report.checked += 1
        if not free:
            _check_numeric_chain(m.start(), parts, exprs, edits, report)
            continue
        if _looks_like_identity(parts):
            # (a + b)^2 = a^2 + 2ab + b^2, (x - 3)(x + 2) = x^2 - x - 6: must hold for every value.
            for i in range(len(exprs) - 1):
                if not _equal(exprs[i], exprs[i + 1], ""):
                    report.wrong.append(f"{parts[i][1].strip()} ≠ {parts[i + 1][1].strip()} (not an identity)")
                    break
            continue
        if len(free) != 1:
            continue
        sym = next(iter(free))
        # "x = 4": an answer for the equations that came before it.
        if len(parts) == 2 and exprs[0] == sym and not exprs[1].free_symbols:
            value = exprs[1]
            for eq, src in pending:
                if eq.free_symbols == {sym}:
                    try:
                        holds = sympy.simplify(eq.subs(sym, value)) == 0
                    except Exception:
                        holds = True
                    if not holds:
                        report.wrong.append(f"{sym} = {value} does not satisfy {src.strip()}")
                        break
            pending.clear()
            continue
        for i in range(len(exprs) - 1):
            pending.append((exprs[i] - exprs[i + 1], f"{parts[i][1]}={parts[i + 1][1]}"))
    # A corrected number that the later steps still use ("7 × 8 = 54. 54 + 6 = 60") means
    # the rest of the working is built on the error: fixing one number is not enough.
    for start, end, _new in edits:
        wrong_lit = _LITERAL_RE.search(text[start:end])
        if wrong_lit and re.search(
            rf"(?<![\d.,]){re.escape(wrong_lit.group(0).strip())}(?![\d.,]?\d)", text[end:]
        ):
            report.wrong.append(f"later steps reuse the wrong value {wrong_lit.group(0).strip()}")
            break
    out = text
    for start, end, new in sorted(edits, reverse=True):
        out = out[:start] + new + out[end:]
    report.text = out
    if report.fixed or report.wrong:
        logger.info("equation_check fixed=%s wrong=%s", report.fixed, report.wrong)
    return report


def _check_numeric_chain(base, parts, exprs, edits, report) -> None:
    """a = b = c with numbers only: every side must equal the first side that does maths."""
    first = next((i for i, (_, p) in enumerate(parts) if _has_op(p)), None)
    if first is None:
        return
    target = exprs[first]
    for i, ((off, side), expr) in enumerate(zip(parts, exprs)):
        if i == first or _equal(expr, target, side):
            continue
        if i > first and _is_literal(side):
            new = _format_like(target, side)
            if new is not None:
                start = base + off
                edits.append((start, start + len(side), _keep_space(side, _replace_literal(side, new))))
                report.fixed.append(f"{parts[first][1].strip()} = {new} (was {side.strip()})")
                continue
        report.wrong.append(f"{parts[first][1].strip()} ≠ {side.strip()}")
        return


def _keep_space(old: str, new: str) -> str:
    return new


_BRACKET_POWER_RE = re.compile(r"\)\s*(?:\^|²|³|\()")


def _looks_like_identity(parts) -> bool:
    """An expansion / factorisation statement: a bracket raised to a power or times a bracket."""
    return any(_BRACKET_POWER_RE.search(p) for _, p in parts) and all(
        re.search(rf"[{_VARS}]", p) for _, p in parts
    )


def _group(n: int, claim: str) -> str:
    """1,50,000 (Indian) or 150,000 (international), matching how the claim was written."""
    sign, digits = ("-" if n < 0 else ""), str(abs(n))
    if "," not in claim or len(digits) <= 3:
        return sign + digits
    indian = bool(re.search(r"\d,\d{2},", claim)) or bool(re.search(r"(?<!\d)\d{1,2},\d{2},\d{3}", claim))
    head, tail = digits[:-3], digits[-3:]
    if indian:
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        if head:
            groups.insert(0, head)
        return sign + ",".join(groups + [tail])
    groups = []
    while len(head) > 3:
        groups.insert(0, head[-3:])
        head = head[:-3]
    if head:
        groups.insert(0, head)
    return sign + ",".join(groups + [tail])


def correction_note(report: EquationReport) -> str:
    """Instruction for a regenerate pass when an answer has a wrong step."""
    lines = "\n".join(f"- {w}" for w in report.wrong[:5])
    return (
        "CHECK FAILED — your previous answer had these mathematical errors:\n"
        f"{lines}\n"
        "Work the problem again carefully, step by step, and write the corrected answer. "
        "Every equation you write must be exactly true. Do not mention that there was an error."
    )
