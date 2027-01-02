"""
SymPy-backed math engine for school mathematics (Classes 1–12).

Parses common student questions, computes verified steps, and injects results into
the LLM prompt so explanations use correct arithmetic and algebra.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from sympy import Eq, Rational, integer_nthroot, latex, simplify, solve, sympify, symbols
from sympy.parsing.sympy_parser import (
    convert_xor,
    parse_expr,
    standard_transformations,
    implicit_multiplication_application,
)

# convert_xor: school "x^2" means power, not Python XOR.
_TRANSFORMATIONS = standard_transformations + (implicit_multiplication_application, convert_xor)

_X = symbols("x")
_Y = symbols("y")

_INDIAN_NUM = r"(\d{1,3}(?:,\d{2,3})+|\d+(?:\.\d+)?)"
_DAYS_PER_YEAR = 365


@dataclass
class MathStep:
    label: str
    latex_lines: list[str] = field(default_factory=list)
    note: str = ""


@dataclass
class MathEngineResult:
    solved: bool
    kind: str
    class_band: str
    to_find: str
    given: list[str]
    concept: str
    formula_words: str
    formula_latex: str
    steps: list[MathStep]
    solution_latex: list[str]
    final_answer: str
    quick_check: str

    def to_prompt_block(self) -> str:
        if not self.solved:
            return ""
        lines = [
            "MATH ENGINE (SymPy-verified — mandatory):",
            "Use the exact numbers, formulas, and calculation lines below.",
            "Do NOT recalculate or change any verified value.",
            f"Problem type: {self.kind}",
            f"Class band: {self.class_band}",
            "",
            f"To find: {self.to_find}",
            "Given:",
            *[f"- {g}" for g in self.given],
            f"Concept: {self.concept}",
            "",
            "Formula (both lines required):",
            self.formula_words,
            self.formula_latex,
            "",
            "Solution (use these lines under **Solution**):",
            "Substituting the values:",
            *[line for line in self.solution_latex],
            "",
            f"Final answer (use exactly): {self.final_answer}",
            f"Quick check: {self.quick_check}",
        ]
        for step in self.steps:
            if step.label:
                lines.append(step.label)
            if step.note:
                lines.append(step.note)
            lines.extend(step.latex_lines)
        return "\n".join(lines)

    def to_voice_block(self) -> str:
        """Spoken-lesson variant: the verified answer without LaTeX/markdown layout to read aloud."""
        if not self.solved:
            return ""
        plain = lambda s: re.sub(r"\*\*|\$\$?", "", s or "").strip()  # noqa: E731
        return "\n".join(
            [
                "MATH ENGINE (SymPy-verified — mandatory):",
                f"Task: {plain(self.to_find)}",
                f"Correct final answer: {plain(self.final_answer)}",
                f"Idea to teach: {plain(self.concept)}",
                f"Check: {plain(self.quick_check)}",
                "Say exactly this final answer. Never calculate or say a different result.",
                "Explain the idea in 2–3 short spoken sentences — do not read out long working.",
                "Any number you mention must agree with the final answer above.",
            ]
        )


def _class_band(class_level: str) -> str:
    m = re.search(r"(\d+)", class_level or "")
    if not m:
        return "6-8"
    n = int(m.group(1))
    if n <= 5:
        return "1-5"
    if n <= 8:
        return "6-8"
    if n <= 10:
        return "9-10"
    return "11-12"


_SUPERSCRIPT_DIGITS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")


def _normalize_spoken_math(query: str) -> str:
    """Map spoken operators (STT / typed English) to symbols solvers expect."""
    q = query
    # LLM replies write powers as superscripts: "2⁴" → "2^4".
    q = re.sub(r"[⁰¹²³⁴-⁹]+", lambda m: "^" + m.group().translate(_SUPERSCRIPT_DIGITS), q)
    # "what would 2^4 be" / "what does 7 x 8 equal" → "what is …".
    q = re.sub(
        r"\bwhat\s+(?:would|will|does|do)\s+(.+?)\s+(?:be|equal|make|come\s+to)\b",
        r"what is \1",
        q,
        flags=re.I,
    )
    # Multi-word first so "divided by" isn't left as "divided /".
    q = re.sub(r"\bmultiplied\s+by\b", "*", q, flags=re.I)
    q = re.sub(r"\bdivided\s+by\b", "/", q, flags=re.I)
    q = re.sub(r"\bis\s+equal\s+to\b", "=", q, flags=re.I)
    q = re.sub(r"\bper\s+cent\b", "%", q, flags=re.I)
    q = re.sub(r"\bpercent(?:age)?\b", "%", q, flags=re.I)
    q = re.sub(r"\bequals?\b", "=", q, flags=re.I)
    q = re.sub(r"\bplus\b", "+", q, flags=re.I)
    q = re.sub(r"\bminus\b", "-", q, flags=re.I)
    q = re.sub(r"\btimes\b", "*", q, flags=re.I)
    q = re.sub(r"(?:\braised\s+)?\bto\s+the\s+power\s+(?:of\s+)?", "^", q, flags=re.I)
    q = re.sub(r"\braised\s+to\b", "^", q, flags=re.I)
    # Teaching asks about a pure expression: "what does 2^5 actually mean?", "explain 2^5 slowly",
    # "how do I find 3^4" → "what is 2^5", so the steps the model explains are verified.
    q = re.sub(
        r"\b(?:what\s+does|explain|show\s+me|how\s+(?:do|can|would)\s+(?:i|we|you)\s+"
        r"(?:find|calculate|work\s+out|get))\s+([\d][\d\s^*+\-/×÷().]*?)\s*"
        r"(?:(?:actually|really)\s+)?(?:mean|slowly|step\s+by\s+step|please)?\s*(\?|$)",
        r"what is \1\2",
        q,
        flags=re.I,
    )
    # Indian classroom English: "23 into 47" and "23 x 47" mean multiply.
    q = re.sub(rf"{_INDIAN_NUM}\s+(?:into|x|X)\s+(?={_INDIAN_NUM})", r"\1 * ", q)
    # "square of 549" / "the cube of 12" / "549 square" → the "549 squared" form the solvers parse.
    q = re.sub(rf"\b(?:the\s+)?(square|cube)\s+of\s+{_INDIAN_NUM}", r"\2 \1d", q, flags=re.I)
    q = re.sub(rf"{_INDIAN_NUM}\s+(square|cube)\b(?!\s+roots?)", r"\1 \2d", q, flags=re.I)
    return re.sub(r"\s+", " ", q).strip()


def parse_number(text: str) -> float:
    return float((text or "").replace(",", "").strip())


def format_indian(n: int | float) -> str:
    """Format integers using Indian grouping (e.g. 384400 → 3,84,400)."""
    if isinstance(n, float):
        if n == int(n):
            n = int(n)
        else:
            return f"{n:g}"
    sign = "-" if n < 0 else ""
    n = abs(int(n))
    s = str(n)
    if len(s) <= 3:
        return sign + s
    last3 = s[-3:]
    rest = s[:-3]
    groups: list[str] = []
    while rest:
        groups.append(rest[-2:])
        rest = rest[:-2]
    groups.reverse()
    return sign + ",".join(groups + [last3])


def latex_number(n: int | float) -> str:
    """LaTeX-safe number with Indian-style comma grouping."""
    if isinstance(n, float) and n != int(n):
        return f"{n:g}"
    formatted = format_indian(int(n))
    return formatted.replace(",", "{,}")


def _extract_numbers_with_units(text: str) -> list[tuple[float, str]]:
    found: list[tuple[float, str]] = []
    for m in re.finditer(
        rf"{_INDIAN_NUM}\s*(km|m|cm|mm|years?|days?|hours?|minutes?|%)",
        text,
        re.I,
    ):
        found.append((parse_number(m.group(1)), m.group(2).lower()))
    return found


def _extract_km_from_context(context: str, *, keyword: str = "") -> float | None:
    blob = context or ""
    patterns = [
        rf"{keyword}.*?{_INDIAN_NUM}\s*km",
        rf"distance.*?{_INDIAN_NUM}\s*km",
        rf"{_INDIAN_NUM}\s*km.*?{keyword}",
    ]
    for pat in patterns:
        m = re.search(pat, blob, re.I | re.S)
        if m:
            return parse_number(m.group(1))
    return None


def _try_linear_equation(query: str, class_band: str) -> MathEngineResult | None:
    if not re.search(r"=\s*[\d.]", query):
        return None
    if not re.search(r"[a-zA-Z]", query):
        return None

    eq_part = re.search(r"([^?]*=\s*[\d.]+)", query)
    if not eq_part:
        return None
    expr = eq_part.group(1).strip().rstrip(".")
    expr = re.sub(r"^(?:solve|find)\b\s*[:,-]?\s*(?:for\s+[a-zA-Z]\s*[:,-]?\s*)?", "", expr, flags=re.I).strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("²", "^2").replace("³", "^3")
    expr = re.sub(r"(\d)([a-zA-Z])", r"\1*\2", expr)
    var_char = re.search(r"([a-zA-Z])", expr)
    if not var_char:
        return None
    name = var_char.group(1)
    var = symbols(name, real=True)
    try:
        left, right = expr.split("=", 1)
        lhs = parse_expr(left.strip(), transformations=_TRANSFORMATIONS).subs(symbols(name), var)
        rhs = parse_expr(right.strip(), transformations=_TRANSFORMATIONS).subs(symbols(name), var)
        # real=True: school level — no complex roots (x^2 + 1 = 0 falls through to the tutor).
        solutions = sorted((simplify(s) for s in solve(Eq(lhs, rhs), var)), key=lambda s: float(s))
        if not solutions:
            return None
        degree = (lhs - rhs).as_poly(var).degree() if (lhs - rhs).is_polynomial(var) else 0
    except Exception:
        return None

    sol = " or ".join(f"{var} = {s}" for s in solutions)
    formula_words = f"Solve the equation for {var}"
    formula_latex = f"$$ {left.strip()} = {right.strip()} $$"
    solution = [f"$$ {var} = {latex_number(int(s)) if s.is_integer else latex(s)} $$" for s in solutions]
    return MathEngineResult(
        solved=True,
        kind="linear_equation" if degree <= 1 else "polynomial_equation",
        class_band=class_band,
        to_find=f"Find the value of {var}.",
        given=[expr],
        concept="Use inverse operations to isolate the variable on one side.",
        formula_words=formula_words,
        formula_latex=formula_latex,
        steps=[],
        solution_latex=solution,
        final_answer=f"**{sol}**",
        quick_check=f"Substitute {sol} back into the equation to verify both sides match.",
    )


def _try_percentage(query: str, class_band: str) -> MathEngineResult | None:
    m = re.search(
        rf"(?:what\s+is\s+)?{_INDIAN_NUM}\s*%\s+of\s+{_INDIAN_NUM}",
        query,
        re.I,
    )
    if not m:
        m = re.search(
            rf"find\s+{_INDIAN_NUM}\s*%\s+of\s+{_INDIAN_NUM}",
            query,
            re.I,
        )
    if not m:
        return None
    pct = parse_number(m.group(1))
    base = parse_number(m.group(2))
    result = Rational(pct, 100) * base
    result_f = float(simplify(result))
    formula_words = "Result = (Percentage ÷ 100) × Base"
    formula_latex = r"$$\text{Result} = \frac{\text{Percentage}}{100} \times \text{Base}$$"
    solution = [
        f"$$= \\frac{{{latex_number(pct)}}}{{100}} \\times {latex_number(base)}$$",
        f"$$= {latex_number(result_f)}$$",
    ]
    return MathEngineResult(
        solved=True,
        kind="percentage",
        class_band=class_band,
        to_find=f"Find {format_indian(pct)}% of {format_indian(base)}.",
        given=[f"Percentage = {format_indian(pct)}%", f"Base = {format_indian(base)}"],
        concept="A percentage is a fraction out of 100; multiply the base by the percentage divided by 100.",
        formula_words=formula_words,
        formula_latex=formula_latex,
        steps=[],
        solution_latex=solution,
        final_answer=f"**{format_indian(result_f)}**",
        quick_check=f"Check: {format_indian(result_f)} is less than the base {format_indian(base)} when the percentage is below 100.",
    )


def _try_fraction_simplify(query: str, class_band: str) -> MathEngineResult | None:
    m = re.search(
        r"(?:simplify|reduce|write in lowest terms)\s+(\d+)\s*/\s*(\d+)",
        query,
        re.I,
    )
    if not m:
        m = re.search(r"(\d+)\s*/\s*(\d+)", query)
        if not m or "simplify" not in query.lower():
            return None
    num, den = int(m.group(1)), int(m.group(2))
    if den == 0:
        return None
    frac = Rational(num, den)
    simplified = simplify(frac)
    formula_words = "Simplified fraction = Numerator ÷ HCF ÷ Denominator ÷ HCF"
    formula_latex = r"$$\frac{a}{b} = \frac{a \div \text{HCF}}{b \div \text{HCF}}$$"
    solution = [
        f"$$= \\frac{{{simplified.p}}}{{{simplified.q}}}$$",
    ]
    return MathEngineResult(
        solved=True,
        kind="fraction_simplify",
        class_band=class_band,
        to_find=f"Simplify {num}/{den} to lowest terms.",
        given=[f"Fraction = {num}/{den}"],
        concept="Divide numerator and denominator by their highest common factor (HCF).",
        formula_words=formula_words,
        formula_latex=formula_latex,
        steps=[],
        solution_latex=solution,
        final_answer=f"**{simplified.p}/{simplified.q}**",
        quick_check=f"Multiply {simplified.p}/{simplified.q} back — it equals the original {num}/{den}.",
    )


def _try_arithmetic(query: str, class_band: str) -> MathEngineResult | None:
    m = re.search(
        r"(?:what\s+is|what'?s|calculate|evaluate|find)\s+(.+?)(?:\?|$)", query, re.I
    ) or re.fullmatch(r"\s*(.+?)\s*\??\s*", query)
    if not m:
        return None
    expr_raw = m.group(1).strip()
    if not re.search(r"[\+\-\×\÷*/^]", expr_raw):
        return None
    if re.search(r"[a-zA-Z]", expr_raw):
        return None
    cleaned = (
        expr_raw.replace("×", "*")
        .replace("÷", "/")
        .replace(",", "")
    )
    try:
        value = simplify(sympify(cleaned))
        num = float(value)
    except Exception:
        return None

    formula_words = "Result = evaluate the expression using order of operations (BODMAS)"
    latex_expr = cleaned.replace("*", " \\times ").replace("/", " \\div ")
    formula_latex = f"$$\\text{{Result}} = {latex_expr}$$"
    solution = [f"$$= {latex_number(num)}$$"]
    concept = "Follow BODMAS: brackets, orders, division/multiplication, addition/subtraction."
    steps: list[MathStep] = []
    power = re.fullmatch(r"\s*(\d{1,4})\s*\^\s*(\d{1,2})\s*", cleaned)
    if power:
        base, exp = int(power.group(1)), int(power.group(2))
        # Repeated multiplication shown step by step; "n groups of b" pictures (5 boxes with 2
        # candies) describe b × n, not a power, and taught students 2^5 = 10 (eval 2026-11-23).
        running, lines = base, [str(base)]
        for _ in range(exp - 1):
            running *= base
            lines.append(str(running))
        concept = (
            f"A power means multiplying the SAME number by itself: {base}^{exp} = "
            + " × ".join([str(base)] * exp)
            + f". It is NOT {base} × {exp} = {base * exp}. If you use a picture, use repeated "
            f"multiplying (each step multiplies by {base} again: " + " → ".join(lines[:8])
            + "), never 'groups of' or 'boxes each holding' (that is ordinary multiplication)."
        )
        steps = [MathStep(label="Multiply step by step", latex_lines=[" → ".join(lines[:12])])]
    return MathEngineResult(
        solved=True,
        kind="arithmetic",
        class_band=class_band,
        to_find=f"Evaluate {expr_raw}.",
        given=[f"Expression = {expr_raw}"],
        concept=concept,
        formula_words=formula_words,
        formula_latex=formula_latex,
        steps=steps,
        solution_latex=solution,
        final_answer=f"**{format_indian(num) if num == int(num) else num}**",
        quick_check="Estimate with rounded numbers to see if the result is reasonable.",
    )


def _try_travel_distance_compare(
    query: str, class_band: str, chapter_context: str
) -> MathEngineResult | None:
    if not re.search(r"\bcan (?:you|we|i) reach\b", query, re.I):
        return None
    daily_m = re.search(rf"travel\s+{_INDIAN_NUM}\s*km\s+(?:every\s+)?day", query, re.I)
    if not daily_m:
        daily_m = re.search(rf"{_INDIAN_NUM}\s*km\s+(?:every\s+)?day", query, re.I)
    years_m = re.search(rf"(\d+)\s*years?", query, re.I)
    if not daily_m or not years_m:
        return None

    daily_km = parse_number(daily_m.group(1))
    years = int(years_m.group(1))
    target_km = _extract_km_from_context(chapter_context, keyword="moon")
    if target_km is None:
        target_km = _extract_km_from_context(chapter_context)
    if target_km is None:
        for val, unit in _extract_numbers_with_units(query):
            if unit.startswith("km"):
                target_km = val
                break
    if target_km is None:
        return None

    days = years * _DAYS_PER_YEAR
    total = daily_km * days
    can_reach = total >= target_km
    diff = abs(target_km - total)

    formula_words = "Total Distance = daily distance × number of days"
    formula_latex = r"$$\text{Total Distance} = \text{daily distance} \times \text{number of days}$$"
    solution = [
        f"$$= {years} \\times {_DAYS_PER_YEAR}$$",
        f"$$= {latex_number(days)}$$",
        f"$$= {latex_number(daily_km)} \\times {latex_number(days)}$$",
        f"$$= {latex_number(total)} \\text{{ km}}$$",
    ]
    if can_reach:
        final = f"**Yes**, you can reach — you travel {format_indian(total)} km, which is at least {format_indian(target_km)} km."
        quick = (
            f"Total {format_indian(total)} km ≥ target {format_indian(target_km)} km "
            f"(extra {format_indian(diff)} km)."
        )
    else:
        final = f"**No**, you cannot reach — you travel {format_indian(total)} km, but the distance is {format_indian(target_km)} km."
        quick = (
            f"Total {format_indian(total)} km < target {format_indian(target_km)} km "
            f"(short by {format_indian(diff)} km)."
        )

    return MathEngineResult(
        solved=True,
        kind="travel_distance_comparison",
        class_band=class_band,
        to_find="Check whether the total distance travelled in the given time is enough to reach the target.",
        given=[
            f"Daily travel = {format_indian(daily_km)} km",
            f"Time = {years} years ({_DAYS_PER_YEAR} days per year)",
            f"Target distance = {format_indian(target_km)} km",
        ],
        concept="Multiply daily distance by the total number of days, then compare with the target distance.",
        formula_words=formula_words,
        formula_latex=formula_latex,
        steps=[
            MathStep(
                label="Step 1: Find the number of days.",
                latex_lines=[f"$$= {years} \\times {_DAYS_PER_YEAR}$$", f"$$= {latex_number(days)}$$"],
            ),
            MathStep(
                label="Step 2: Find the total distance.",
                latex_lines=[
                    f"$$= {latex_number(daily_km)} \\times {latex_number(days)}$$",
                    f"$$= {latex_number(total)} \\text{{ km}}$$",
                ],
            ),
            MathStep(
                label="Step 3: Compare with the target distance.",
                note=(
                    f"Target = {format_indian(target_km)} km; "
                    f"Travelled = {format_indian(total)} km."
                ),
            ),
        ],
        solution_latex=solution,
        final_answer=final,
        quick_check=quick,
    )


def _try_word_problem_linear(query: str, class_band: str) -> MathEngineResult | None:
    """Parse 'a number when added to 7 gives 51' style word problems."""
    m = re.search(
        r"number\s+when\s+added\s+to\s+(\d+)\s+gives\s+(\d+)",
        query,
        re.I,
    )
    if not m:
        m = re.search(r"when\s+added\s+to\s+(\d+)\s+(?:gives|is)\s+(\d+)", query, re.I)
    if not m:
        return None
    addend, result = int(m.group(1)), int(m.group(2))
    x_val = result - addend
    eq = f"x + {addend} = {result}"
    return MathEngineResult(
        solved=True,
        kind="linear_word_problem",
        class_band=class_band,
        to_find="Find the unknown number.",
        given=[eq, f"The number when added to {addend} gives {result}."],
        concept="Translate words into an equation, then isolate x.",
        formula_words="Unknown number + added amount = result",
        formula_latex=f"$$x + {addend} = {result}$$",
        steps=[],
        solution_latex=[
            f"$$x = {result} - {addend}$$",
            f"$$x = {x_val}$$",
        ],
        final_answer=f"**x = {x_val}**",
        quick_check=f"Check: {x_val} + {addend} = {result}.",
    )


def _extract_number_list(query: str) -> list[float]:
    nums = [parse_number(x) for x in re.findall(r"\b(\d+(?:\.\d+)?)\b", query)]
    return nums


_STATS_ASK_RE = re.compile(
    r"\b(?:median|mode)\b"
    r"|\b(?:mean|average)\s+(?:of|value|marks?|score|height|weight|age)\b"
    r"|\b(?:the|find|calculate|compute|get|what\s+is\s+the|arithmetic)\s+(?:mean|average)\b",
    re.I,
)


def _try_statistics(query: str, class_band: str) -> MathEngineResult | None:
    # "what does 2 to the power 5 actually mean?" — "mean" as a verb is not statistics.
    if not _STATS_ASK_RE.search(query):
        return None
    # "class 0-10 10-20, freq 5 8": a table, not a list. Averaging every number in it gave 12.2 for 16.
    if re.search(r"\bfreq|\bclass(?:es)?\b|\binterval|\d\s*(?:[-–]|to)\s*\d|\bfirst\s+\d+|\bf\s*[:=]", query, re.I):
        return None
    nums = _extract_number_list(query)
    if len(nums) < 2:
        return None
    sorted_nums = sorted(nums)
    n = len(sorted_nums)
    mean_v = sum(sorted_nums) / n
    mid = n // 2
    if n % 2:
        median_v = sorted_nums[mid]
    else:
        median_v = (sorted_nums[mid - 1] + sorted_nums[mid]) / 2
    from collections import Counter

    counts = Counter(sorted_nums)
    max_freq = max(counts.values())
    modes = [k for k, v in counts.items() if v == max_freq]
    mode_str = ", ".join(format_indian(m) if m == int(m) else str(m) for m in modes)
    data_str = ", ".join(format_indian(x) if x == int(x) else str(x) for x in nums)
    return MathEngineResult(
        solved=True,
        kind="statistics",
        class_band=class_band,
        to_find="Find the mean, median and mode of the data set.",
        given=[f"Data: {data_str}"],
        concept="Mean is the average; median is the middle value; mode is the most frequent value.",
        formula_words="Mean = Sum ÷ Count; Median = middle value; Mode = most frequent",
        formula_latex=r"$$\text{Mean} = \frac{\sum x}{n}$$",
        steps=[],
        solution_latex=[
            f"$$\\text{{Mean}} = \\frac{{{data_str.replace(', ', '+')}}}{{{n}}} = {mean_v:g}$$",
            f"$$\\text{{Median}} = {median_v:g}$$",
            f"$$\\text{{Mode}} = {mode_str}$$",
        ],
        final_answer=f"**Mean = {mean_v:g}, Median = {median_v:g}, Mode = {mode_str}**",
        quick_check="Reorder the data — the median should still be in the middle.",
    )


def _try_powers_and_roots(query: str, class_band: str) -> MathEngineResult | None:
    """Square/cube, nth roots, and perfect-power checks (Class 8 Square and Cube)."""
    ql = query.lower()

    # Cube root — "cure root" is a common STT/typo for "cube root"
    m = re.search(
        rf"(?:cube|cubic|cure)\s+roots?\s+of\s+{_INDIAN_NUM}",
        query,
        re.I,
    )
    if not m:
        m = re.search(rf"(?:cuberoot|∛)\s*(?:of\s+)?{_INDIAN_NUM}", query, re.I)
    if m:
        n = int(parse_number(m.group(1)))
        root, exact = integer_nthroot(abs(n), 3)
        if n < 0:
            root = -root
        kind = "cube_root"
        to_find = f"Find the cube root of {format_indian(n)}."
        formula_words = "Cube root = the number which multiplied by itself 3 times gives n"
        formula_latex = r"$$\sqrt[3]{n} = a \quad\text{when}\quad a \times a \times a = n$$"
        solution = [
            f"$$\\sqrt[3]{{{latex_number(n)}}}$$",
            f"$$= {latex_number(root)}$$",
            f"$$\\text{{Check: }} {latex_number(root)} \\times {latex_number(root)} \\times {latex_number(root)} = {latex_number(root ** 3)}$$",
        ]
        if exact:
            final = f"**{format_indian(root)}**"
            quick = f"Check: {format_indian(root)}³ = {format_indian(n)}."
        else:
            final = f"**{format_indian(n)} is not a perfect cube.** Nearest integer cube root is {format_indian(root)}."
            quick = f"{format_indian(root)}³ = {format_indian(root ** 3)}, which is not {format_indian(n)}."
        return MathEngineResult(
            solved=True,
            kind=kind,
            class_band=class_band,
            to_find=to_find,
            given=[f"Number = {format_indian(n)}"],
            concept="The cube root of n is a number a such that a × a × a = n.",
            formula_words=formula_words,
            formula_latex=formula_latex,
            steps=[],
            solution_latex=solution,
            final_answer=final,
            quick_check=quick,
        )

    m = re.search(rf"(?:square\s+roots?|sqrt|√)\s*(?:of\s+)?{_INDIAN_NUM}", query, re.I)
    if m:
        n = int(parse_number(m.group(1)))
        if n < 0:
            return None
        root, exact = integer_nthroot(n, 2)
        solution = [
            f"$$\\sqrt{{{latex_number(n)}}}$$",
            f"$$= {latex_number(root)}$$",
            f"$$\\text{{Check: }} {latex_number(root)} \\times {latex_number(root)} = {latex_number(root ** 2)}$$",
        ]
        if exact:
            final = f"**{format_indian(root)}**"
            quick = f"Check: {format_indian(root)}² = {format_indian(n)}."
        else:
            final = f"**{format_indian(n)} is not a perfect square.** Nearest integer square root is {format_indian(root)}."
            quick = f"{format_indian(root)}² = {format_indian(root ** 2)}, which is not {format_indian(n)}."
        return MathEngineResult(
            solved=True,
            kind="square_root",
            class_band=class_band,
            to_find=f"Find the square root of {format_indian(n)}.",
            given=[f"Number = {format_indian(n)}"],
            concept="The square root of n is a number a such that a × a = n.",
            formula_words="Square root = the number which multiplied by itself gives n",
            formula_latex=r"$$\sqrt{n} = a \quad\text{when}\quad a \times a = n$$",
            steps=[],
            solution_latex=solution,
            final_answer=final,
            quick_check=quick,
        )

    m = re.search(rf"(?:is\s+)?{_INDIAN_NUM}\s+(?:a\s+)?perfect\s+(square|cube)", query, re.I)
    if m:
        n = int(parse_number(m.group(1)))
        kind_word = m.group(2).lower()
        power = 3 if kind_word == "cube" else 2
        root, exact = integer_nthroot(abs(n), power)
        if n < 0 and power == 2:
            exact = False
        if n < 0 and power == 3:
            root = -root
        check_val = root ** power
        if exact:
            final = f"**Yes**, {format_indian(n)} is a perfect {kind_word} because {format_indian(root)}^{power} = {format_indian(n)}."
        else:
            final = f"**No**, {format_indian(n)} is not a perfect {kind_word}."
        return MathEngineResult(
            solved=True,
            kind=f"perfect_{kind_word}",
            class_band=class_band,
            to_find=f"Check whether {format_indian(n)} is a perfect {kind_word}.",
            given=[f"Number = {format_indian(n)}"],
            concept=f"A perfect {kind_word} equals some integer raised to the power {power}.",
            formula_words=f"n is a perfect {kind_word} if n = a^{power} for an integer a",
            formula_latex=f"$$n = a^{power}$$",
            steps=[],
            solution_latex=[
                f"$$\\sqrt[{power}]{{{latex_number(n)}}} = {latex_number(root)}$$"
                if power == 3
                else f"$$\\sqrt{{{latex_number(n)}}} = {latex_number(root)}$$",
                f"$${latex_number(root)}^{power} = {latex_number(check_val)}$$",
            ],
            final_answer=final,
            quick_check=f"{format_indian(root)}^{power} = {format_indian(check_val)}.",
        )

    # "2^5 × 3^2" or "3^2 + 4" is a bigger expression — the general arithmetic solver owns it.
    if len(re.findall(r"\^|²|³|squared|cubed", ql)) > 1 or re.search(
        r"(?:\^\s*\d+|[²³]|squared|cubed)\s*[-+*/×÷]|[-+*/×÷]\s*\d+\s*(?:\^|[²³]|squared|cubed)", ql
    ):
        return None
    m = re.search(rf"(?:what\s+is\s+|find\s+|calculate\s+)?{_INDIAN_NUM}\s*(?:cubed|\^3|³)", query, re.I)
    if m and re.search(r"cubed|\^3|³", ql):
        a = int(parse_number(m.group(1)))
        val = a ** 3
        return MathEngineResult(
            solved=True,
            kind="cube_power",
            class_band=class_band,
            to_find=f"Find {format_indian(a)} cubed.",
            given=[f"Number = {format_indian(a)}"],
            concept="A cube of a number is the number multiplied by itself 3 times.",
            formula_words="n³ = n × n × n",
            formula_latex=r"$$n^3 = n \times n \times n$$",
            steps=[],
            solution_latex=[
                f"$${latex_number(a)}^3 = {latex_number(a)} \\times {latex_number(a)} \\times {latex_number(a)}$$",
                f"$$= {latex_number(val)}$$",
            ],
            final_answer=f"**{format_indian(val)}**",
            quick_check=f"Cube root of {format_indian(val)} should be {format_indian(a)}.",
        )

    m = re.search(rf"(?:what\s+is\s+|find\s+|calculate\s+)?{_INDIAN_NUM}\s*(?:squared|\^2|²)", query, re.I)
    if m and re.search(r"squared|\^2|²", ql):
        a = int(parse_number(m.group(1)))
        val = a ** 2
        return MathEngineResult(
            solved=True,
            kind="square_power",
            class_band=class_band,
            to_find=f"Find {format_indian(a)} squared.",
            given=[f"Number = {format_indian(a)}"],
            concept="A square of a number is the number multiplied by itself.",
            formula_words="n² = n × n",
            formula_latex=r"$$n^2 = n \times n$$",
            steps=[],
            solution_latex=[
                f"$${latex_number(a)}^2 = {latex_number(a)} \\times {latex_number(a)}$$",
                f"$$= {latex_number(val)}$$",
            ],
            final_answer=f"**{format_indian(val)}**",
            quick_check=f"Square root of {format_indian(val)} should be {format_indian(a)}.",
        )
    return None


def _try_mensuration(query: str, class_band: str) -> MathEngineResult | None:
    ql = query.lower()
    nums = _extract_number_list(query)
    if re.search(r"\bcylinder\b", ql) and len(nums) >= 2:
        r, h = nums[0], nums[1]
        vol = 3.141592653589793 * r * r * h
        return MathEngineResult(
            solved=True,
            kind="cylinder_volume",
            class_band=class_band,
            to_find="Find the volume of the cylinder.",
            given=[f"Radius r = {format_indian(r)} cm", f"Height h = {format_indian(h)} cm"],
            concept="Volume of a cylinder = πr²h.",
            formula_words="Volume = π × r² × h",
            formula_latex=r"$$V = \pi r^2 h$$",
            steps=[],
            solution_latex=[
                f"$$V = \\pi \\times {latex_number(r)}^2 \\times {latex_number(h)}$$",
                f"$$V = {vol:.2f}\\text{{ cm}}^3$$",
            ],
            final_answer=f"**V = {vol:.2f} cm³**",
            quick_check="Volume should increase if you increase radius or height.",
        )
    if re.search(r"\bcube\b", ql) and nums and not re.search(r"\broot\b", ql):
        s = nums[0]
        sa = 6 * s * s
        vol = s ** 3
        return MathEngineResult(
            solved=True,
            kind="cube_mensuration",
            class_band=class_band,
            to_find="Find the surface area and volume of the cube.",
            given=[f"Side s = {format_indian(s)} cm"],
            concept="A cube has 6 equal square faces.",
            formula_words="SA = 6s²; Volume = s³",
            formula_latex=r"$$SA = 6s^2,\quad V = s^3$$",
            steps=[],
            solution_latex=[
                f"$$SA = 6 \\times {latex_number(s)}^2 = {latex_number(sa)}\\text{{ cm}}^2$$",
                f"$$V = {latex_number(s)}^3 = {latex_number(vol)}\\text{{ cm}}^3$$",
            ],
            final_answer=f"**SA = {format_indian(sa)} cm², V = {format_indian(vol)} cm³**",
            quick_check="Each face of the cube has area s².",
        )
    if re.search(r"\bcircle\b", ql) and re.search(r"\b(area|radius|circumference)\b", ql) and nums:
        r = nums[0]
        area = 3.141592653589793 * r * r
        circ = 2 * 3.141592653589793 * r
        return MathEngineResult(
            solved=True,
            kind="circle_mensuration",
            class_band=class_band,
            to_find="Find the area and circumference of the circle.",
            given=[f"Radius r = {format_indian(r)} cm"],
            concept="Circle formulas use π.",
            formula_words="Area = πr²; Circumference = 2πr",
            formula_latex=r"$$A = \pi r^2,\quad C = 2\pi r$$",
            steps=[],
            solution_latex=[
                f"$$A = \\pi \\times {latex_number(r)}^2 = {area:.2f}\\text{{ cm}}^2$$",
                f"$$C = 2\\pi \\times {latex_number(r)} = {circ:.2f}\\text{{ cm}}$$",
            ],
            final_answer=f"**A = {area:.2f} cm², C = {circ:.2f} cm**",
            quick_check="Diameter = 2r — circumference is about 3.14 times the diameter.",
        )
    if re.search(r"\barea\b", ql) and re.search(r"\b(triangle|parallelogram)\b", ql) and len(nums) >= 2:
        base, height = nums[0], nums[1]
        if "triangle" in ql:
            area = 0.5 * base * height
            shape = "triangle"
            formula = "Area = ½ × base × height"
            latex = r"$$A = \frac{1}{2} \times b \times h$$"
        else:
            area = base * height
            shape = "parallelogram"
            formula = "Area = base × height"
            latex = r"$$A = b \times h$$"
        return MathEngineResult(
            solved=True,
            kind=f"{shape}_area",
            class_band=class_band,
            to_find=f"Find the area of the {shape}.",
            given=[f"Base = {format_indian(base)} cm", f"Height = {format_indian(height)} cm"],
            concept=f"Use the standard area formula for a {shape}.",
            formula_words=formula,
            formula_latex=latex,
            steps=[],
            solution_latex=[f"$$A = {area:g}\\text{{ cm}}^2$$"],
            final_answer=f"**A = {area:g} cm²**",
            quick_check="Area uses base and perpendicular height.",
        )
    return None


def _try_triangle_angle(query: str, class_band: str) -> MathEngineResult | None:
    angles = [int(x) for x in re.findall(r"angle\s+[a-z]\s*=\s*(\d+)", query, re.I)]
    if len(angles) < 2:
        angles = [int(x) for x in re.findall(r"(\d+)\s*(?:°|degrees?)", query, re.I)]
    if len(angles) < 2 or not re.search(r"\btriangle\b", query, re.I):
        return None
    third = 180 - sum(angles[:2])
    if third <= 0 or third >= 180:
        return None
    return MathEngineResult(
        solved=True,
        kind="triangle_angle_sum",
        class_band=class_band,
        to_find="Find the third angle of the triangle.",
        given=[f"Two angles = {angles[0]}° and {angles[1]}°"],
        concept="The sum of interior angles in a triangle is 180°.",
        formula_words="Angle C = 180° − Angle A − Angle B",
        formula_latex=r"$$\angle A + \angle B + \angle C = 180°$$",
        steps=[],
        solution_latex=[
            f"$$\\angle C = 180 - {angles[0]} - {angles[1]} = {third}$$",
        ],
        final_answer=f"**{third}°**",
        quick_check=f"Check: {angles[0]} + {angles[1]} + {third} = 180.",
    )


def _try_probability_simple(query: str, class_band: str) -> MathEngineResult | None:
    if not re.search(r"\bprobability\b", query, re.I):
        return None
    if re.search(r"\b(head|coin|toss)\b", query, re.I):
        return MathEngineResult(
            solved=True,
            kind="probability_coin",
            class_band=class_band,
            to_find="Find the probability of getting a head.",
            given=["Fair coin — 2 equally likely outcomes"],
            concept="Probability = favourable outcomes ÷ total outcomes.",
            formula_words="P(event) = favourable / total",
            formula_latex=r"$$P = \frac{\text{favourable}}{\text{total}}$$",
            steps=[],
            solution_latex=["$$P(\\text{head}) = \\frac{1}{2}$$"],
            final_answer="**P(head) = 1/2**",
            quick_check="Head and tail are equally likely on a fair coin.",
        )
    if re.search(r"\b(die|dice|even)\b", query, re.I):
        fav = 3
        total = 6
        return MathEngineResult(
            solved=True,
            kind="probability_dice",
            class_band=class_band,
            to_find="Find the probability of getting an even number on a fair die.",
            given=["Die faces: 1, 2, 3, 4, 5, 6", "Even numbers: 2, 4, 6"],
            concept="Count favourable outcomes and divide by total outcomes.",
            formula_words="P(even) = favourable outcomes ÷ 6",
            formula_latex=r"$$P = \frac{\text{favourable}}{6}$$",
            steps=[],
            solution_latex=[f"$$P(\\text{{even}}) = \\frac{{{fav}}}{{{total}}} = \\frac{{1}}{{2}}$$"],
            final_answer="**P(even) = 1/2**",
            quick_check="There are 3 even numbers out of 6 equally likely faces.",
        )
    return None


def _try_rate_total(query: str, class_band: str) -> MathEngineResult | None:
    """Rate × time problems without reach comparison (e.g. buses, total people)."""
    if re.search(r"\bcan (?:you|we|i) reach\b", query, re.I):
        return None
    daily_m = re.search(rf"({_INDIAN_NUM})\s*(?:people|students|items|buses)?\s*(?:per|every|each)\s*(?:day|hour)", query, re.I)
    time_m = re.search(rf"(\d+)\s*(years?|days?|hours?)", query, re.I)
    total_m = re.search(rf"(?:total|how many)\s+.*?{_INDIAN_NUM}", query, re.I)
    if not daily_m:
        daily_m = re.search(rf"({_INDIAN_NUM})\s*(?:per|every|each)\s*(?:day|hour)", query, re.I)
    if not daily_m or not time_m:
        return None
    if not re.search(r"\b(how many|total|find|calculate)\b", query, re.I):
        return None

    rate = parse_number(daily_m.group(1))
    units = int(time_m.group(1))
    time_unit = time_m.group(2).lower()
    multiplier = units
    time_label = f"{units} {time_unit}"
    if time_unit.startswith("year"):
        multiplier = units * _DAYS_PER_YEAR
        time_label = f"{units} years × {_DAYS_PER_YEAR} days"

    total = rate * multiplier
    formula_words = "Total = rate per day × number of days"
    formula_latex = r"$$\text{Total} = \text{rate per day} \times \text{number of days}$$"
    solution = [
        f"$$= {latex_number(rate)} \\times {latex_number(multiplier)}$$",
        f"$$= {latex_number(total)}$$",
    ]
    return MathEngineResult(
        solved=True,
        kind="rate_multiplication",
        class_band=class_band,
        to_find="Find the total amount over the given time period.",
        given=[f"Rate = {format_indian(rate)} per day", f"Time = {time_label}"],
        concept="When a fixed amount repeats each day, multiply the daily amount by the number of days.",
        formula_words=formula_words,
        formula_latex=formula_latex,
        steps=[],
        solution_latex=solution,
        final_answer=f"**{format_indian(total)}**",
        quick_check="Divide the total by the number of days — you should get the daily rate back.",
    )


_POW = r"(\d+)\s*\^\s*\(?\s*(-?\d+)\s*\)?"


def _try_exponent_laws(query: str, class_band: str) -> MathEngineResult | None:
    """a^m × a^n, a^m ÷ a^n, (a^m)^n — Class 8 Exponents and Powers. Same base only."""
    q = query.replace("×", "*").replace("÷", "/").replace("·", "*")
    m = re.search(rf"\(\s*{_POW}\s*\)\s*\^\s*(-?\d+)", q)
    if m:
        a, p, n = int(m.group(1)), int(m.group(2)), int(m.group(3))
        exp, rule, line = p * n, "(a^m)^n = a^(m × n)", f"({a}^{{{p}}})^{{{n}}} = {a}^{{{p} \\times {n}}}"
    else:
        m = re.search(rf"{_POW}\s*([*/x]|times|divided\s+by)\s*{_POW}", q, re.I)
        if not m or m.group(1) != m.group(4):
            return None
        a, p, op, n = int(m.group(1)), int(m.group(2)), m.group(3).lower(), int(m.group(5))
        if op in ("*", "x", "times"):
            exp, rule, line = p + n, "a^m × a^n = a^(m + n)", f"{a}^{{{p}}} \\times {a}^{{{n}}} = {a}^{{{p} + {n}}}"
        else:
            exp, rule, line = p - n, "a^m ÷ a^n = a^(m − n)", f"{a}^{{{p}}} \\div {a}^{{{n}}} = {a}^{{{p} - {n}}}"
    if a == 0 or abs(exp) > 40:
        return None
    value = Rational(a) ** exp
    shown = format_indian(int(value)) if value.q == 1 else f"1/{format_indian(int(1 / value))}"
    return MathEngineResult(
        solved=True,
        kind="exponent_laws",
        class_band=class_band,
        to_find=f"Simplify and write as a power of {a}.",
        given=[f"Base = {a}"],
        concept="When the base is the same, multiply → add the exponents; divide → subtract; power of a power → multiply.",
        formula_words=rule,
        formula_latex=f"$${line}$$",
        steps=[],
        solution_latex=[f"$${line} = {a}^{{{exp}}}$$", f"$$= {latex_number(value) if value.q == 1 else shown}$$"],
        final_answer=f"**{a}^{exp}**",
        quick_check=f"{a}^{exp} = {shown}.",
    )


_SOLVERS: list[Callable[..., MathEngineResult | None]] = [
    _try_travel_distance_compare,
    _try_word_problem_linear,
    _try_linear_equation,
    _try_statistics,
    _try_exponent_laws,
    _try_powers_and_roots,
    _try_mensuration,
    _try_triangle_angle,
    _try_probability_simple,
    _try_percentage,
    _try_fraction_simplify,
    _try_arithmetic,
    _try_rate_total,
]


def try_solve(
    query: str,
    *,
    class_level: str = "",
    chapter_context: str = "",
) -> MathEngineResult | None:
    """
    Attempt to solve a school math question with SymPy.
    Returns None when the question is not recognised or not computable.
    """
    q = _normalize_spoken_math((query or "").strip())
    if not q:
        return None
    band = _class_band(class_level)
    for solver in _SOLVERS:
        try:
            if solver is _try_travel_distance_compare:
                result = solver(q, band, chapter_context)
            else:
                result = solver(q, band)
        except Exception:
            result = None
        if result and result.solved:
            return result
    return None
