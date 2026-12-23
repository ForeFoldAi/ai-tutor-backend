"""Make the tutor's words and the picture agree.

Three checks, all done by code:

1. Arithmetic: every worked line in the tutor's text ("0.3 × 0.4 = 0.12", "455 = 42 × 10 + 35")
   is worked out again. A wrong final result is corrected in place; anything that cannot be fixed
   safely is reported, and the step loses its picture.
2. Identity: the scene must show what the step talks about: the molecule, element, solid, kind of
   construction, eye defect, ... must be named in the step (by symbol, name or usual synonym).
3. Roles and results: a number the text puts next to a role word ("radius 7 cm", "HCF is 6",
   "has 29 days") must be the scene's value for that role. Inputs that disagree mean the picture
   was drawn for other numbers (dropped); a result that disagrees while the inputs agree means the
   text is wrong, and a plainly stated result ("the volume is 120") is corrected.

Every template has a SPEC here, and a test fails if one is missing.
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Callable

F = Fraction
_SUBS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
_SUPS = {"²": 2, "³": 3}


# --- Text helpers ----------------------------------------------------------------------------------


def norm(text: str) -> str:
    """Lower case, ordinary digits for subscripts, ordinary minus, no thousands commas."""
    t = (text or "").translate(_SUBS).replace("−", "-").replace("–", "-")
    t = re.sub(r"(?<=\d),(?=\d{2,3}\b)", "", t)
    t = re.sub(r"(?<=\d),(?=\d{2,3},)", "", t)
    return t.lower()


def _has(text_n: str, phrase: str, raw: str = "") -> bool:
    if phrase.startswith("="):  # case matters: Tt is not TT
        return re.search(r"(?<![A-Za-z])" + re.escape(phrase[1:]) + r"(?![A-Za-z])", raw) is not None
    p = norm(phrase).strip()
    if re.fullmatch(r"(?:[a-z]{1,2}\d*)+(?:\(oh\)\d)?", p) and re.search(r"\d", p):  # a formula: 4H2 still names H2
        return re.search(r"(?<![a-z])" + re.escape(p) + r"(?![a-z0-9])", text_n) is not None
    if not p:
        return False
    if re.fullmatch(r"[\w\s'-]+", p):
        end = r"(?![a-z])" if len(p) <= 3 else ""  # short words whole ("si" is not "side"); longer ones as stems
        return re.search(r"(?<![a-z0-9])" + re.escape(p) + end, text_n) is not None
    return p in text_n or p.replace(" ", "") in text_n.replace(" ", "")


_NUM_RE = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?:/\d+)?(?![\d])")


def _num(tok: str) -> Fraction | None:
    try:
        return F(tok.replace("−", "-"))
    except (ValueError, ZeroDivisionError):
        return None


def _decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok and "/" not in tok else 0


def accepted(value: Any) -> list[Fraction]:
    """Numbers that count as 'the' value: 16/5 (≈ 3.2) -> {16/5, 3.2}; 10√3 ≈ 17.32 -> {17.32}."""
    if isinstance(value, bool) or value is None:
        return []
    if isinstance(value, (int, float, Fraction)):
        return [F(value).limit_denominator(10**9)]
    s = str(value).replace("₹", "").replace(",", "")
    if "√" in s:
        s = s.split("≈", 1)[1] if "≈" in s else ""
    return [q for q in (_num(t) for t in _NUM_RE.findall(norm(s))) if q is not None]


def same(stated: str, value: Any) -> bool:
    q = _num(stated)
    if q is None:
        return True
    tol = F(1, 2) / 10 ** _decimals(stated) if "." in stated else F(0)
    for v in accepted(value):
        if abs(q - v) <= tol + F(1, 10**9):
            return True
        if "/" in stated and abs(float(q) - float(v)) < 1e-9:
            return True
    return not accepted(value)


# --- 1. Arithmetic ------------------------------------------------------------------------------

_EXPR_CH = set("0123456789.+-*/×÷()²³√^π ·₹°")


class _Parser:
    def __init__(self, s: str, pi):
        self.toks = re.findall(r"\d+(?:\.\d+)?|[+\-*/×÷()²³√^π·]", s)
        self.i = 0
        self.pi = pi

    def peek(self):
        return self.toks[self.i] if self.i < len(self.toks) else None

    def take(self):
        t = self.peek()
        self.i += 1
        return t

    def parse(self):
        v = self.expr()
        if self.peek() is not None:
            raise ValueError("trailing")
        return v

    def expr(self):
        v = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            w = self.term()
            v = v + w if op == "+" else v - w
        return v

    def term(self):
        v = self.power()
        while True:
            t = self.peek()
            if t in ("*", "×", "·"):
                self.take()
                v = v * self.power()
            elif t in ("/", "÷"):
                self.take()
                d = self.power()
                if d == 0:
                    raise ValueError("divide by 0")
                v = v / d
            elif t is not None and (t in ("(", "π", "√")):
                v = v * self.power()  # 2π, 3(4 + 1), 2√3
            else:
                return v

    def power(self):
        v = self.unary()
        while self.peek() in ("²", "³", "^"):
            t = self.take()
            if t == "^":
                e = self.unary()
                if not isinstance(e, Fraction) or e.denominator != 1 or abs(e) > 12:
                    raise ValueError("power")
                v = v ** int(e)
            else:
                v = v ** _SUPS[t]
        return v

    def unary(self):
        t = self.peek()
        if t == "-":
            self.take()
            return -self.unary()
        if t == "√":
            self.take()
            x = self.atom_with_power()
            if x < 0:
                raise ValueError("sqrt")
            r = math.isqrt(x.numerator) if isinstance(x, Fraction) else None
            if isinstance(x, Fraction) and r is not None and r * r == x.numerator and math.isqrt(x.denominator) ** 2 == x.denominator:
                return F(r, math.isqrt(x.denominator))
            return math.sqrt(float(x))
        return self.atom()

    def atom_with_power(self):
        v = self.atom()
        while self.peek() in ("²", "³"):
            v = v ** _SUPS[self.take()]
        return v

    def atom(self):
        t = self.take()
        if t is None:
            raise ValueError("end")
        if t == "(":
            v = self.expr()
            if self.take() != ")":
                raise ValueError("bracket")
            return v
        if t == "π":
            return self.pi
        if re.fullmatch(r"\d+(?:\.\d+)?", t):
            return F(t)
        raise ValueError(f"token {t}")


def _evals(expr: str) -> list[float] | None:
    s = expr.replace("₹", "").replace("°", "").replace("−", "-").strip()
    out = []
    for pi in ((F(22, 7), F(314, 100), math.pi) if "π" in s else (None,)):
        try:
            v = _Parser(s, pi).parse()
        except (ValueError, OverflowError, ZeroDivisionError, TypeError):
            return None
        out.append(v)
    return out


def _is_bare(expr: str) -> bool:
    return re.fullmatch(r"\s*[₹]?-?\d+(?:\.\d+|/\d+)?\s*°?\s*", expr.replace("−", "-")) is not None


def _tol(stated: str) -> float:
    """How far a stated result may be from the exact one: half its last decimal place (none for 7 or 2/5)."""
    tok = stated.strip().lstrip("₹").rstrip("°").strip()
    return (0.5 * 10 ** -_decimals(tok) if "." in tok else 0.0) + 1e-9


def _has_op(expr: str) -> bool:
    return re.search(r"[+×÷*/²³√^π]|(?<=\d)\s*-\s*(?=\d)|\(", expr.replace("−", "-")) is not None


@dataclass
class ArithIssue:
    expr: str
    stated: str
    correct: str
    start: int  # where the stated result is in the text
    end: int
    fixable: bool


def _fmt(v, decimals: int, approx: bool, as_fraction: bool = False) -> tuple[str, bool]:
    """Write a corrected result the way the line wrote its own: exact if it ends, else rounded."""
    if as_fraction and isinstance(v, Fraction):
        return (f"{v.numerator}/{v.denominator}" if v.denominator != 1 else str(v.numerator)), False
    if isinstance(v, Fraction):
        d, k = v.denominator, 0
        while d % 2 == 0 or d % 5 == 0:
            d //= 2 if d % 2 == 0 else 5
        if d == 1:
            while (v * 10**k).denominator != 1 and k < 6:
                k += 1
            if k <= max(decimals, 2):
                s = f"{float(v):.{k}f}" if k else str(v.numerator)
                return s, False
    places = max(decimals, 2)
    return f"{float(v):.{places}f}".rstrip("0").rstrip("."), True


def _clean_num_text(text: str) -> str:
    """Join thousands commas and 'x' used as times, keeping every character position."""
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", " ", text)  # same length, so positions still line up
    t = re.sub(r"(?<=\d)(\s*)[xX](\s*)(?=\d)", lambda m: m.group(1) + "×" + m.group(2), t)
    # "5 cm × 4 cm = 20 cm²": blank out units (same length) so only the numbers are worked out
    t = re.sub(r"(?<=\d)\s?(?:cm|mm|km|m|kg|g|mg|ml|l|s|min|h|hr|hrs|N|J|W|V|A|Ω|°C|°F|m/s|km/h|cm/s)(?:²|³)?(?![A-Za-z/])",
               lambda m: " " * len(m.group(0)), t)
    return t


def arith_issues(text: str) -> list[ArithIssue]:
    if not text or "=" not in text and "≈" not in text:
        return []
    t = _clean_num_text(text)
    parts = re.split(r"(=|≈)", t)
    # Each element: (expression text, start index of expression, end index)
    exprs: list[tuple[str, int, int]] = []
    pos = 0
    chunks = []
    for p in parts:
        chunks.append((p, pos))
        pos += len(p)
    issues: list[ArithIssue] = []
    # Walk relations: chunk[i] (text) rel chunk[i+1] (=|≈) chunk[i+2] (text)
    for i in range(0, len(chunks) - 2, 2):
        left_txt, lpos = chunks[i]
        rel = chunks[i + 1][0]
        right_txt, rpos = chunks[i + 2]
        j = len(left_txt)
        while j > 0 and left_txt[j - 1] in _EXPR_CH:
            j -= 1
        left = left_txt[j:]
        k = 0
        while k < len(right_txt) and right_txt[k] in _EXPR_CH:
            k += 1
        right = right_txt[:k]
        # a sentence-ending full stop is not a decimal point
        right = re.sub(r"\.\s*$", "", right)
        # A full stop ends the sum: "2-5 = -2. -2 is ..." is not "-2. -2".
        if (end := re.search(r"\.\s", right)):
            right = right[:end.start()]
            k = end.start()
        left = re.split(r"\.\s", left)[-1].lstrip(". ")
        if right_txt[k:k + 1] in set("⁻⁰¹⁴⁵⁶⁷⁸⁹ⁿ"):
            continue  # "= 4.56 × 10⁻⁵": the power is not read here
        if _is_bare(left):
            before = left_txt[:len(left_txt) - len(left)].rstrip()
            share = re.search(r"(?<![\w./])(\d+(?:\.\d+)?(?:/\d+)?)\s*(%|percent|per cent)?\s*(?:of|of the)$", before, re.I)
            if share and (share.group(2) or "/" in share.group(1)):  # "25% of 120 = 30", "1/2 of 24 = 12"
                left = f"({share.group(1)}){'/100' if share.group(2) else ''}×{left.strip()}"
            elif re.search(r"\bof(?: the)?$", before, re.I):
                continue  # "the square of 5 = 25": not "5 = 25"
        if not re.search(r"\d", left) or not re.search(r"\d", right):
            continue
        if j > 0 and (left_txt[j - 1].isalpha() or left_txt[j - 1] in "_^") and left_txt[j:j + 1] != " ":
            continue  # "p(2) = 0", "x2 = 4": a letter glued to the left side
        ls = left.strip()
        if ls[:1] in "+×÷*/^²³·=" or (ls[:1] == "-" and left_txt[:j].rstrip()[-1:].isalnum()):
            continue  # "2x + 3 = 7": only the tail of an algebra expression is numeric
        nxt = right_txt[k:k + 1]
        if nxt and (nxt.isalpha() and not right.endswith(" ")) and nxt not in "cmkgsl":
            continue  # "= 5x" is algebra, not a number
        if re.match(r"\s*(?:remainder|rem\b|r\b|r\s*\d|with\b|and\s+\d+\s+(?:left|over))", right_txt[k:], re.I):
            continue  # "7 ÷ 3 = 2 remainder 1": whole-number division
        if _is_bare(left) and re.search(r"[A-Za-z]", text[lpos + j:lpos + len(left_txt)]):
            continue  # "3.5 km = 3.5 × 1000 m": a unit change, not a sum
        if not (_has_op(left) or _has_op(right)):
            continue
        if re.fullmatch(r"\(\s*[\d.]+\s*\)", ls) and left_txt[:j].strip():
            continue  # "450 + 6% tax (27) = 477": the bracket is a note, not the whole left side
        lv, rv = _evals(left), _evals(right)
        if lv is None or rv is None:
            continue
        if re.match(r"\s*(?:%|percent|per cent)", right_txt[k:]) and not re.search(r"[×*]\s*100\b", left) and "%" not in left:
            lv = [v * 100 for v in lv]  # "42/50 = 84%"
        if i >= 2 and chunks[i - 1][0] == "≈" and any(abs(float(a) - float(b)) <= 0.1 * abs(float(a)) for a in lv for b in rv):
            continue  # "≈ 1.1 × 10^2 = 100": already an estimate
        # "3x2=9" in a list of squares: the typing slip is in the factor, not in the result.
        slip = re.search(r"(?<![\d.×*/+\-−])(\d+)\s*×\s*(\d+)\s*$", left_txt)
        if slip and re.search(r"square|²", text, re.I) and re.fullmatch(r"\s*\d+\s*", right):
            a, b, c = int(slip[1]), int(slip[2]), int(right)
            if a != b and c in (a * a, b * b):
                g, good = (2, a) if c == a * a else (1, b)
                issues.append(ArithIssue(" ".join(left.split()), slip[g], str(good), lpos + slip.start(g), lpos + slip.end(g), True))
                continue
        stated_side = right if _is_bare(right) else (left if _is_bare(left) else None)
        ok = False
        for a, b in itertools.product(lv, rv):
            if stated_side is right:
                tol = _tol(right)
                ok |= abs(float(a) - float(b)) <= tol
            elif stated_side is left:
                tol = _tol(left)
                ok |= abs(float(a) - float(b)) <= tol
            else:
                ok |= abs(float(a) - float(b)) <= (0.05 if rel == "≈" else 1e-6) * max(1.0 if rel == "=" else 0.0, abs(float(a)))
        if ok:
            continue
        if re.search(r"recurring|repeating", text, re.I) and re.fullmatch(r"\s*0?\.\d+\s*", left) and re.fullmatch(r"\s*\d+/9+0*\s*", right):
            continue  # "0.4 = 4/9" with the bar over the 4 lost
        if stated_side is right:
            tok = right.strip().lstrip("₹").rstrip("°").strip()
            off = right.find(tok)
            start = rpos + off
            v = lv[0] if "π" not in left else lv[0]
            corr, _ = _fmt(v, _decimals(tok), rel == "≈", "/" in tok)
            # the correction is safe only for the last link of a chain: nothing later builds on it
            last = not (right_txt[k:].strip() == "" and i + 3 < len(chunks))
            issues.append(ArithIssue(" ".join(left.split()), tok, corr, start, start + len(tok), last and "π" not in left))
        else:
            issues.append(ArithIssue(f"{left.strip()} {rel} {right.strip()}", "", "", -1, -1, False))
    return issues


def fix_arith(text: str) -> tuple[str, list[str], list[str]]:
    """Correct wrong final results in place; return (text, fixes, problems left)."""
    fixes: list[str] = []
    for _ in range(4):
        issues = arith_issues(text)
        todo = [x for x in issues if x.fixable]
        if not todo:
            break
        x = todo[-1]
        text = text[:x.start] + x.correct + text[x.end:]
        fixes.append(f"{x.expr} = {x.correct} (was {x.stated})")
    left = [f"{x.expr}" + (f" is not {x.stated}" if x.stated else " does not hold") for x in arith_issues(text)]
    return text, fixes, left


# --- 2 and 3. Identity, roles and results ----------------------------------------------------------


@dataclass
class Fact:
    src: str  # "p" (param, an input) or "v" (value, a result)
    key: str
    pattern: str  # regex; a number after it (or captured by group 1) is this role's number
    fix: bool = True  # a result stated plainly ("is 6") may be corrected


@dataclass
class Spec:
    ident: Callable[[dict, dict], list[list[str]]] | None = None  # each group: one must be named
    facts: list[Fact] = field(default_factory=list)
    check: Callable[[dict, dict, str], str] | None = None  # extra rule; returns a problem or ""


def _syn(word: str) -> list[str]:
    return _SYNONYMS.get(word, [word.replace("_", " ")])


_SYNONYMS = {
    # chemistry
    "H2O": ["H2O", "water"], "CO2": ["CO2", "carbon dioxide"], "O2": ["O2", "oxygen"], "H2": ["H2", "hydrogen"],
    "N2": ["N2", "nitrogen"], "Cl2": ["Cl2", "chlorine"], "HCl": ["HCl", "hydrochloric", "hydrogen chloride"],
    "NH3": ["NH3", "ammonia"], "CH4": ["CH4", "methane"], "C2H6": ["C2H6", "ethane"], "C2H4": ["C2H4", "ethene", "ethylene"],
    "C2H2": ["C2H2", "ethyne", "acetylene"], "NaCl": ["NaCl", "sodium chloride", "salt"], "NaOH": ["NaOH", "sodium hydroxide"],
    "CaO": ["CaO", "calcium oxide", "quicklime"], "Ca(OH)2": ["Ca(OH)2", "calcium hydroxide", "lime water", "slaked lime"],
    "CaCO3": ["CaCO3", "calcium carbonate", "limestone"], "Fe": ["Fe", "iron"], "Fe3O4": ["Fe3O4", "iron oxide"],
    "Mg": ["Mg", "magnesium"], "MgO": ["MgO", "magnesium oxide"], "Zn": ["Zn", "zinc"], "Cu": ["Cu", "copper"],
    "Al": ["Al", "aluminium", "aluminum"], "Al2O3": ["Al2O3", "aluminium oxide", "aluminum oxide"], "Na": ["Na", "sodium"],
    "C": ["carbon"], "S": ["sulphur", "sulfur"],
    # kinds
    "sea_breeze": ["sea breeze"], "land_breeze": ["land breeze"], "myopia": ["myopia", "short-sight", "near-sight", "shortsight"],
    "hypermetropia": ["hypermetropia", "long-sight", "far-sight", "longsight"], "fullerene": ["fullerene", "buckminster", "c-60", "c60"],
    "charging": ["charge", "rub", "static"], "lab": ["laboratory", "lab"], "angle_centre": ["centre", "center"],
    "semicircle": ["semicircle", "semi-circle", "diameter"], "perpendicular_bisector": ["perpendicular bisector"],
    "angle_bisector": ["bisector", "bisect"], "triangle_sss": ["triangle"], "divide_segment": ["divide", "ratio"],
    "tangents": ["tangent"], "tangent": ["tangent"], "chord": ["chord"], "die": ["die", "dice"], "coin": ["coin"],
    "cone_hemisphere": ["cone"], "cylinder_cone": ["cylinder"], "cylinder_hemisphere": ["hemisphere"],
    "capsule": ["capsule", "hemispheres"], "frustum": ["frustum"], "zeros": ["zero", "root"], "remainder": ["remainder"],
    "factor": ["factor"], "grouped_mean": ["mean", "average"], "ogive": ["ogive", "cumulative"], "histogram": ["histogram"],
    "midpoint": ["midpoint", "mid-point", "middle"], "section": ["ratio", "divide", "section"], "area": ["area"],
    "views": ["view"], "cut": ["cross-section", "cross section", "cut", "slice"], "bar": ["magnet"],
    "attract": ["attract", "unlike"], "repel": ["repel", "like poles"], "wire": ["wire", "conductor", "current"],
    "solenoid": ["solenoid", "coil"], "conduction": ["conduct"], "convection": ["convection"], "radiation": ["radiation"],
    "series": ["series"], "parallel": ["parallel"], "convex": ["convex", "converging"], "concave": ["concave", "diverging"],
    "km": ["km", "kilometre", "kilometer"], "m": ["m", "metre", "meter"], "cm": ["cm", "centimetre", "centimeter"],
    "mm": ["mm", "millimetre", "millimeter"], "kg": ["kg", "kilogram"], "g": ["g", "gram"], "l": ["l", "litre", "liter"],
    "ml": ["ml", "millilitre", "milliliter"], "cuboid": ["cuboid", "box", "brick"], "sphere": ["sphere", "ball"],
    "cube": ["cube"], "cylinder": ["cylinder"], "cone": ["cone"], "square_pyramid": ["pyramid"],
    "triangular_pyramid": ["pyramid", "tetrahedron"], "triangular_prism": ["prism"], "hemisphere": ["hemisphere"],
    "regular_hexagon": ["hexagon"], "regular_pentagon": ["pentagon"], "equilateral_triangle": ["equilateral"],
    "isosceles_triangle": ["isosceles"], "scalene_triangle": ["scalene"], "china_rose": ["china rose", "hibiscus"],
    "methyl_orange": ["methyl orange"], "SSS": ["SSS", "three sides", "side-side-side"], "SAS": ["SAS", "side-angle-side", "included angle"],
    "ASA": ["ASA", "angle-side-angle", "two angles"], "RHS": ["RHS", "right angle", "hypotenuse"],
}


def _group(value) -> list[str]:
    v = str(value)
    return _SYNONYMS.get(v, _SYNONYMS.get(v.lower(), [v.replace("_", " ")]))


def P(key: str) -> Callable[[dict, dict], list[list[str]]]:
    """Identity from one param: it must be named."""
    def f(p, v):
        return [_group(p[key])] if p.get(key) not in (None, "") else []
    return f


def EACH(key: str) -> Callable[[dict, dict], list[list[str]]]:
    def f(p, v):
        return [_group(x) for x in p.get(key) or []]
    return f


def WORDS(*groups: list[str]) -> Callable[[dict, dict], list[list[str]]]:
    return lambda p, v: [list(g) for g in groups]


def BY(key: str, table: dict[str, list[list[str]]]) -> Callable[[dict, dict], list[list[str]]]:
    return lambda p, v: table.get(str(p.get(key)), [_group(p.get(key))] if p.get(key) else [])


def ALL(*fns) -> Callable[[dict, dict], list[list[str]]]:
    return lambda p, v: [g for fn in fns for g in fn(p, v)]


_UNIT = r"(?:\s*(?:cm|mm|km|m|kg|g|n|°|degrees?|units?|metres?|meters?|centimetres?|centimeters?|s|seconds?|minutes?|hours?|a|v|ω|ohms?|hz)\b)?"


def NB(words: str) -> str:
    """A number written before its role word: "4 cm long", "20 m high"."""
    return r"(-?\d+(?:\.\d+)?)" + _UNIT + r"\s+(?:" + words + r")\b"


def A(key, pattern, src="p"):  # an input next to its role word
    return Fact(src, key, pattern, fix=False)


def R(key, pattern, fix=True):  # a result next to its role word
    return Fact("v", key, pattern, fix=fix)


def _divisible_check(p, v, t):
    if v.get("divisible") and re.search(r"not (exactly )?divisible|isn'?t divisible", t):
        return "the text says it is not divisible"
    if v.get("divisible") is False and re.search(r"(?<!not )\bis divisible\b|(?<!not )\bis exactly divisible", t) and "not" not in t:
        return "the text says it is divisible"
    return ""


def _ruler_check(p, v, t):
    """A ruler picture reads centimetres: a reading the step gives in newtons, kg or degrees is another scale."""
    for key in ("end", "start"):
        val = str(p.get(key, "")).rstrip("0").rstrip(".") if "." in str(p.get(key, "")) else str(p.get(key, ""))
        if val and val != "0" and re.search(r"(?<![\d.])" + re.escape(val) + r"\s*(?:n\b|newton|kg\b|g\b|°|degree|ml\b|l\b)", t):
            return f"the step reads {val} on another scale, not a ruler in cm"
    if re.search(r"\b(?:spring balance|newton|thermometer|measuring cylinder)", t) and not re.search(r"\b(?:ruler|cm\b|mm\b)", t):
        return "the step is about another measuring scale, not a ruler"
    return ""


def _melts_check(p, v, t):
    if v.get("melts") and re.search(r"(does not|doesn'?t|will not|won'?t) melt", t):
        return "the text says the fuse does not melt"
    if v.get("melts") is False and re.search(r"fuse (melts|will melt|blows)", t) and not re.search(r"not|n't", t):
        return "the text says the fuse melts"
    return ""


def _ratio_check(p, v, t):
    m = re.search(r"\b(\d)\s*:\s*(\d)\b", t)
    if m and "ratio" in t:
        d = v.get("dominant")
        if d is not None and (int(m.group(1)), int(m.group(2))) not in ((d, 4 - d), (4 - d, d)):
            return f"the text gives the ratio {m.group(0)}"
    return ""


_FORMULA_WORDS = {
    "rectangle": ["rectangle", "rectangular"], "square": ["square"], "triangle": ["triangle"], "parallelogram": ["parallelogram"],
    "trapezium": ["trapezium", "trapezoid"], "rhombus": ["rhombus"], "quadrilateral": ["quadrilateral"],
    "circle": ["circle", "circular", "wheel"], "sector": ["sector"], "arc": ["arc"], "heron": ["heron", "three sides"],
    "pythagoras": ["pythagoras", "hypotenuse", "right"], "cube": ["cube"], "cuboid": ["cuboid", "box", "brick", "tank", "room"],
    "cylinder": ["cylinder", "cylindrical", "pipe", "tank", "drum"], "cone": ["cone", "conical"], "sphere": ["sphere", "spherical", "ball"],
    "hemisphere": ["hemisphere", "hemispherical", "bowl"], "frustum": ["frustum"], "segment": ["segment"],
    "percent": ["percent", "%", "per cent"], "simple": ["simple interest", "si", "interest"], "compound": ["compound", "ci", "amount"], "profit": ["profit", "loss"],
    "discount": ["discount"], "ap": ["term", "progression", "ap", "a.p"], "distance_points": ["distance"], "speed": ["speed"],
    "distance": ["distance"], "acceleration": ["acceleration", "accelerat"], "motion": ["speed", "velocity", "distance", "motion"],
    "force": ["force"], "momentum": ["momentum"], "weight": ["weight"], "pressure": ["pressure"], "density": ["density"],
    "work": ["work"], "kinetic": ["kinetic"], "potential": ["potential"], "power": ["power"], "ohms": ["ohm", "voltage", "current", "resistance"],
    "electric": ["power", "electric"], "series": ["series"], "parallel": ["parallel"], "heat": ["heat"], "lens": ["lens", "dioptre", "diopter"],
    "wave": ["wave"],
}
_FORMULA_KIND = {"area": ["area", "space", "cover", "region"], "perimeter": ["perimeter", "boundary", "fence", "around"],
                 "circumference": ["circumference", "perimeter", "around", "distance"], "volume": ["volume", "capacity", "hold", "space inside", "litre", "liter"],
                 "surface": ["surface", "paint", "cover", "sheet"], "curved": ["curved", "lateral", "paint", "cover"]}


def _formula_ident(p, v):
    key = str(p.get("formula") or "")
    toks = key.split("_")
    groups = []
    first = "_".join(toks[:2]) if "_".join(toks[:2]) in _FORMULA_WORDS else toks[0]
    if first in _FORMULA_WORDS:
        groups.append(_FORMULA_WORDS[first])
    for t in ("hemisphere", "cone", "cylinder"):
        if t in toks[1:] and t != first:
            groups.append(_FORMULA_WORDS[t])
    for kind in ("curved", "surface", "perimeter", "circumference", "volume", "area"):
        if kind in toks:
            groups.append(_FORMULA_KIND[kind])
            break
    return groups


def _formula_facts(p, v) -> list[Fact]:
    from app.services.lesson_scene_formula import FORMULAS

    f = FORMULAS.get(str(p.get("formula")))
    if not f:
        return []
    out = []
    for var in f.vars:
        name = var.name
        if len(name) < 3 or re.search(r"[\d₀-₉]|^side [abc]$|^g$", name):
            continue
        out.append(A(var.sym, re.escape(name) + r"(?![\w-])"))
    rn = f.result
    if rn and not re.search(r"[\d(]", rn):
        out.append(R("resultNum", r"(?:total |the )?" + re.escape(rn) + r"(?![\w-])"))
    return out


_INDIAN = "indian"

def _text_numbers(t):
    return {q for q in (_num(x) for x in _NUM_RE.findall(t)) if q is not None}


def _solve_check(p, v, t):
    """The equation must be taught (not only in the practice question), and any answer given must be the right one."""
    from app.services.lesson_scene_solve import _squash

    if _squash(str(p.get("equation"))) not in _squash(t):
        return "the equation is only in the practice question"
    said = re.findall(rf"(?<![\w/*)]){re.escape(v['var'])}\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)(?!\s*[\w(+*/×÷.-]*[\d(])", t)
    if said and not any(same(x, v["x"]) for x in said):
        return f"the step says {v['var']} = {said[-1]}, the picture finds {v['x']}"
    return ""


_DOWN = ["discount", "loss", "lost", "decrease", "less", "off", "reduc", "fall", "fell", "drop", "depreciat", "lower"]
_UP = ["profit", "gain", "increase", "tax", "gst", "vat", "more", "rise", "rose", "raise", "interest", "grow", "grew", "hike", "above"]


def _percent_check(p, v, t):
    """Which amount is the start and which the end cannot be read from the numbers alone, so the
    step itself must reach the picture's result."""
    if not any(same(str(q), v["result"]) or abs(float(q) - float(v["result"])) < 0.006 for q in _text_numbers(t)):
        return f"the step never reaches {v['result']}"
    return ""


def _in_text(*keys):
    """These inputs must be numbers the step teaches."""
    def f(p, v, t):
        have = _text_numbers(t)
        for k in keys:
            for x in p[k] if isinstance(p[k], list) else [p[k]]:
                if F(str(x)) not in have:
                    return f"{k} {x} is not in what the step teaches"
        return ""
    return f


def _between_check(p, v, t):
    """The step must ask about this number: its neighbouring squares, or its root."""
    have, n = _text_numbers(t), p["number"]
    if F(n) not in have:
        return f"number {n} is not in what the step teaches"
    if have & {F(v["low"]), F(v["high"])} or re.search(rf"√\s*{n}\b|square root of {n}\b", t):
        return ""
    return f"the step does not ask between which squares {n} lies"


def _tiles_check(p, v, t):
    have = _text_numbers(t)
    return "" if F(p["side"]) in have or F(v["square"]) in have else "the square is not in what the step teaches"


def _repeat_check(p, v, t):
    """The step must reach the picture's result, so rate, direction and number of times all agree."""
    why = _in_text("start", "rate")(p, v, t)
    if why:
        return why
    ok = any(same(str(q), v["result"]) or abs(float(q) - float(v["result"])) < 0.006 for q in _text_numbers(t))
    return "" if ok else f"the step never reaches {v['result']}"


def _mean_check(p, v, t):
    why = _in_text("values")(p, v, t)
    if why:
        return why
    ok = any(same(str(q), v["mean"]) or abs(float(q) - float(v["mean"])) < 0.006 for q in _text_numbers(t))
    return "" if ok else f"the step never says the mean is {v['mean']}"


def _diagonal_check(p, v, t):
    """Lengths the step gives must be used; a step about the idea alone may use any."""
    lengths = {q for q in (_num(x) for x in re.findall(r"(\d+(?:\.\d+)?)\s*(?:cm|mm|m)\b", t)) if q is not None}
    if lengths and not {F(str(p["d1"])), F(str(p["d2"]))} <= lengths:
        return "the diagonals are not the lengths in the step"
    return ""


def _factor_check(p, v, t):
    from app.services.lesson_scene_solve import lists_factors

    return "" if "prime" in t or lists_factors(t, p["number"], v["factors"]) else "the step never names 'prime'"


def _round_check(p, v, t):
    have = _text_numbers(t)
    if F(v["rounded"]) not in have:
        return f"the step never says {v['rounded']}"
    from app.services.lesson_scene_solve import implied_number

    if F(p["number"]) in have or p["number"] == implied_number(t, p["to"]):
        return ""
    return "the number is only in the practice question"


def _standard_check(p, v, t):
    ok = F(v["full"]) in _text_numbers(t) or v["form"].replace(" ", "") in t.replace(" ", "")
    return "" if ok else "the number is only in the practice question"


def _recurring_check(p, v, t):
    return "" if f"{p['whole']}.{p['fixed']}{p['repeat']}" in t else "the decimal is only in the practice question"


SPECS: dict[str, Spec] = {
    # ideas to explore (lesson_scene_explore)
    "toggle_lockers": Spec(WORDS(["locker"], ["toggl", "every 2nd", "every second", "open"]), check=_in_text("count")),
    "factor_pairs": Spec(WORDS(["factor"]), check=_in_text("number")),
    "square_tiles": Spec(WORDS(["square"], ["odd number", "tile", "unit square", "small square", "square number", "perfect square", "square root", "itself", "√"]), check=_tiles_check),
    "last_digit": Spec(WORDS(["digit", "ends in", "end in"], ["square", "cube", "²", "³"]), check=_in_text("number")),
    "square_between": Spec(WORDS(["square"], ["between", "perfect square", "square root", "√", "estimate", "whole number"]), check=_between_check),
    "repeated_percent": Spec(WORDS(["%", "percent", "per cent"]), check=_repeat_check),
    "mean_level": Spec(WORDS(["mean", "average"]), check=_mean_check),
    "diagonal_shapes": Spec(lambda p, v: [["diagonal"], [v["shape"]]], check=_diagonal_check),
    "scale_shape": Spec(WORDS(["similar", "congruen", "enlarge", "scale"])),
    "power_ladder": Spec(WORDS(["negative", "power 0", "exponent 0", "zero", "divide", "⁻", "^-"], ["power", "exponent"]), check=_in_text("base")),
    # worked maths problems (lesson_scene_solve)
    "solve_equation": Spec(check=_solve_check),
    "percent_change": Spec(ALL(WORDS(["%", "percent", "per cent"]),
                               BY("kind", {"of": [], "express": [], "increase": [_UP], "decrease": [_DOWN],
                                           "before_increase": [_UP], "before_decrease": [_DOWN]})), check=_percent_check),
    "round_number": Spec(ALL(WORDS(["round", "nearest", "closer", "closest", "estimat", "approximat"]),
                             BY("to", {"10": [["ten", "10"]], "100": [["hundred", "100"]], "1000": [["thousand", "1000"]],
                                       "10000": [["ten thousand", "10000"]], "100000": [["lakh", "hundred thousand", "100000"]]})), check=_round_check),
    "standard_form": Spec(WORDS(["standard form", "scientific", "power", "exponent"]), check=_standard_check),
    "recurring_decimal": Spec(WORDS(["recurring", "repeat", "period", "...", "…"]), check=_recurring_check),
    "compare_numbers": Spec(WORDS(["compar", "bigger", "greater", "greatest", "larger", "smaller", "less", "more", "biggest", "largest", "smallest"])),
    # original 8 (also drawn on the client)
    "rect_area_grid": Spec(facts=[A("length", r"length"), A("length", NB("long")), A("width", r"width|breadth"), A("width", NB("wide")), R("area", r"area")]),
    "triangle_half_rect": Spec(WORDS(["triangle"]), [A("base", r"base"), A("height", r"height"), R("area", r"area of (?:the )?triangle|triangle'?s area")]),
    "parallelogram_to_rect": Spec(WORDS(["parallelogram"]), [A("base", r"base"), A("height", r"height"), R("area", r"area")]),
    "path_area": Spec(WORDS(["path", "border", "verandah", "margin", "frame"]), [R("path", r"area of (?:the )?path|path area")]),
    "square_dissection": Spec(facts=[A("side", r"side")]),
    "number_line_jumps": Spec(WORDS(["number line", "jump", "hop", "add", "count"]), [A("start", r"start(?:s|ing)? (?:at|from)"), R("end", r"(?:land|end)(?:s|ing)? (?:up )?(?:at|on)")]),
    "same_perimeter": Spec(WORDS(["perimeter"]), [A("perimeter", r"perimeter"), R("area", r"area", fix=False)]),
    "fraction_bar": Spec(WORDS(["fraction", "part", "out of", "/"])),
    # words and diagrams: labels are already checked against the step text
    "process_steps": Spec(), "sort_groups": Spec(), "compare_two": Spec(), "parts_walkthrough": Spec(),
    "bar_chart": Spec(facts=[R("mean", r"mean|average"), R("median", r"median"), R("sum", r"total|sum")]),
    "pictograph": Spec(facts=[R("total", r"total|altogether|in all")]), "pie_chart": Spec(),
    "position_words": Spec(),
    # formulas
    "formula": Spec(_formula_ident),
    # maths
    "place_value_blocks": Spec(facts=[Fact("v", "thousands", r"(\d+)\s+thousands?\b", False), Fact("v", "hundreds", r"(\d+)\s+hundreds?\b", False),
                                      Fact("v", "tens", r"(\d+)\s+tens?\b", False), Fact("v", "ones", r"(\d+)\s+ones?\b", False)]),
    "array_multiply": Spec(WORDS(["row", "times", "×", "multiply", "groups of", "array"]), [Fact("p", "rows", r"(\d+)\s+rows?\b", False), R("product", r"product|total|altogether|in all")]),
    "equal_share": Spec(WORDS(["share", "divide", "÷", "each", "equal", "group"]), [Fact("p", "groups", r"(\d+)\s+(?:equal )?(?:groups|friends|children|boxes|bags|plates)\b", False), Fact("v", "each", r"(\d+)\s+each\b"), R("left", r"left over|remain")]),
    "measure_compare": Spec(ALL(P("name_a"), P("name_b"))),
    "clock_time": Spec(WORDS(["clock", "time", "o'clock", "past", "half", "minute", "hour", ":"])),
    "money_count": Spec(WORDS(["₹", "rupee", "coin", "note", "paise", "money"]), [R("total", r"total|altogether|in all")]),
    "growing_pattern": Spec(WORDS(["pattern", "next", "rule", "add", "grow"]), [A("start", r"start(?:s|ing)? (?:with|at)|first")]),
    "fraction_op": Spec(WORDS(["fraction", "/"]), [R("result", r"answer|result", fix=False)]),
    "percent_grid": Spec(WORDS(["percent", "%", "per cent", "out of 100", "hundred"])),
    "ratio_bar": Spec(WORDS(["ratio", ":", "share", "part"]), [R("total", r"total|altogether|in all", fix=False)]),
    "balance_equation": Spec(WORDS(["equation", "=", "balance", "solve"]), [Fact("v", "x", r"\b(?:x|y|a|n|p|m)\s*=\s*(-?\d+(?:\.\d+)?)\b(?!\s*[×+*/-])")]),
    "function_graph": Spec(WORDS(["graph", "line", "curve", "plot", "parabola", "y ="])),
    "angle_sum_triangle": Spec(WORDS(["triangle"]), [R("C", r"third angle|∠c\b|angle c\b|remaining angle|missing angle")]),
    "parallel_angles": Spec(WORDS(["parallel", "transversal"])),
    "pythagoras_squares": Spec(WORDS(["pythagoras", "hypotenuse", "right", "square"]), [R("c", r"hypotenuse|longest side")]),
    "circle_sectors": Spec(WORDS(["circle"]), [A("radius", r"radius"), R("area", r"area")]),
    "cuboid_cubes": Spec(WORDS(["cuboid", "cube", "box", "volume"]), [A("length", r"length"), A("length", NB("long")), A("breadth", r"breadth|width"), A("breadth", NB("wide|broad")),
                                                                                 A("height", r"height"), A("height", NB("high|tall|deep")), R("volume", r"volume")]),
    "coordinate_points": Spec(WORDS(["point", "coordinate", "graph", "axis", "plot"]), [R("distance", r"distance")]),
    "trig_ratios": Spec(WORDS(["sin", "cos", "tan", "ratio", "trigonometr"]), [A("opposite", r"opposite(?: side)?"), A("adjacent", r"adjacent(?: side)?"), R("hyp", r"hypotenuse")]),
    "exponent_repeat": Spec(WORDS(["power", "exponent", "^", "²", "³", "times itself", "multiplied by itself", "squared", "cubed"])),
    "geometry_basics": Spec(EACH("items")),
    "angle_types": Spec(WORDS(["angle"])),
    "shape_sides": Spec(P("shape"), [Fact("p", "sides", r"(\d+)\s+sides\b", False), R("angleSum", r"sum of (?:the |its |all )?(?:interior )?angles|angle sum")]),
    "symmetry": Spec(ALL(P("shape"), WORDS(["symmetr", "mirror", "fold", "rotat", "turn"])), [Fact("v", "lines", r"(\d+)\s+lines? of symmetry", False), R("order", r"order(?: of (?:rotational )?symmetry)?", fix=False)]),
    "solid_shapes": Spec(P("solid"), [Fact("v", "faces", r"(\d+)\s+(?:flat )?faces\b", False), Fact("v", "edges", r"(\d+)\s+edges\b", False), Fact("v", "vertices", r"(\d+)\s+(?:vertices|corners)\b", False)]),
    "quadrilateral_props": Spec(P("shape")),
    "congruent_triangles": Spec(ALL(P("rule"), WORDS(["congruen", "≅"]))),
    "circle_theorem": Spec(P("kind"), [A("radius", r"radius"), A("chord", r"chord(?: of length| of)?"), R("distance", r"distance (?:of (?:the )?chord )?from (?:the )?cent(?:re|er)", fix=False)]),
    "construction": Spec(ALL(P("kind"), WORDS(["construct", "compass", "draw", "arc"]))),
    "similar_triangles": Spec(WORDS(["similar", "proportion", "bpt", "thales", "parallel"]), [R("ae", r"\bae\b")]),
    "heights_distances": Spec(ALL(WORDS(["angle of elevation", "angle of depression", "elevation", "depression"])), [A("angle", r"angle of (?:elevation|depression)"), R("height", r"height", fix=False), R("distance", r"distance", fix=False), Fact("v", "distance", NB("away"), False)]),
    "section_point": Spec(P("kind")),
    "shadow_sim": Spec(WORDS(["shadow"]), [R("shadow", r"shadow", fix=False)]),
    "factor_tree": Spec(check=_factor_check),  # a factor tree shows prime factors, not the list of all factors
    "hcf_lcm": Spec(WORDS(["hcf", "lcm", "highest common factor", "least common multiple", "lowest common multiple", "gcd"]),
                    [R("hcf", r"hcf|h\.c\.f|highest common factor|greatest common divisor|gcd"), R("lcm", r"lcm|l\.c\.m|least common multiple|lowest common multiple")]),
    "prime_sieve": Spec(WORDS(["prime"])),
    "divisibility": Spec(WORDS(["divisib", "divide", "multiple"]), check=_divisible_check),
    "decimal_place": Spec(lambda p, v: [[str(p.get("number"))]]),
    "rational_line": Spec(WORDS(["number line", "rational", "fraction", "/"])),
    "sqrt_spiral": Spec(WORDS(["√", "root", "irrational"])),
    "algebra_tiles": Spec(BY("identity", {"square_sum": [["(a + b)²", "(a+b)²", "(a + b)^2", "a² + 2ab + b²", "(x + "]],
                                          "square_diff": [["(a - b)²", "(a-b)²", "(a − b)²", "a² - 2ab + b²", "a² − 2ab + b²", "(x - "]],
                                          "diff_squares": [["a² - b²", "a² − b²", "difference of", "(a + b)(a - b)", "(a + b)(a − b)"]],
                                          "x_plus_a_x_plus_b": [["(x + a)(x + b)", "factoris", "factoriz", "(x +"]]})),
    "matchstick_pattern": Spec(WORDS(["matchstick", "stick", "pattern"]), [Fact("v", "sticks", r"(\d+)\s+(?:match)?sticks\b", False)]),
    "histogram": Spec(P("kind"), [R("median", r"median")]),
    "unit_convert": Spec(ALL(P("from"), P("to"))),
    "time_elapsed": Spec(WORDS(["time", "clock", "hour", "minute", ":", "a.m", "p.m"])),
    "cube_number": Spec(WORDS(["cube"])),
    "place_value_chart": Spec(WORDS(["place value", "lakh", "crore", "million", "thousand", "period", "comma"])),
    "fraction_multiply": Spec(lambda p, v: ([[f"{p['a']}/{p['b']}"], [f"{p['c']}/{p['d']}"]] if p.get("kind") == "multiply" else
                                            [[f"{p['a']}/{p['b']}"], [str(p["n"])]] if p.get("kind") == "of" else
                                            [[str(p["x"])], [str(p["y"])]]), [R("result", r"answer|product|quotient|result", fix=False)]),
    "solid_views": Spec(BY("kind", {"views": [["view"]], "cut": [["cross-section", "cross section", "cut", "slice", "section"]]}), [Fact("v", "cubes", r"(\d+)\s+(?:unit )?cubes\b", False)]),
    "polynomial_theorem": Spec(lambda p, v: [_group(p.get("kind"))] + ([[f"x - {p['a']}", f"x-{p['a']}", f"p({p['a']})", f"x + {-p['a']}", f"x+{-p['a']}"]] if "a" in p and p.get("kind") != "zeros" else []),
                               [R("remainder", r"remainder(?: is)?")]),
    "euclid_postulates": Spec(WORDS(["postulate", "euclid", "axiom"])),
    "division_lemma": Spec(WORDS(["euclid", "lemma", "division", "hcf"]), [R("hcf", r"hcf|highest common factor")]),
    "trig_identity": Spec(BY("identity", {"1": [["sin²", "sin^2", "sin2", "sin ²"], ["cos"]], "2": [["tan"], ["sec"]], "3": [["cot"], ["cosec", "csc"]]})),
    "circle_segment": Spec(WORDS(["segment"]), [A("radius", r"radius"), R("segment", r"(?:area of (?:the )?)?minor segment", fix=False)]),
    "combined_solid": Spec(P("kind"), [R("volume", r"total volume|volume of the (?:whole )?(?:solid|toy|object)")]),
    "money": Spec(WORDS(["₹", "rupee", "coin", "note", "paise", "money", "change", "bill"]), [R("change", r"change(?: (?:is|=|of|to give|due))?"), R("total", r"total|altogether|in all")]),
    "calendar_month": Spec(lambda p, v: [[_MONTHS[int(p["month"]) - 1] if str(p["month"]).isdigit() else str(p["month"])]], [Fact("v", "days", r"(?:has|have|with|of)\s+(\d+)\s+days", False)]),
    # science
    "motion_sim": Spec(WORDS(["speed", "accelerat", "motion", "distance", "velocity"]), [R("distance", r"distance(?: covered| travelled| traveled)?", fix=False)]),
    "refraction_sim": Spec(lambda p, v: [_group(p["to"])] + ([_group(p["from"])] if str(p.get("from")) != "air" else []), [A("angle", r"angle of incidence|incident angle"), R("rLabel", r"angle of refraction|refracted angle")]),
    "reflection_sim": Spec(WORDS(["reflect", "mirror"]), [A("angle", r"angle of incidence|incident angle"), R("reflected", r"angle of reflection|reflected angle")]),
    "circuit_sim": Spec(P("mode"), [A("voltage", r"voltage|battery of|cell of|potential difference"), R("currentNum", r"current"), R("totalNum", r"total resistance|equivalent resistance|combined resistance")]),
    "particles_sim": Spec(P("state")),
    "wave_sim": Spec(WORDS(["wave", "vibrat", "sound", "frequency", "amplitude"]), [A("frequency", r"frequency"), A("amplitude", r"amplitude")]),
    "lens_sim": Spec(P("kind"), [A("focal_length", r"focal length"), A("object_distance", r"object (?:distance|is placed|is kept|at)"), R("vNum", r"image distance|image (?:is formed |forms )?at", fix=False), R("mNum", r"magnification")]),
    "probability_sim": Spec(P("kind")),
    "lever_sim": Spec(WORDS(["lever", "fulcrum", "load", "effort"]), [A("load", r"load(?! arm)"), A("load_arm", r"load arm"), A("effort_arm", r"effort arm"), R("effort", r"effort(?! arm)(?: needed| required| is| =)?")]),
    "ph_scale": Spec(P("substance"), [A("ph", r"\bph(?: value)?(?: of)?")]),
    "atom_model": Spec(P("element"), [R("z", r"atomic number"), R("valency", r"valency")]),
    "periodic_table": Spec(lambda p, v: [["periodic", "period", "group"]] + ([_group(p["element"])] if p.get("element") else [])),
    "chemical_equation": Spec(ALL(EACH("reactants"), EACH("products"))),
    "molecule": Spec(P("formula"), [R("mass", r"molecular mass|mass of (?:one |a )?molecule")]),
    "solar_system": Spec(lambda p, v: [_group(p["planet"])] if p.get("planet") else [["solar system", "planet", "sun"]]),
    "magnet_field": Spec(P("kind")),
    "forces_sim": Spec(WORDS(["force"]), [R("net", r"net force|resultant force|resultant")]),
    "friction_sim": Spec(ALL(WORDS(["friction"]), EACH("surfaces"))),
    "heat_transfer": Spec(P("mode")),
    "prism_sim": Spec(WORDS(["prism", "dispersion", "spectrum", "vibgyor", "rainbow", "colours", "colors"]), [A("angle", r"angle of incidence|incident angle")]),
    "punnett_square": Spec(lambda p, v: [["=" + str(p.get("parent1"))], ["=" + str(p.get("parent2"))]], check=_ratio_check),
    "ruler_measure": Spec(WORDS(["ruler", "cm", "mm", "centimetre", "centimeter", "length"]), [R("length", r"length", fix=False)],
                          check=_ruler_check),
    "thermometer": Spec(BY("kind", {"clinical": [["clinical", "body", "fever"]], "lab": [["laboratory", "lab"]]}), [A("reading", r"read(?:s|ing)?")]),
    "indicator_test": Spec(ALL(EACH("substances"), WORDS(["indicator", "litmus", "turmeric", "china rose", "hibiscus", "phenolphthalein", "methyl orange"]))),
    "electric_heating": Spec(WORDS(["heat", "fuse"]), [A("current", r"current(?: of)?"), A("rating", r"rat(?:ed|ing)(?: of| at)?")], check=_melts_check),
    "eye_vision": Spec(lambda p, v: [_group(p["kind"])] if p.get("kind") != "normal" else [["eye", "retina"]]),
    "free_fall": Spec(lambda p, v: [["orbit", "moon", "gravit"]] if p.get("kind") == "orbit" else [["fall", "drop", "gravit"]],
                      [A("height", r"height|from a height of|dropped from"), R("time", r"takes|time taken|time of fall", fix=False), R("speed", r"speed|velocity", fix=False)]),
    "allotropes": Spec(P("kind")),
    "natural_phenomena": Spec(BY("kind", {"charging": [["balloon"], ["rub", "wool"]], "lightning": [["lightning"]],
                                            "earthquake": [["earthquake"]]})),
    "bar_model": Spec(facts=[R("result", r"(?:the )?answer", fix=False)]),
    "bio_figure": Spec(),
    "mirror_image": Spec(),  # the builder checks the step says concave/convex (and image)
}
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]


# --- Checking one scene against its step --------------------------------------------------------------


def _clauses(text: str) -> list[tuple[int, str]]:
    out, start = [], 0
    for m in re.finditer(r"(?<!\d)[.;!?](?=\s|$)|,\s+(?=[a-z])|\bbut\b|\band so\b|\bwhile\b", text):
        out.append((start, text[start:m.start()]))
        start = m.end()
    out.append((start, text[start:]))
    return out


@dataclass
class Finding:
    fact: Fact
    stated: str
    expected: Any
    at: int  # position of the stated number in the normalised text
    plain: bool  # "role is N" / "role = N": safe to correct


_CONNECT = re.compile(r"\s*(?:(?:is|are|was|be|of|equals|becomes|will be|comes to|about|nearly|exactly|only|just|"
                      r"approximately|roughly|around|:|=|≈|~)\s*)*")
_CHAIN = set("0123456789.+-×÷*/()²³√^π·=≈ ₹")


def _role_numbers(spec_facts: list[Fact], fact: Fact, text_n: str) -> list[tuple[str, int, bool]]:
    """(number, position, plainly stated) for each place the text gives this role a number.

    A pattern with a group captures the number itself ("(\\d+) faces", "(\\d+) cm long"). Otherwise
    the number follows the role word: "radius 7", "radius is 7", "area = 8 × 5 = 40" (the last link
    of the chain). A role word inside a formula ("length × width") gives no number.
    """
    found = []
    rx = re.compile(fact.pattern)
    if rx.groups:
        for m in rx.finditer(text_n):
            found.append((m.group(1), m.start(1), True))
        return found
    others = [re.compile(f.pattern) for f in spec_facts if f is not fact and not re.compile(f.pattern).groups]
    for cstart, clause in _clauses(text_n):
        for m in re.finditer(r"(?<![a-z0-9])(?:" + fact.pattern + r")", clause):
            before = clause[:m.start()].rstrip()
            if before[-1:] in "×÷*/+(":
                continue  # "length × width": a name in a formula
            rest = clause[m.end():]
            cut = len(rest)
            for o in others:
                mo = o.search(rest)
                if mo and mo.start() < cut:
                    cut = mo.start()
            rest = rest[:cut]
            if fact.src == "v" and re.match(r"\s*(?:of|for|between|when|if|in|on)\b", rest):
                continue  # "the HCF of 12 and 18": the inputs follow, not the result
            c = _CONNECT.match(rest)
            k = c.end()
            while k < len(rest) and rest[k] in _CHAIN:
                k += 1
            chain = rest[c.end():k]
            base = cstart + m.end()
            if re.search(r"\d", chain):
                if re.search(r"[=≈]", chain):  # "area = 8 × 5 = 40": the last link is the result
                    if fact.src == "p":
                        continue
                    last = re.split(r"[=≈]", chain)[-1]
                    mn = _NUM_RE.search(last)
                    if mn and _is_bare(re.sub(r"\.\s*$", "", last)):
                        found.append((mn.group(0), base + c.end() + chain.rfind(last) + mn.start(), True))
                    continue
                piece = re.sub(r"\.\s*$", "", chain).strip()
                mn = _NUM_RE.search(chain)
                if mn and _is_bare(piece):
                    found.append((mn.group(0), base + c.end() + mn.start(), True))
                elif mn and re.fullmatch(r"-?\d+(?:\.\d+)?\s*[x×]?\s*(?:√\d+)?\s*", piece) is None and fact.src == "v":
                    continue  # an expression, not a stated value
                continue
            if "=" in rest[:40]:
                continue
            words = rest.split()[:5]
            seg = " ".join(words)
            mn = _NUM_RE.search(seg)
            if mn and not re.match(r"\s*[×÷*/+^²³]", seg[mn.end():]):
                found.append((mn.group(0), base + rest.find(mn.group(0)), False))
    return found


_TARGET = re.compile(r"\b(?:find|finding|work out|calculate|want(?: to find)?|what is|how much is)\s+(?:the |its |our )?"
                     r"([a-z][a-z ]{1,30}?)(?=[,.?;:]| of | when | if | in | for | through | using |$)")


def formula_target(text: str) -> str:
    """The quantity the step sets out to find ("find the current" -> "current"), or ""."""
    m = _TARGET.search(norm(text))
    return m.group(1).strip() if m else ""


def _found_last(f, p: dict, values: dict, text: str) -> str | None:
    """"If area is 15 and base is 10, height is 3": the step states the formula's result before one
    of its inputs, so it works backwards to that input. Returns that input's name, or None."""
    nums = [(m.start(), q) for m in _NUM_RE.finditer(norm(text)) if (q := _num(m.group(0))) is not None]

    def first(vals) -> int | None:
        return next((pos for pos, q in nums if any(abs(q - v) <= F(1, 1000) for v in vals)), None)

    res = accepted(values.get("resultNum"))
    ins = {v.name: accepted(p.get(v.sym)) for v in f.vars}
    every = [x for vals in [res, *ins.values()] for x in vals[:1]]
    if not res or any(not v for v in ins.values()) or len(set(every)) < len(every):
        return None  # a number missing, or two quantities with the same value: cannot tell the order
    r_at = first(res)
    at = {n: first(v) for n, v in ins.items()}
    if r_at is None or any(x is None for x in at.values()):
        return None
    last = max(at, key=lambda n: at[n])
    return last if r_at < at[last] else None


def formula_direction(scene: dict, text: str) -> tuple[dict | None, str]:
    """A formula picture must solve for what the step finds. When it solves the same relation the
    other way (V = IR drawn, I = V/R asked), give the formula that does: (new raw scene, "").
    When nothing fits: (None, problem). When it already fits: (None, "")."""
    from app.services.lesson_scene_formula import FORMULAS

    f = FORMULAS.get(str((scene.get("params") or {}).get("formula")))
    if not f:
        return None, ""
    p = scene["params"]
    target = re.sub(r"^(?:missing|unknown|other) ", "", formula_target(text))
    names = {v.name: v.sym for v in f.vars}
    hit = next((n for n in names if target == n or target.startswith(n + " ") or target.endswith(" " + n)), None)
    if hit is None and target and (target.startswith(f.result) or target.endswith(f.result)):
        return None, ""
    if hit is None:
        hit = _found_last(f, p, scene.get("values") or {}, text)
    if hit is None:
        return None, ""
    known = {v.name: p.get(v.sym) for v in f.vars}
    known[f.result] = scene["values"].get("resultNum")
    for fid, g in FORMULAS.items():
        if g is f or g.shape != f.shape or not (target == g.result or target.endswith(" " + g.result) or target.startswith(g.result)):
            continue
        if all(known.get(v.name) is not None for v in g.vars):
            new = {"formula": fid, **{v.sym: known[v.name] for v in g.vars}}
            for k in ("unit", "pi"):
                if k in p:
                    new[k] = p[k]
            return {"template": "formula", "params": new}, ""
    return None, f"the step finds the {hit}, but the picture works out the {f.result}"


def scene_problems(scene: dict, step_text: str) -> tuple[list[str], list[Finding]]:
    """Problems that mean the picture is not about this step, and result findings to correct."""
    name = scene["template"]
    spec = SPECS.get(name)
    if spec is None:
        return [f"no checking rules for {name}"], []
    p, v = scene.get("params") or {}, scene.get("values") or {}
    t = norm(step_text)
    raw = (step_text or "").translate(_SUBS)
    problems: list[str] = []
    if spec.ident:
        try:
            groups = spec.ident(p, v)
        except (KeyError, ValueError, TypeError, IndexError):
            groups = []
        for g in groups:
            if g and not any(_has(t, w, raw) for w in g if w):
                problems.append(f"the step never names {g[0]!r}")
    facts = list(spec.facts) + (_formula_facts(p, v) if name == "formula" else [])
    fixes: list[Finding] = []
    for fact in facts:
        src = p if fact.src == "p" else v
        if fact.key not in src:
            continue
        expected = src[fact.key]
        for stated, at, plain in _role_numbers(facts, fact, t):
            if not same(stated, expected):
                if fact.src == "p":
                    problems.append(f"the step gives {fact.key} as {stated}, the picture uses {expected}")
                else:
                    fixes.append(Finding(fact, stated, expected, at, plain and fact.fix))
    if spec.check:
        why = spec.check(p, v, t)
        if why:
            problems.append(why)
    return problems, fixes


# --- The whole plan ----------------------------------------------------------------------------------

_FIELDS = ("explain", "example", "reteach")


def _step_text(step: dict) -> str:
    chk = step.get("check") or {}
    return " ".join((step.get("explain") or "", step.get("example") or "", chk.get("question") or "", chk.get("answer") or ""))


def _taught_text(step: dict) -> str:
    """What the picture must agree with: the explanation and example. The practice question
    uses its own numbers on purpose, so its numbers never count against the picture."""
    return " ".join((step.get("explain") or "", step.get("example") or ""))


def _correct_value(expected: Any, stated: str) -> str | None:
    vals = accepted(expected)
    if not vals:
        return None
    q = vals[-1] if len(vals) > 1 and "/" not in stated else vals[0]
    s, _ = _fmt(q, _decimals(stated), False)
    return s


def _input_numbers(scene: dict) -> list[Fraction]:
    from app.services.lesson_scene import TEMPLATES

    p = scene.get("params") or {}
    out = []
    for g in TEMPLATES[scene["template"]].grounded:
        v = p.get(g)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(F(v).limit_denominator(10**6))
    return out


def _uses_inputs(text: str, inputs: list[Fraction]) -> bool:
    """A result is corrected only where the same sentence group gives the picture's inputs:
    "For 12 and 20, the HCF is 4" is about other numbers, not a wrong HCF of 12 and 18."""
    nums = {q for q in (_num(t) for t in _NUM_RE.findall(norm(text))) if q is not None}
    return all(x in nums for x in inputs)


def _replace_number(text: str, old: str, new: str, near: str) -> tuple[str, bool]:
    """Swap one stated number for the right one, only where it follows its role word."""
    for m in re.finditer(r"(?<![\w.])" + re.escape(old) + r"(?![\d])", text):
        before = norm(text[max(0, m.start() - 60):m.start()])
        if re.search(near, before):
            return text[:m.start()] + new + text[m.end():], True
    return text, False


def verify_plan(plan: dict, class_level: str = "", complete=None) -> tuple[dict, list[str]]:
    """Check every step's arithmetic and every scene against the final text. Never raises."""
    from app.services.lesson_scene import build_scene_verbose

    notes: list[str] = []
    for i, step in enumerate(plan.get("steps") or []):
        try:
            # 1. Arithmetic in everything the student hears or reads.
            unfixed: list[str] = []
            for key in _FIELDS:
                if step.get(key):
                    new, fixes, left = fix_arith(step[key])
                    if fixes:
                        notes.append(f"step {i + 1}: corrected {fixes}")
                        step[key] = new
                    unfixed += left + [x for x in [thinking_aloud(new)] if x]
            chk = step.get("check") or {}
            if chk.get("answer"):
                new, fixes, left = fix_arith(chk["answer"])
                if fixes:
                    notes.append(f"step {i + 1}: corrected the answer {fixes}")
                    chk["answer"] = new
                unfixed += left + [x for x in [thinking_aloud(new)] if x]
            if unfixed and complete is not None:
                unfixed = _llm_fix(step, unfixed, complete, notes, i)
            step.pop("unverified", None)  # from an earlier check of this step
            if unfixed:
                step["unverified"] = unfixed[:4]
                notes.append(f"step {i + 1}: arithmetic not fixed {unfixed[:3]}")
            # 2-3. The picture against the final words.
            scene = step.get("scene")
            if not scene:
                continue
            if unfixed:
                step.pop("scene")
                notes.append(f"step {i + 1}: scene dropped (its text has unfixed arithmetic)")
                continue
            rebuilt, why = build_scene_verbose({"template": scene["template"], "params": scene["params"]}, class_level, _step_text(step))
            if not rebuilt:
                step.pop("scene")
                notes.append(f"step {i + 1}: scene dropped after polish: {why}")
                continue
            if rebuilt["template"] == "formula":
                swap, why = formula_direction(rebuilt, _taught_text(step))
                if swap:
                    again, why2 = build_scene_verbose(swap, class_level, _step_text(step))
                    if again:
                        notes.append(f"step {i + 1}: picture now solves for what the step finds ({swap['params']['formula']})")
                        rebuilt, scene = again, again
                    else:
                        why = f"the step solves for another quantity ({why2})"
                if why:
                    step.pop("scene")
                    notes.append(f"step {i + 1}: scene dropped: {why}")
                    continue
            problems, findings = scene_problems(rebuilt, _taught_text(step))
            if not _uses_inputs(_taught_text(step), _input_numbers(rebuilt)):
                # Numbers only the practice question has: the picture would show its answer.
                problems.append("the picture's numbers are only in the practice question")
            for fnd in findings:
                if not fnd.plain:
                    problems.append(f"the step says {fnd.fact.key} is {fnd.stated}; the picture computes {fnd.expected}")
                    continue
                right = _correct_value(fnd.expected, fnd.stated)
                done = False
                if right:
                    inputs = _input_numbers(rebuilt)
                    for key in _FIELDS:
                        if step.get(key) and _uses_inputs(step[key], inputs):
                            step[key], done = _replace_number(step[key], fnd.stated, right, fnd.fact.pattern)
                            if done:
                                break
                    if not done and chk.get("answer") and _uses_inputs(chk.get("question", "") + " " + chk["answer"], inputs):
                        chk["answer"], done = _replace_number(chk["answer"], fnd.stated, right, fnd.fact.pattern)
                if done:
                    notes.append(f"step {i + 1}: corrected {fnd.fact.key} {fnd.stated} -> {right} (computed by the scene)")
                else:
                    problems.append(f"the step says {fnd.fact.key} is {fnd.stated}; the picture computes {fnd.expected}")
            if not problems:
                again, why = build_scene_verbose({"template": scene["template"], "params": scene["params"]}, class_level, _step_text(step))
                p2, f2 = scene_problems(again, _taught_text(step)) if again else ([why], [])
                problems = p2 + [f"{f.fact.key}: {f.stated} vs {f.expected}" for f in f2]
                rebuilt = again
            if problems:
                step.pop("scene")
                notes.append(f"step {i + 1}: scene dropped: {problems[:2]}")
            else:
                step["scene"] = rebuilt
        except Exception as exc:  # a checker bug must never break a lesson: drop the picture instead
            step.pop("scene", None)
            notes.append(f"step {i + 1}: verify error {type(exc).__name__}: {exc}")
    return plan, notes


# The writer thinking aloud ("Wait, let's re-read the text") must never reach a student.
_THINKING_RE = re.compile(r"\b(?:no, )?wait[,.]|\blet['’]?s re-?(?:read|check)|\bcorrection:|\bhmm\b|\blet me re-?(?:read|check)|\btext says\b.*\?", re.I)


def thinking_aloud(text: str) -> str:
    m = _THINKING_RE.search(text or "")
    return f"the line contains the writer's own thinking ({text[m.start():m.start() + 40]!r}); give only the final, correct wording" if m else ""


def _llm_fix(step: dict, problems: list[str], complete, notes: list[str], i: int) -> list[str]:
    """Ask the model to rewrite only the wrong worked lines; keep it only if every check then passes."""
    import json

    chk = step.get("check") or {}
    view = {k: step.get(k, "") for k in _FIELDS} | {"question": chk.get("question", ""), "answer": chk.get("answer", "")}
    prompt = ("These tutor lines have mistakes: " + "; ".join(problems[:4]) +
              ". Rewrite ONLY the wrong calculation(s) so every '=' is true. Keep every other word and number. "
              'Return JSON {"explain":"...","example":"...","reteach":"...","answer":"..."}. "answer" answers "question".\n' + json.dumps(view, ensure_ascii=False))
    try:
        raw = complete([{"role": "user", "content": prompt}], feature="topic_lesson", max_tokens=1200, temperature=0)
        data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
    except Exception:  # noqa: BLE001 - any provider failure: keep the step as it is
        return problems
    left: list[str] = []
    new = {}
    for k in _FIELDS:
        txt = data.get(k) if isinstance(data.get(k), str) else step.get(k, "")
        if step.get(k) and abs(len(txt.split()) - len(step[k].split())) > 12 and not thinking_aloud(step[k]):
            return problems
        new[k] = txt
        left += [x.expr for x in arith_issues(txt)] + [x for x in [thinking_aloud(txt)] if x]
    ans = data.get("answer") if isinstance(data.get("answer"), str) and chk.get("answer") else chk.get("answer", "")
    left += [x.expr for x in arith_issues(ans)] + [x for x in [thinking_aloud(ans)] if x]
    if left:
        return problems
    for k, txt in new.items():
        if step.get(k):
            step[k] = txt
    if ans and ans.strip():
        chk["answer"] = ans
    notes.append(f"step {i + 1}: rewrote wrong arithmetic {problems[:3]}")
    return []
