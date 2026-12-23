"""Maths scenes for worked problems: equations, percent change, rounding, standard form, recurring
decimals and comparing big numbers.

Added 2026-12-22: these were the most common maths steps with no picture. Every line shown is
computed here from the step's own numbers, never by the LLM.
"""

from __future__ import annotations

import itertools
import math
import re
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, register
from app.services.lesson_scene_prims import Draw, eq, nf
from app.services.lesson_scene_verify import norm

F = Fraction
_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _out(params, values, steps, sliders, claims, title=None):
    return {"title": title, "params": params, "values": values, "steps": steps, "sliders": sliders, "claims": claims}


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _q(x: Fraction) -> str:
    """Exact: 5, 3/2."""
    x = F(x)
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", norm(text)))


def _number(p: dict, key: str, lo: float, hi: float) -> Fraction:
    raw = p.get(key)
    if raw is None or isinstance(raw, bool):
        raise SceneError(f"missing {key}")
    try:
        x = F(str(raw).replace(",", "").replace("₹", "").replace("%", "").strip())
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError(f"{key} is not a number") from exc
    if not lo <= x <= hi:
        raise SceneError(f"{key} must be {nf(lo)} to {nf(hi)}")
    return x


def _plain(x: Fraction) -> int | float:
    return int(x) if x.denominator == 1 else float(x)


# --- Linear equations -------------------------------------------------------------------------


class _Linear:
    """Reads one side of an equation as a·x + b, exactly. Anything not linear is refused."""

    def __init__(self, text: str, var: str) -> None:
        self.toks = re.findall(r"\d+(?:\.\d+)?|[a-z]|[-+*/()]", text)
        if "".join(self.toks) != text:
            raise SceneError("the equation must use only numbers, one letter, + - × ÷ and brackets")
        self.var, self.i = var, 0

    def _peek(self) -> str:
        return self.toks[self.i] if self.i < len(self.toks) else ""

    def _next(self) -> str:
        t = self._peek()
        self.i += 1
        return t

    def read(self) -> tuple[Fraction, Fraction]:
        out = self._sum()
        if self.i != len(self.toks):
            raise SceneError("the equation must have matching brackets")
        return out

    def _sum(self):
        a, b = self._term()
        while self._peek() in ("+", "-"):
            sign = 1 if self._next() == "+" else -1
            c, d = self._term()
            a, b = a + sign * c, b + sign * d
        return a, b

    def _term(self):
        x = self._factor()
        after_div = False
        while True:
            t = self._peek()
            if t == "/":
                self._next()
                y = self._factor()
                if y[0] != 0 or y[1] == 0:
                    raise SceneError("the letter must not be under the line")
                x, after_div = (x[0] / y[1], x[1] / y[1]), True
            elif t == "*" or t == "(" or t.isalpha() or (t and t[0].isdigit()):
                if t == "*":
                    self._next()
                elif after_div:  # 1/2x: half of x, or 1 over 2x?
                    raise SceneError("the equation must use brackets around a fraction before a letter")
                y = self._factor()
                if x[0] != 0 and y[0] != 0:
                    raise SceneError("the equation must be linear")
                x = (x[0] * y[1] + y[0] * x[1], x[1] * y[1])
            else:
                return x

    def _factor(self):
        t = self._next()
        if t == "-":
            a, b = self._factor()
            return -a, -b
        if t == "(":
            x = self._sum()
            if self._next() != ")":
                raise SceneError("the equation must have matching brackets")
            return x
        if t == self.var:
            return F(1), F(0)
        if t and t[0].isdigit():
            return F(0), F(t)
        raise SceneError("the equation cannot be read")


def _squash(text: str) -> str:
    t = norm(text).replace("×", "*").replace("·", "*").replace("÷", "/").replace("[", "(").replace("]", ")")
    t = t.replace("{", "(").replace("}", ")")
    return re.sub(r"\s+", "", t)


def _whole_equation(sq: str, text: str) -> bool:
    """The step writes this equation, and not as the tail or head of a longer one:
    "x² − 3x = 10" is not "−3x = 10", and "3x = 2x²" is not "3x = 2x"."""
    t, at = _squash(re.sub(r"\.(?=\s)", " ; ", text)), -1  # "= 29. 2x = 24": a full stop, not 29.2
    while (at := t.find(sq, at + 1)) >= 0:
        before, after = t[at - 1:at], t[at + len(sq):at + len(sq) + 2]
        if not re.match(r"[\d+\-*/^²³⁰¹⁴-⁹%√]", before) and not re.match(r"[\d+\-*/^²³⁰¹⁴-⁹⁻%]|\.\d", after):
            return True
    return False


def _side(a: Fraction, b: Fraction, var: str) -> str:
    if a == 0:
        return _q(b).replace("-", "−")
    head = "" if abs(a) == 1 else _q(abs(a)) if a.denominator == 1 else f"({_q(abs(a))})"
    s = ("−" if a < 0 else "") + head + var
    return s + (f" {'+' if b > 0 else '−'} {_q(abs(b))}" if b else "")


def _solve_equation(p: dict, c: SceneCtx) -> dict:
    raw = str(p.get("equation") or "").strip()
    sq = _squash(raw)
    if sq.count("=") != 1:
        raise SceneError("the equation must have one = sign")
    if re.search(r"\dx\d", sq):
        raise SceneError("the equation must have a letter; 3 x 3 is a times sum")
    letters = set(re.findall(r"[a-z]", sq))
    if len(letters) != 1:
        raise SceneError("the equation must have exactly one letter")
    if len(sq) > 32:
        raise SceneError("the equation must be at most 32 characters")
    var = letters.pop()
    if c.text and not _whole_equation(sq, c.text):
        raise SceneError("the equation must be written in the step exactly as given")
    ls, rs = sq.split("=")
    (a1, b1), (a2, b2) = _Linear(ls, var).read(), _Linear(rs, var).read()
    if a1 == a2:
        raise SceneError("the equation must have exactly one answer")
    x = (b2 - b1) / (a1 - a2)
    L0, R0 = (a1, b1), (a2, b2)

    shown = re.sub(r"(?<=[\w)])([-+=])", r" \1 ", sq).replace("*", " × ").replace("-", "−")
    lines: list[str] = [shown]
    steps = [f"Solve {shown}. We want the {var} that makes both sides equal."]

    def eqn(flip: bool) -> str:
        lhs, rhs = _side(a1, b1, var), _side(a2, b2, var)
        return f"{rhs} = {lhs}" if flip else f"{lhs} = {rhs}"

    def show(text: str, say: str) -> None:
        lines.append(text)
        steps.append(f"{say}: {text}.")

    den = math.lcm(*(v.denominator for v in (a1, b1, a2, b2)))
    if den > 1:
        a1, b1, a2, b2 = a1 * den, b1 * den, a2 * den, b2 * den
        show(eqn(False), f"Multiply both sides by {den} to clear the fractions")
    elif eqn(False).replace(" ", "") != shown.replace(" ", ""):
        show(eqn(False), "Open the brackets and add like terms on each side")
    flip = False
    if a1 < a2:  # keep the letter positive: gather it on the right, then read right to left
        a1, b1, a2, b2, flip = a2, b2, a1, b1, True
    if a2 != 0:
        t = _side(abs(a2), F(0), var)
        verb, on = ("Take away", "from") if a2 > 0 else ("Add", "to")
        a1, a2 = a1 - a2, F(0)
        show(eqn(flip), f"{verb} {t} {on} both sides")
    if b1 != 0:
        (verb, on), t = ("Take away", "from") if b1 > 0 else ("Add", "to"), _q(abs(b1))
        b1, b2 = F(0), b2 - b1
        show(eqn(flip), f"{verb} {t} {on} both sides")
    if a1 != 1:
        k = a1
        a1, b2 = F(1), b2 / k
        show(f"{var} = {_side(F(0), b2, var)}", f"Divide both sides by {_q(k)}")
    elif flip:
        show(f"{var} = {_side(F(0), b2, var)}", "Write the letter first")
    both = L0[0] * x + L0[1]
    steps.append(f"Check: put {var} = {_side(F(0), x, var)} in both sides. Left = {_q(both)}, right = {_q(R0[0] * x + R0[1])}. They match.")

    # A scale the student can try values on; the answer is always on the slider when it is whole.
    sliders, tr = [], 0
    if x.denominator == 1 and abs(x) <= 60:
        lo, hi = (0, max(10, 10 * math.ceil((int(x) + 1) / 10))) if x >= 0 else (10 * math.floor((int(x) - 1) / 10), 10)
        tr = _int(p, "try", lo, hi, 0 if x != 0 else 1)
        sliders = [_slider("try", f"Try {var} =", lo, hi, tr)]
    lv, rv = L0[0] * tr + L0[1], R0[0] * tr + R0[1]
    d = Draw()
    top = len(lines) * 1.5
    for i, line in enumerate(lines):
        last = i == len(lines) - 1
        d.label(i, (0, top - i * 1.5), line, fs=15, anchor="start", color="green" if last else None)
    cx, cy = 15.0, top - 1.5
    if sliders:
        tilt = 0.0 if lv == rv else 0.7 if rv > lv else -0.7
        col = "green" if lv == rv else "orange"
        d.poly(0, [(cx, cy), (cx - 0.7, cy - 1.7), (cx + 0.7, cy - 1.7)], fill="muted", op=0.5, color="none")
        d.seg(0, (cx - 3, cy + tilt), (cx + 3, cy - tilt), w=4, color=col)
        for sx, v, name in ((-3, lv, "left"), (3, rv, "right")):
            y = cy + (tilt if sx < 0 else -tilt)
            d.poly(0, _rect(cx + sx - 1.2, y + 0.1, cx + sx + 1.2, y + 1.3), fill="blue" if sx < 0 else "purple", op=0.25)
            d.label(0, (cx + sx, y + 0.7), _side(F(0), v, var), fs=14)
            d.label(0, (cx + sx, cy - 2.4), name, fs=11, color="muted")
        d.label(0, (cx, cy - 3.5), f"{var} = {tr}: " + ("balanced!" if lv == rv else "not equal yet"), fs=13, color=col)
    vals = d.values(bbox=[-0.8, min(0.6, cy - 4.3), 19.8 if sliders else 14, top + 1.0])
    return _out({"equation": raw, **({"try": tr} if sliders else {})}, {**vals, "x": _q(x), "var": var, "balanced": lv == rv}, steps, sliders,
                [_claim("the answer makes both sides equal", L0[0] * x + L0[1] == R0[0] * x + R0[1]),
                 _claim("the last line is the answer", b2 == x)])


# --- Percent of, increase, decrease, going back, and one number as a percent --------------------

_PC_KINDS = ("of", "increase", "decrease", "before_increase", "before_decrease", "express")


def _percent_change(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "of").strip().lower().replace(" ", "_").replace("-", "_")
    if kind not in _PC_KINDS:
        raise SceneError(f"kind must be one of {', '.join(_PC_KINDS)}")
    if kind.startswith("before") and (c.cls or 8) < 7:
        raise SceneError("going back to the original amount is for Classes 7-10")
    cur = "₹" if str(p.get("unit") or "").strip().lower() in {"₹", "rs", "rs.", "rupees", "rupee", "inr"} else ""
    m = lambda v: f"{cur}{nf(v)}"  # noqa: E731
    me = lambda v: eq(v).replace(" ", f" {cur}", 1)  # noqa: E731
    d = Draw()
    W = 10.0

    if kind == "express":
        whole, part = _number(p, "whole", 1, 10**7), _number(p, "part", 0, 10**7)
        if part > 2 * whole:
            raise SceneError("part must be at most twice the whole")
        pc = part / whole * 100
        w = float(part / whole) * W
        d.poly(0, _rect(0, 2, W, 3), fill="muted", op=0.12, color="muted")
        d.label(0, (W / 2, 3.5), f"whole: {m(whole)} = 100%", fs=13)
        d.poly(1, _rect(0, 0.4, max(w, 0.02), 1.4), fill="blue", op=0.4)
        d.label(1, (max(w, 1.6) / 2, -0.1), f"part: {m(part)}", fs=13, color="blue")
        d.label(2, (max(w, 1.2) / 2, 0.9), f"{nf(pc)}%", fs=14)
        steps = [f"The whole is {m(whole)}. That is 100%.", f"The part is {m(part)}. As a fraction of the whole it is {nf(part)}/{nf(whole)}.",
                 f"Multiply by 100: {nf(part)}/{nf(whole)} × 100 {eq(pc)}. So it is {'' if nf(pc) == _q(pc) else 'about '}{nf(pc)}%."]
        sl = []
        if whole.denominator == part.denominator == 1 and whole <= 1000 and part <= whole:
            sl = [_slider("part", "Part", 0, int(whole), int(part))]
        d.see((0, -0.6), (max(W, w), 4.1))
        return _out({"kind": kind, "part": _plain(part), "whole": _plain(whole), "unit": cur}, {**d.values(pad=0.06), "result": nf(pc)}, steps, sl,
                    [_claim("percent of the whole gives the part", pc * whole / 100 == part)], "One number as a percent of another")

    amount = _number(p, "amount", 0.01, 10**8)
    pc = _number(p, "percent", 0, 300)
    down = kind.endswith("decrease")
    if down and pc >= 100:
        raise SceneError("a decrease must be less than 100%")
    if kind == "of":
        base, final = amount, amount * pc / 100
        share = final
    elif kind in ("increase", "decrease"):
        base = amount
        share = base * pc / 100
        final = base - share if down else base + share
    else:
        final = amount
        base = final * 100 / (100 - pc if down else 100 + pc)
        share = abs(base - final)
    back = kind.startswith("before")
    after = 100 - pc if down else 100 + pc
    top = max(F(100), after if kind != "of" else pc)
    k = W / float(top)
    s_base = 3 if back else 0
    d.poly(s_base, _rect(0, 2, 100 * k, 3), fill="blue", op=0.25)
    d.label(s_base, (50 * k, 2.5), m(base), fs=14)
    if back:
        d.poly(0, _rect(0, 2, 100 * k, 3), fill="none", color="blue", dash=True)
        d.label(0, (50 * k, 2.5), "?", fs=16, color="red", until=3)
    d.label(0, (50 * k, 3.5), "100%", fs=12, color="muted")
    if kind == "of":
        d.poly(1, _rect(0, 0.3, max(float(pc) * k, 0.02), 1.3), fill="orange", op=0.5)
        d.label(1, (max(float(pc) * k, 1.4) / 2, -0.2), f"{nf(pc)}%", fs=12, color="muted")
        d.label(2, (max(float(pc) * k, 1.4) / 2, 0.8), m(share), fs=14)
        steps = [f"The whole is {m(base)}. That is 100%.", f"{nf(pc)}% means {nf(pc)} out of every 100, so {nf(pc)}/100.",
                 f"{nf(pc)}% of {m(base)} = {nf(pc)}/100 × {nf(base)} {me(share)}."]
        title = "Percent of an amount"
    else:
        a, b = (after, F(100)) if down else (F(100), after)
        s_part = 0 if back else 1
        d.poly(s_part, _rect(float(a) * k, 0.3, float(b) * k, 1.3), fill="red" if down else "green", op=0.35, dash=True)
        d.label(s_part, (float(a + b) / 2 * k, -0.2), f"{'−' if down else '+'}{nf(pc)}%", fs=12, color="red" if down else "green")
        d.poly(1 if back else 3, _rect(0, 0.3, float(a) * k, 1.3), fill="orange", op=0.45)
        d.label(1 if back else 3, (float(a) / 2 * k, 0.8), f"{m(final)} = {nf(after)}%", fs=14)
        word = "decrease" if down else "increase"
        if back:
            one = final / after
            steps = [f"The amount before the {word} is 100%. We do not know it yet.",
                     f"After a {nf(pc)}% {word} it is 100% {'−' if down else '+'} {nf(pc)}% = {nf(after)}%. That is {m(final)}.",
                     f"So 1% = {m(final)} ÷ {nf(after)} {me(one)}.",
                     f"100% = {m(final)} × 100 ÷ {nf(after)} {me(base)}. That was the amount before."]
            title = "Find the amount before the change"
        else:
            steps = [f"Start with {m(base)}. That is 100%.", f"The {word} is {nf(pc)}% of it.",
                     f"{nf(pc)}% of {m(base)} = {nf(pc)}/100 × {nf(base)} {me(share)}.",
                     f"{'Take it away' if down else 'Add it'}: {m(base)} {'−' if down else '+'} {m(share)} {me(final)}."]
            title = f"Percent {word}"
    d.see((0, -0.6), (W, 4.0))
    sl = []
    if pc.denominator == 1:
        sl.append(_slider("percent", "Percent", 1 if pc else 0, 90 if down and pc <= 90 else 99 if down else 100 if pc <= 100 else 300, int(pc)))
    if amount.denominator == 1 and amount >= 10:
        n = int(amount)
        st = 10 ** max(0, len(str(n)) - 2)
        while n % st:
            st //= 10
        lo = st * (n // st % 10 or 10) if st > 1 else 1
        sl.append(_slider("amount", "Amount", min(lo, n), max(2 * n - min(lo, n), n), n, st))
    good = base * after / 100 == final if kind != "of" else base * pc / 100 == final
    return _out({"kind": kind, "amount": _plain(amount), "percent": _plain(pc), "unit": cur},
                {**d.values(pad=0.06), "result": nf(base if back else final), "share": nf(share)}, steps, sl,
                [_claim("percent worked out both ways agrees", good)], title)


# --- Rounding -----------------------------------------------------------------------------------

_PLACES = {10: "ten", 100: "hundred", 1000: "thousand", 10_000: "ten thousand", 100_000: "lakh"}


def implied_number(text: str, to: int) -> int | None:
    """"The choices are 2,300 and 2,400 ... the distance is 46 steps. 2,300 is the nearest hundred"
    is about 2346, though the step never writes it. None unless the words settle it."""
    t = norm(text)
    ans = {int(x or y) for x, y in re.findall(r"(\d+) is the nearest|\b(?:down|up) to (\d+)", t)}
    away = {int(x or y) for x, y in re.findall(r"distance is (?:only )?(\d+)|(\d+) (?:steps|away)", t)}
    if len(ans) != 1 or len(away) != 1:
        return None
    a, d = ans.pop(), away.pop()
    have = _numbers(t)
    if a % to or not 0 < d <= to // 2:
        return None
    up, down = str(a + to) in have, str(a - to) in have
    if up == down:
        return None
    return a + d if up else a - d


def _round_number(p: dict, c: SceneCtx) -> dict:
    n = int(_whole(p, "number", 1, 99_999_999))
    to = int(_whole(p, "to", 10, 100_000))
    if to not in _PLACES:
        raise SceneError("to must be 10, 100, 1000, 10000 or 100000")
    lo = n // to * to
    hi, mid = lo + to, lo + to // 2
    if c.text:
        if str(n) not in _numbers(c.text) and n != implied_number(c.text, to):
            raise SceneError("numbers do not match the step text")
    ans = lo if n < mid else hi
    W = 10.0
    X = lambda v: (v - lo) / to * W  # noqa: E731
    d = Draw()
    d.seg(0, (0, 0), (W, 0), w=3, color="muted")
    for i in range(11):
        h = 0.45 if i in (0, 5, 10) else 0.2
        d.seg(0, (i, -h), (i, h), w=2, color="muted")
    d.label(0, (0, -1.0), str(lo), fs=14)
    d.label(0, (W, -1.0), str(hi), fs=14)
    d.add("arrow", 0, a=(X(n), 2.0), b=(X(n), 0.25), color="orange", w=3)
    d.label(0, (X(n), 2.4), str(n), fs=16, color="orange")
    d.label(1, (W / 2, -1.0), f"halfway {mid}", fs=12, color="purple")
    d.seg(1, (W / 2, -0.6), (W / 2, 0.6), w=3, color="purple")
    if n > lo:
        d.seg(2, (0, 0.8), (X(n), 0.8), w=3, color="blue")
    d.seg(2, (X(n), 0.8), (W, 0.8), w=3, color="green")
    d.label(2, (0, 1.3), f"{n - lo} away", fs=12, color="blue", anchor="start")
    d.label(2, (W, 1.3), f"{hi - n} away", fs=12, color="green", anchor="end")
    d.add("circle", 3, c=(X(ans), 0), r=0.4, fill="orange", color="orange", w=3)
    d.see((-0.8, -1.8), (W + 0.8, 3.0))
    why = f"{n} is exactly halfway, so we round up" if n == mid else f"{n} is nearer to {ans}"
    steps = [f"{n} is between {lo} and {hi} on the number line." if n > lo else f"{n} is already a full {_PLACES[to]}.",
             f"The halfway number is {mid}.", f"{n} is {n - lo} away from {lo}, and {hi - n} away from {hi}.",
             f"{why}. To the nearest {_PLACES[to]}, {n} becomes {ans}."]
    st = 1
    while st < to // 10 and n % (st * 10) == 0:
        st *= 10
    if to > 1000:
        st = max(st, 1)
    return _out({"number": n, "to": to}, {**d.values(pad=0.03), "rounded": ans, "distance": min(n - lo, hi - n), "place": _PLACES[to]}, steps,
                [_slider("number", "Number", lo, hi - st, n, st)],
                [_claim("the answer is the nearest one", abs(n - ans) == min(n - lo, hi - n))])


def _whole(p: dict, key: str, lo: int, hi: int) -> Fraction:
    x = _number(p, key, lo, hi)
    if x.denominator != 1:
        raise SceneError(f"{key} must be a whole number")
    return x


# --- Standard form --------------------------------------------------------------------------------


def _digits(m: Fraction, power: int) -> str:
    """m × 10^power written out in full, exactly."""
    x = m * F(10) ** power
    k = 0
    while (x * 10**k).denominator != 1:
        k += 1
        if k > 20:
            raise SceneError("the number must end")
    s = str(int(x * 10**k))
    if not k:
        return s
    s = s.rjust(k + 1, "0")
    return f"{s[:-k]}.{s[-k:]}"


def _standard_form(p: dict, c: SceneCtx) -> dict:
    if p.get("number") is not None and p.get("mantissa") is None:
        x = _number(p, "number", 0, 10**15)
        if x <= 0:
            raise SceneError("number must be more than 0")
        k = 0
        while x >= 10:
            x, k = x / 10, k + 1
        while x < 1 and k > -13:
            x, k = x * 10, k - 1
        m, power = x, k
    else:
        m, power = _number(p, "mantissa", 0, 10), int(_whole(p, "power", -12, 14))
    if not 1 <= m < 10:
        raise SceneError("mantissa must be from 1 up to 10")
    if not -12 <= power <= 14:
        raise SceneError("power must be -12 to 14")
    ms = _digits(m, 0)
    if len(ms) > 7:
        raise SceneError("mantissa must have at most 6 digits")
    full = _digits(m, power)
    form = f"{ms} × 10{str(power).translate(_SUP)}"
    if c.text and full not in _numbers(c.text) and f"10{str(power).translate(_SUP)}" not in c.text:
        raise SceneError("the number must be written in the step")
    whole, _, frac = full.partition(".")
    ds = whole + frac
    pt = len(whole)  # the point sits before digit index pt
    first = next(i for i, ch in enumerate(ds) if ch != "0")
    new = first + 1
    d = Draw()
    for i, ch in enumerate(ds):
        on = first <= i < first + len(ms.replace(".", ""))
        d.label(0, (i + 0.5, 0), ch, fs=17 if len(ds) <= 13 else 14, color="blue" if on else None)
    d.add("circle", 0, c=(pt, -0.45), r=0.11, fill="red", color="red", op=1)
    d.add("circle", 1, c=(new, -0.45), r=0.13, fill="green", color="green", op=1)
    sgn = 1 if new > pt else -1
    for i in range(abs(new - pt)):
        mid = pt + sgn * (i + 0.5)
        d.add("arc", 2, c=(mid, -0.75), r=0.45, **{"from": 180, "to": 360} if sgn > 0 else {"from": 360, "to": 180}, color="orange")
        d.label(2, (mid, -1.6), str(i + 1), fs=11, color="orange")
    mid_x = len(ds) / 2
    d.label(3, (mid_x, -2.9), form, fs=20, color="green")
    d.see((min(-0.3, mid_x - 4), 1.0), (max(len(ds) + 0.3, mid_x + 4), -3.8))
    n = abs(power)
    pl = "place" if n == 1 else "places"
    steps = [f"The number is {full}. The red dot is the decimal point.",
             f"Put the point just after the first digit that is not 0: {ms}.",
             f"The point moves {n} {pl} to the {'left' if power > 0 else 'right'}." if n else "The point does not need to move.",
             (f"A big number has a positive power: {form}." if power > 0 else f"A number smaller than 1 has a negative power: {form}." if power < 0
              else f"No moves means power 0, and 10⁰ = 1: {form}.")]
    return _out({"mantissa": _plain(m), "power": power}, {**d.values(pad=0.03), "full": full, "form": form}, steps,
                [_slider("power", "Power of 10", min(-9, power), max(9, power), power)],
                [_claim("moving the point back gives the number", F(full) == m * F(10) ** power), _claim("places moved = power", pt - new == power)])


# --- Recurring decimals ------------------------------------------------------------------------------


def _recurring_decimal(p: dict, c: SceneCtx) -> dict:
    whole = int(_whole(p, "whole", 0, 99)) if p.get("whole") is not None else 0
    fixed, rep = str(p.get("fixed") or ""), str(p.get("repeat") if p.get("repeat") is not None else "")
    if not re.fullmatch(r"\d{0,2}", fixed) or not re.fullmatch(r"\d{1,3}", rep) or not int(rep):
        raise SceneError("repeat must be 1-3 digits and fixed 0-2 digits")
    if c.text and f"{whole}.{fixed}{rep}" not in norm(c.text):
        raise SceneError("the decimal must be written in the step")
    k, n = len(fixed), len(rep)
    tail = (rep * 6)[: 3 if n == 1 else 2 * n]
    dots = lambda head, f="": f"{head}.{f}{tail}…"  # noqa: E731
    x = F(whole) + (F(int(fixed)) if fixed else F(0)) / 10**k + F(int(rep), 10**k * (10**n - 1))
    shift, big = 10**k, 10 ** (k + n)
    low = int(f"{whole}{fixed}")
    high = int(f"{whole}{fixed}{rep}")
    c1 = "x" if shift == 1 else f"{shift}x"
    lines = [f"x = {dots(whole, fixed)}"]
    steps = [f"Let x = {dots(whole, fixed)} The digit{'s' if n > 1 else ''} {rep} repeat{'' if n > 1 else 's'} for ever."]
    if k:
        lines.append(f"{shift}x = {dots(low)}")
        steps.append(f"Multiply by {shift} so only the repeating part is after the point: {shift}x = {dots(low)}")
    lines.append(f"{big}x = {dots(high)}")
    steps.append(f"Multiply {'x ' if k else ''}by {big} to move one full repeat past the point: {big}x = {dots(high)}")
    diff = big - shift
    lines.append(f"{big}x − {c1} = {high} − {low}")
    steps.append(f"Subtract. The repeating tails cancel: {diff}x = {high} − {low} = {high - low}.")
    lines.append(f"{diff}x = {high - low}")
    raw, simp = f"{high - low}/{diff}", _q(x)
    lines.append(f"x = {raw}" + (f" = {simp}" if simp != raw else ""))
    steps.append(f"Divide by {diff}: x = {raw}" + (f" = {simp}." if simp != raw else "."))
    d = Draw()
    top = len(lines) * 1.4
    at = [*range(len(lines) - 2), len(lines) - 3, len(lines) - 2]
    for i, (line, s) in enumerate(zip(lines, at)):
        d.label(s, (0, top - i * 1.4), line, fs=17, anchor="start", color="green" if i == len(lines) - 1 else None)
    sl = [_slider("repeat", "Repeating digit", 1, 9, int(rep))] if n == 1 and not k else []
    return _out({"whole": whole, "fixed": fixed, "repeat": int(rep) if sl else rep}, {**d.values(bbox=[-0.6, 0.5, 14, top + 1.0]), "fraction": simp}, steps, sl,
                [_claim("the fraction is exact", F(high - low, diff) == x)])


# --- Comparing big numbers ---------------------------------------------------------------------------

_COLS = ["ones", "tens", "hundreds", "thousands", "ten thousands", "lakhs", "ten lakhs", "crores"]
_HEADS = ["O", "T", "H", "Th", "TTh", "L", "TL", "C"]


def _compare_numbers(p: dict, c: SceneCtx) -> dict:
    a, b = int(_whole(p, "a", 0, 99_999_999)), int(_whole(p, "b", 0, 99_999_999))
    if a == b or max(a, b) < 10:
        raise SceneError("a and b must be different, and one must have 2 or more digits")
    sa, sb = str(a), str(b)
    n = max(len(sa), len(sb))
    pa, pb = sa.rjust(n), sb.rjust(n)
    i = next(j for j in range(n) if pa[j] != pb[j])
    place = _COLS[n - 1 - i]
    d = Draw()
    for j in range(n):
        d.label(0, (j + 0.5, 2.9), _HEADS[n - 1 - j], fs=12, color="muted")
        for row, s, col in ((1.4, pa, "blue"), (0, pb, "purple")):
            d.poly(0, _rect(j, row, j + 1, row + 1.1), fill=col, op=0.08, color="muted")
            if s[j] != " ":
                d.label(0, (j + 0.5, row + 0.55), s[j], fs=18)
    d.poly(2, _rect(i, -0.1, i + 1, 2.6), fill="orange", op=0.3, color="orange", w=3)
    big = a if a > b else b
    row = 1.4 if a > b else 0
    d.poly(3, _rect(-0.1, row - 0.02, n + 0.1, row + 1.12), fill="green", op=0.12, color="green", w=3)
    d.label(3, (n / 2, -0.8), f"{a} {'>' if a > b else '<'} {b}", fs=17, color="green")
    d.see((n / 2 - 4, 3.4), (n / 2 + 4, -1.4))
    if len(sa) != len(sb):
        s1 = f"{a} has {len(sa)} digits and {b} has {len(sb)} digits. More digits means a bigger number."
        s2 = f"Only {big} has a digit in the {place} place."
    else:
        s1 = f"Both have {n} digits, so compare from the left, one place at a time."
        s2 = f"The first place that is different is {place}: {pa[i]} and {pb[i]}."
    steps = [f"Write {a} and {b} in the same place columns.", s1, s2, f"So {big} is bigger: {a} {'>' if a > b else '<'} {b}."]
    return _out({"a": a, "b": b}, {**d.values(pad=0.03), "bigger": big}, steps, [],
                [_claim("the bigger number wins at the first different place", (pa[i].strip() or "0") > (pb[i].strip() or "0") if a > b else (pb[i].strip() or "0") > (pa[i].strip() or "0"))])


R = register
R("solve_equation", _solve_equation, 6, 10, title="Solve the equation step by step",
  guide="{equation: copied exactly from the step, e.g. '7(x+7) = 4(3x+16)' or '(x+7)/4 = (3x+16)/7'}: any linear equation in one letter "
        "(brackets, fractions, letter on both sides), solved line by line, with a scale to try values")
R("percent_change", _percent_change, 5, 10, grounded=("amount", "percent", "part", "whole"), title="Percent",
  guide="{kind: of|increase|decrease (percent, amount = the start) | before_increase|before_decrease (percent, amount = the END amount; finds the original, "
        "marked or cost price) | express (part, whole: as a percent), unit: '₹' or ''}: discount, profit, loss, tax, marks")
R("round_number", _round_number, 3, 8, title="Rounding on the number line",
  guide="{number, to: 10|100|1000|10000|100000}: round to the nearest ten, hundred, thousand")
R("standard_form", _standard_form, 7, 10, title="Standard form",
  guide="{number: '149600000' or '0.00005'} or {mantissa, power}: move the decimal point, count places, write m × 10ⁿ")
R("recurring_decimal", _recurring_decimal, 8, 10, title="Recurring decimal to fraction",
  guide="{whole, fixed: digits that do not repeat or '', repeat: digits that repeat}, e.g. 0.1666… is {whole:0, fixed:'1', repeat:'6'}: change to a fraction")
R("compare_numbers", _compare_numbers, 2, 8, grounded=("a", "b"), title="Which number is bigger?",
  guide="{a, b up to 8 digits}: compare two whole numbers place by place from the left")


# --- Pictures found by code ------------------------------------------------------------------------------

_EQ_PART = r"(?:\d+(?:\.\d+)?|(?<![a-z])[a-z](?![a-z])|[()+*/-]|\s)+"


def lists_factors(text: str, n: int, fs: list[int]) -> bool:
    """The step lists every prime factor in order: "484 = 2 × 2 × 11 × 11", "484 ... are 2, 2, 11, 11"."""
    listed = r"[\s*×,()]+(?:times\s+|and\s+)?".join(map(str, fs))
    return re.search(rf"(?<!\d){n}\b(?:(?!\d).){{0,40}}\(?{listed}(?!\d)", norm(text)) is not None


def _candidates(text: str):
    """Requests these templates could answer, read straight from the step's words."""
    t = re.sub(r"(?<=\d)\s*x\s*(?=\d)", " * ", norm(text)).replace("×", "*").replace("÷", "/")
    for m in re.finditer(r"(\d+)\.(\d{2,9})\s*(?:\.\.\.|…)", t):
        ds = m.group(2)
        found = next(((f, r) for f in range(3) for r in range(1, 4) if len(ds) >= f + 2 * r
                      and all(ds[i] == ds[f + (i - f) % r] for i in range(f, len(ds)))), None)
        if found:
            f, r = found
            yield "recurring_decimal", {"whole": int(m.group(1)), "fixed": ds[:f], "repeat": ds[f:f + r]}
    for m in re.finditer(rf"({_EQ_PART})=({_EQ_PART})", t):
        ls, rs = m.group(1).strip(), m.group(2).strip()
        rs = re.sub(r"\s*[-+*/(]+$", "", rs)
        letters = set(re.findall(r"[a-z]", ls + rs))
        # "x = 5" and "a = 5 * 4" are answers, not equations to solve.
        unit = not re.search(r"[a-z]", ls) and letters <= set("mglsh")  # "= 20.25 m" is metres
        if len(letters) == 1 and not unit and not re.fullmatch(r"[a-z]", ls) and not re.fullmatch(r"[a-z]", rs):
            yield "solve_equation", {"equation": f"{ls} = {rs}"}
    place = {"ten": 10, "hundred": 100, "thousand": 1000, "ten thousand": 10_000, "lakh": 100_000}
    whole = list(dict.fromkeys(int(x) for x in re.findall(r"(?<![\d./])\d+(?![\d/]|\.\d)", t)))
    for m in re.finditer(r"nearest (ten thousand|ten|hundred|thousand|lakh)", t):
        to = place[m.group(1)]
        near = [n for n in whole if n > to // 10 and n % to]
        implied = implied_number(text, to)
        if implied and implied not in near:
            near = [implied]  # any other number here is a digit or a distance
        for n in near[:4]:
            yield "round_number", {"number": n, "to": to}
    for m in re.finditer(r"(\d+(?:\.\d+)?)\s*\*\s*10([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)", t):
        power = m.group(2).translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))
        if re.fullmatch(r"-?\d+", power):
            yield "standard_form", {"mantissa": m.group(1), "power": power}
    if re.search(r"prime factor|factors? (?:are|is|of)|square root|cube root|√", t):
        for n in [n for n in whole if 10 <= n <= 10_000][:4]:
            fs, m_, f_ = [], n, 2
            while m_ > 1:
                while m_ % f_ == 0:
                    fs.append(f_)
                    m_ //= f_
                f_ += 1
            if len(fs) > 1 and lists_factors(t, n, fs):
                yield "factor_tree", {"number": n}
    cur = "₹" if re.search(r"₹|rupee|\brs\b", t) else ""
    pcs = list(re.finditer(r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:%|percent|per cent)", t))
    spans = {m.start(1) for m in pcs}
    # "100 g has 24 g": plain amounts only, in the order the step gives them
    amounts = [(m.start(), m.group()) for m in re.finditer(r"(?<![\d./])\d+(?:\.\d+)?(?![\d/]|\.\d)", t)
               if m.start() not in spans and (m.group() != "100" or t[:m.start()].endswith("₹"))]
    for pc in pcs[:3]:
        of = re.match(r"\s*of (?:₹|rs\.? ?)?(\d+(?:\.\d+)?)(?![\d/])", t[pc.end():])
        if of:
            yield "percent_change", {"kind": "of", "percent": pc.group(1), "amount": of.group(1), "unit": cur}
        for at, amt in amounts[:4]:
            for kind in ("before_decrease", "before_increase", "decrease", "increase"):
                yield "percent_change", {"kind": kind, "percent": pc.group(1), "amount": amt, "unit": cur, "_after": at}
    for pc in pcs[:3]:  # "Discount ₹288 on ₹3600 is 8%"
        q = F(pc.group(1))
        for (_, w), (_, part) in ((x, y) for x in amounts[:6] for y in amounts[:6] if x is not y):
            if 0 < F(part) < F(w) and F(part) * 100 == q * F(w):
                yield "percent_change", {"kind": "express", "part": part, "whole": w, "unit": cur}


def auto_scene(text: str, class_level: str | int | None) -> dict | None:
    """A checked picture for a worked sum the step writes out, found without the LLM. ``text`` is
    what the step teaches (not its practice question). None when nothing fits exactly."""
    from app.services.lesson_scene import build_scene_verbose
    from app.services.lesson_scene_verify import scene_problems

    from app.services.lesson_scene_explore import explore_candidates

    t = norm(text)
    for name, params in itertools.chain(explore_candidates(text), _candidates(text)):
        after = params.pop("_after", None)
        scene, _ = build_scene_verbose({"template": name, "params": params}, class_level, text)
        if not scene or len(scene["steps"]) < 3:
            continue
        problems, fixes = scene_problems(scene, text)
        if problems or fixes:
            continue
        if after is not None:
            # The step gives the known amount first and reaches the other one later, and it must say so exactly.
            if scene["values"]["result"] not in _numbers(t[after + len(str(params["amount"])):]):
                continue
        return scene
    return None
