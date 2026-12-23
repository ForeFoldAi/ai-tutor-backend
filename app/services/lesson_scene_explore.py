"""Things to explore: interactives for maths *ideas* and puzzles, not only worked sums.

Added 2026-12-22. The Locker Puzzle (Class 8) was explained with a fixed flow chart, so the student
could not try it. Each scene here has a slider and is worked out in code for every slider position.
``values["sliderStep"]`` is the caption the player shows while the student moves the slider.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, register
from app.services.lesson_scene_prims import Draw, dist, eq, nf, polar
from app.services.lesson_scene_solve import _SUP, _number, _numbers, _out, _plain, _rect
from app.services.lesson_scene_verify import norm

F = Fraction


def _list(xs, last: str = "and") -> str:
    xs = [str(x) for x in xs]
    return xs[0] if len(xs) == 1 else f"{', '.join(xs[:-1])} {last} {xs[-1]}"


def _factors(n: int) -> list[int]:
    return [f for f in range(1, n + 1) if n % f == 0]


# --- The locker puzzle ----------------------------------------------------------------------


def _toggle_lockers(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "count", 9, 100)
    who = _int(p, "person", 1, n, min(4, n))

    def is_open(locker: int, people: int) -> bool:
        return sum(1 for q in range(1, people + 1) if locker % q == 0) % 2 == 1

    cols = 10 if n > 36 else math.ceil(math.sqrt(n * 1.5))
    rows = math.ceil(n / cols)
    d = Draw()
    grid = {"cols": cols, "rows": rows}
    d.add("cells", 0, **grid, on=list(range(1, n + 1)), fill="muted", op=0.18, color="muted", w=1)
    for s, people in enumerate((1, 2, 3, who)):
        end = {} if s == 3 else {"until": s + 1}
        d.add("cells", s, **grid, on=[i for i in range(1, n + 1) if is_open(i, people)], fill="green", op=0.55, color="none", **end)
        if s:
            d.add("cells", s, **grid, on=list(range(people, n + 1, people)), fill="none", color="orange", w=2.5, **end)
    d.add("cells", 0, **grid, on=list(range(1, n + 1)), fill="none", color="none", numbers=True, fs=9 if n > 36 else 12)
    d.see((0, 0), (cols, rows))
    left = [i for i in range(1, n + 1) if is_open(i, who)]
    if who == n:
        shown = left if len(left) <= 10 else left[:10]
        last = f"All {n} people have passed. Open lockers: {', '.join(map(str, shown))}. What is special about these numbers?"
    else:
        last = f"After person {who}, {len(left)} lockers are open. Move the slider to send the next person."
    steps = [f"Green means open. Person 1 opens all {n} lockers.",
             "Person 2 changes every 2nd locker: 2, 4, 6 and so on. Open lockers close.",
             "Person 3 changes every 3rd locker. Locker 3 closes, but locker 6 opens again.", last]
    return _out({"count": n, "person": who}, {**d.values(pad=0.02), "open": left, "openCount": len(left), "sliderStep": 3}, steps,
                [_slider("person", "People passed", 1, n, who)],
                [_claim("in the end only square numbers are open", who != n or left == [k * k for k in range(1, math.isqrt(n) + 1)]),
                 _claim("a locker is open when it was changed an odd number of times",
                        all((sum(1 for f in _factors(i) if f <= who) % 2 == 1) == (i in left) for i in range(1, n + 1)))])


# --- Factors in pairs -----------------------------------------------------------------------


def _factor_pairs(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "number", 2, 200)
    lockers = bool(p.get("lockers")) or "locker" in c.text.lower()
    fs = _factors(n)
    k = len(fs)
    d = Draw()
    gap = 1.5
    X = [i * gap for i in range(k)]
    for x, f_ in zip(X, fs):
        d.label(0, (x, 0), str(f_), fs=15, box=True, color="blue")
    cols = ["orange", "green", "purple", "blue", "red", "orange"]
    pairs = []
    for i in range((k + 1) // 2):
        a, b = X[i], X[k - 1 - i]
        pairs.append(f"{fs[i]} × {fs[k - 1 - i]}")
        if a == b:
            d.add("circle", 1, c=(a, 0), r=0.62, fill="red", op=0.12, color="red", w=3)
            d.label(2, (a, -1.1), "no partner", fs=12, color="red")
        else:
            r = (b - a) / 2
            pts = [((a + b) / 2 - r * math.cos(t * math.pi / 16), 0.5 + 0.55 * r * math.sin(t * math.pi / 16)) for t in range(17)]
            d.add("path", 1, pts=pts, color=cols[i % 6], w=2.5)
    d.see((-1, -1.5), (max(X[-1], 4) + 1, 1.2))
    odd = k % 2 == 1
    if k == 2:
        why = f"{n} has only 2 factors, 1 and itself, so {n} is a prime number."
    elif odd:
        why = f"{fs[k // 2]} pairs with itself, so {n} has {k} factors: an odd number. That makes {n} a square number."
    else:
        why = f"Every factor has a different partner, so {n} has {k} factors: an even number."
    joined = ", ".join(pairs) if len(pairs) <= 5 else ", ".join(pairs[:4]) + " …"
    steps = [f"Factors of {n} divide it exactly: {', '.join(map(str, fs))}.", f"Join the pairs that multiply to {n}: {joined}.", why]
    if lockers:
        steps.append(f"So {k} people change locker {n}. {'Odd' if odd else 'Even'} number of changes: it ends {'open' if odd else 'closed'}.")
    return _out({"number": n, "lockers": lockers}, {**d.values(pad=0.04), "factors": fs, "howMany": k, "sliderStep": len(steps) - 1}, steps,
                [_slider("number", "Number", 2, 100 if n <= 100 else 200, n)],
                [_claim("pairs multiply to the number", all(fs[i] * fs[-1 - i] == n for i in range(k))),
                 _claim("odd count only for squares", odd == (math.isqrt(n) ** 2 == n))])


# --- Squares ------------------------------------------------------------------------------------


def _square_tiles(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "side", 1, 12)
    d = Draw()
    cols = ["blue", "orange", "green", "purple"]
    for x in range(n):
        for y in range(n):
            layer = max(x, y)
            d.poly(0, _rect(x + 0.04, y + 0.04, x + 0.96, y + 0.96), fill="blue", op=0.2, color="blue", w=1, until=1)
            d.poly(1, _rect(x + 0.04, y + 0.04, x + 0.96, y + 0.96), fill=cols[layer % 4], op=0.5, color="white", w=1)
    for i in range(n):
        d.label(1, (-0.55, i + 0.5), f"+{2 * i + 1}" if i else "1", fs=11 if n > 8 else 13, color=cols[i % 4])
    d.label(0, (n / 2, -0.5 * max(1, n / 6)), f"side {n}", fs=13)
    d.see((-1.6, -0.9 * max(1, n / 6)), (n + 1.6, n + 0.3))
    odd = [2 * i + 1 for i in range(n)]
    shown = " + ".join(map(str, odd)) if n <= 6 else f"1 + 3 + 5 + … + {odd[-1]}"
    steps = [f"This square has {n} rows of {n} tiles: {n} × {n} = {n * n}.",
             f"Build it in layers from the corner: {shown} = {n * n}." if n > 1 else "One tile is the smallest square: 1 × 1 = 1.",
             f"So the first {n} odd numbers add up to {n}² = {n * n}." if n > 1 else "The first odd number is 1, and 1² = 1.",
             f"Going back: {n * n} tiles make a square of side {n}, so √{n * n} = {n}."]
    return _out({"side": n}, {**d.values(pad=0.02), "square": n * n, "odds": odd, "sliderStep": 2}, steps, [_slider("side", "Side", 1, 12, n)],
                [_claim("odd numbers add to the square", sum(odd) == n * n)])


def _last_digit(p: dict, c: SceneCtx) -> dict:
    n, pw = _int(p, "number", 1, 99), _int(p, "power", 2, 3, 2)
    e = n % 10
    word, sup = ("square", "²") if pw == 2 else ("cube", "³")
    ends = [k ** pw % 10 for k in range(10)]
    d = Draw()
    for k in range(10):
        on = k == e
        for y, v, col in ((2, k, "blue"), (0, ends[k], "green")):
            d.poly(0, _rect(k, y, k + 0.9, y + 0.9), fill=col, op=0.12, color="muted", w=1)
            d.label(0, (k + 0.45, y + 0.45), str(v), fs=16)
        if on:
            d.poly(0, _rect(k, 2, k + 0.9, 2.9), fill="orange", op=0.35, color="orange", w=3)
            d.add("arrow", 1, a=(k + 0.45, 1.9), b=(k + 0.45, 1.05), color="orange", w=3)
            d.poly(1, _rect(k, 0, k + 0.9, 0.9), fill="orange", op=0.35, color="orange", w=3)
    d.label(0, (4.95, 3.4), "number ends in", fs=13, color="blue")
    d.label(0, (4.95, -0.5), f"its {word} ends in", fs=13, color="green")
    d.label(2, (4.95, -1.4), f"{n}{sup} = {n ** pw}", fs=18, color="orange")
    d.see((0, 3.8), (10, -1.9))
    never = [k for k in range(10) if k not in ends]
    steps = [f"Only the last digit matters. {n} ends in {e}.", f"{' × '.join([str(e)] * pw)} = {e ** pw}, which ends in {ends[e]}.",
             f"So {n}{sup} must end in {ends[e]}. Check: {n}{sup} = {n ** pw}.",
             f"Look along the bottom row: no square ends in {_list(never, 'or')}." if never else "Look along the bottom row: a cube can end in any digit."]
    return _out({"number": n, "power": pw}, {**d.values(pad=0.02), "result": n ** pw, "ends": ends[e], "sliderStep": 2}, steps,
                [_slider("number", "Number", 1, 99, n)], [_claim("last digit agrees with the full product", n ** pw % 10 == ends[e])])


def _square_between(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "number", 2, 1000)
    a = math.isqrt(n)
    b = a + 1
    lo, hi = a * a, b * b
    W = 10.0
    X = lambda v: (v - lo) / (hi - lo) * W  # noqa: E731
    exact = lo == n
    d = Draw()
    d.seg(0, (0, 0), (W, 0), w=3, color="muted")
    for v, r, x in ((lo, a, 0), (hi, b, W)):
        d.add("circle", 0, c=(x, 0), r=0.22, fill="green", color="green", op=0.8)
        d.label(0, (x, -0.8), str(v), fs=16, color="green")
        d.label(0, (x, -1.6), f"{r} × {r}", fs=12, color="muted")
    if hi - lo <= 41:
        for v in range(lo + 1, hi):
            d.seg(0, (X(v), -0.12), (X(v), 0.12), color="muted")
    d.add("arrow", 1, a=(X(n), 1.6), b=(X(n), 0.3), color="orange", w=3)
    d.label(1, (X(n), 2.0), str(n), fs=17, color="orange")
    d.see((-1, 2.7), (W + 1, -2.1))
    root = F(round(math.sqrt(n) * 100), 100)
    steps = [f"Two squares next to each other: {a} × {a} = {lo} and {b} × {b} = {hi}.",
             f"{n} is exactly {a} × {a}." if exact else f"{n} is between {lo} and {hi}.",
             f"So {n} is a perfect square, and √{n} = {a}." if exact else f"So {n} is not a perfect square. √{n} is between {a} and {b}, about {nf(root)}.",
             f"Between {lo} and {hi} there are {2 * a} whole numbers, and none of them is a perfect square."]
    return _out({"number": n}, {**d.values(pad=0.02), "low": lo, "high": hi, "root": nf(root), "exact": exact, "sliderStep": 2}, steps,
                [_slider("number", "Number", 2, 200 if n <= 200 else 1000, n)],
                [_claim("the number is between the two squares", lo <= n < hi), _claim("numbers between = 2a", hi - lo - 1 == 2 * a)])


# --- Growing or shrinking by a percent again and again ----------------------------------------------

_PERIODS = ("year", "month", "day", "hour", "half-year", "bounce", "time")


def _repeated_percent(p: dict, c: SceneCtx) -> dict:
    start, rate, times = _number(p, "start", 1, 10**8), _int(p, "rate", 1, 90), _int(p, "times", 1, 6)
    kind = str(p.get("kind") or "grow").strip().lower()
    if kind not in ("grow", "shrink"):
        raise SceneError("kind must be grow or shrink")
    period = str(p.get("period") or "year").strip().lower()
    if period not in _PERIODS:
        raise SceneError(f"period must be one of {', '.join(_PERIODS)}")
    up = kind == "grow"
    f_ = F(100 + rate if up else 100 - rate, 100)
    vals = [start * f_ ** i for i in range(times + 1)]
    top = max(vals)
    d = Draw()
    H = 6.0
    for i, v in enumerate(vals):
        h = max(float(v / top) * H, 0.03)
        s = min(i, 2)
        prev = float(vals[i - 1] / top) * H if i else 0
        d.poly(s, _rect(i * 1.6, 0, i * 1.6 + 1.1, h), fill="blue" if not i else "green" if up else "orange", op=0.45)
        if i and up:
            d.poly(s, _rect(i * 1.6, prev, i * 1.6 + 1.1, h), fill="green", op=0.35, color="green")
        elif i:
            d.poly(s, _rect(i * 1.6, h, i * 1.6 + 1.1, prev), fill="none", color="red", dash=True)
        d.label(s, (i * 1.6 + 0.55, (h if up or not i else max(h, prev)) + 0.4), nf(v), fs=11)
        d.label(s, (i * 1.6 + 0.55, -0.45), "start" if not i else str(i), fs=12, color="muted")
    d.label(0, (times * 0.8 + 0.55, -1.2), f"{period} number" if period != "time" else "times", fs=11, color="muted")
    d.see((times * 0.8 - 4.5, -1.5), (times * 0.8 + 5.6, H + 0.9))
    word = "grows" if up else "shrinks"
    sign = "+" if up else "−"
    steps = [f"Start with {nf(start)}.", f"Each {period} it {word} by {rate}%. After 1 {period}: {nf(start)} × {nf(f_ * 100)}/100 {eq(vals[1])}.",
             f"The next {rate}% is taken on the new amount, not on the first one. That is why the change is different each {period}."
             if times > 1 else f"Move the slider to see what happens after more {period}s.",
             f"After {times}: {nf(start)} × (1 {sign} {rate}/100){str(times).translate(_SUP) if times > 1 else ''} {eq(vals[-1])}."]
    return _out({"start": _plain(start), "rate": rate, "times": times, "kind": kind, "period": period},
                {**d.values(pad=0.01), "result": nf(vals[-1]), "sliderStep": 3}, steps,
                [_slider("rate", "Percent each " + period, 1, 50 if rate <= 50 else 90, rate), _slider("times", "How many", 1, 6, times)],
                [_claim("step by step agrees with the power formula", vals[-1] == start * f_ ** times)])


# --- Mean as levelling out -----------------------------------------------------------------------------


def _mean_level(p: dict, c: SceneCtx) -> dict:
    raw = p.get("values")
    if not isinstance(raw, list) or not 3 <= len(raw) <= 10:
        raise SceneError("values must list 3-10 numbers")
    vals = [_number({"v": v}, "v", 0, 100_000) for v in raw]
    whole = all(v.denominator == 1 for v in vals)
    if p.get("first") is not None:
        vals[0] = _number(p, "first", 0, 100_000)
    total, k = sum(vals), len(vals)
    mean = total / k
    hi, lo = max(vals), min(vals)
    base = F(0) if hi == 0 or lo * 2 < hi else lo - (hi - lo or 1)
    span = float(hi - base) or 1.0
    Y = lambda v: float(v - base) / span * 6  # noqa: E731
    w = 1.3
    d = Draw()
    for i, v in enumerate(vals):
        x = i * w
        d.poly(0, _rect(x, 0, x + 1, max(Y(v), 0.03)), fill="blue", op=0.35)
        d.label(0, (x + 0.5, Y(v) + 0.35), nf(v), fs=12)
        if v > mean:
            d.poly(3, _rect(x, Y(mean), x + 1, Y(v)), fill="orange", op=0.6, color="orange")
        elif v < mean:
            d.poly(3, _rect(x, Y(v), x + 1, Y(mean)), fill="green", op=0.25, color="green", dash=True)
    d.seg(2, (-0.3, Y(mean)), (k * w, Y(mean)), color="red", w=3)
    d.label(2, (k * w + 0.1, Y(mean)), f"mean {nf(mean)}", fs=12, color="red", anchor="start")
    if base:
        d.label(0, (k * w / 2, -0.5), f"bars start at {nf(base)}", fs=10, color="muted")
    d.see((-0.6, -0.8), (max(k * w, 5) + 2.6, 6.9))
    over = sum(v - mean for v in vals if v > mean)
    s_add = " + ".join(nf(v) for v in vals) if k <= 6 else f"{nf(vals[0])} + {nf(vals[1])} + … + {nf(vals[-1])}"
    steps = [f"Here are {k} numbers, one bar for each.", f"Add them: {s_add} {eq(total)}.", f"Share equally among {k}: {nf(total)} ÷ {k} {eq(mean)}. This is the mean.",
             f"The orange parts above the line ({nf(over)} in all) exactly fill the green gaps below it." if over else "All the numbers are equal, so the mean is the same number."]
    out = [_plain(v) for v in vals]
    sl = []
    if whole and vals[0].denominator == 1:
        a, b = (0, int(max(hi * 2, 10))) if not base else (int(lo - (hi - lo or 1)), int(hi + (hi - lo or 1) * 2))
        if b - a <= 400:
            sl = [_slider("first", "Change the first number", max(0, a), b, int(vals[0]))]
    return _out({"values": out, **({"first": out[0]} if sl else {})}, {**d.values(pad=0.01), "mean": nf(mean), "total": nf(total), "sliderStep": 3}, steps, sl,
                [_claim("above the mean = below the mean", over == sum(mean - v for v in vals if v < mean))])


# --- A quadrilateral from its diagonals -------------------------------------------------------------------


def _diagonal_shapes(p: dict, c: SceneCtx) -> dict:
    d1, d2, ang = _number(p, "d1", 1, 20), _number(p, "d2", 1, 20), _int(p, "angle", 20, 90, 90)
    unit = str(p.get("unit") or "cm").strip().lower()
    unit = unit if unit in ("cm", "m", "mm") else "cm"
    r1, r2 = float(d1) / 2, float(d2) / 2
    tilt = -ang / 2 if d1 == d2 or ang != 90 else 0
    A, C = polar((0, 0), r1, tilt + 180), polar((0, 0), r1, tilt)
    B, D_ = polar((0, 0), r2, tilt + ang + 180), polar((0, 0), r2, tilt + ang)
    pts = [A, B, C, D_]
    same, right = d1 == d2, ang == 90
    shape = "square" if same and right else "rectangle" if same else "rhombus" if right else "parallelogram"
    ab, bc = dist(A, B), dist(B, C)
    d = Draw()
    d.poly(1, pts, fill="green", op=0.2, color="green", w=3)
    d.seg(0, A, C, color="blue", w=3)
    d.seg(0, B, D_, color="orange", w=3)
    d.add("pt", 0, at=(0, 0), color="red")
    m = max(r1, r2)
    if right:
        d.add("right", 0, at=(0, 0), a=C, b=D_, color="red")
    else:
        d.add("angle", 0, at=(0, 0), r=m * 0.22, **{"from": tilt, "to": tilt + ang}, label=f"{ang}°", color="red")
    for q, name in zip(pts, "ABCD"):
        L = math.hypot(*q) or 1
        d.label(1, (q[0] * (1 + m * 0.13 / L), q[1] * (1 + m * 0.13 / L)), name, fs=14)
    d.see((-m * 1.25, -m * 1.1), (m * 1.25, m * 1.1))
    all4 = abs(ab - bc) < 1e-9
    steps = [f"Two diagonals, {nf(d1)} {unit} and {nf(d2)} {unit}. They cut each other in half and cross at {ang}°.",
             "Join the four ends to make a quadrilateral.",
             f"All four sides are equal: {nf(ab)} {unit} each." if all4 else f"Opposite sides are equal: {nf(ab)} {unit} and {nf(bc)} {unit}.",
             f"Diagonals {'equal' if same else 'not equal'}, {'crossing at right angles' if right else 'not at right angles'}: this is a {shape}."]
    return _out({"d1": _plain(d1), "d2": _plain(d2), "angle": ang, "unit": unit}, {**d.values(pad=0.02), "shape": shape, "sliderStep": 3}, steps,
                [*([_slider("d1", "Diagonal AC", 2, 20, int(d1)), _slider("d2", "Diagonal BD", 2, 20, int(d2))] if d1.denominator == d2.denominator == 1 and min(d1, d2) >= 2 else []),
                 _slider("angle", "Angle between", 20, 90, ang)],
                [_claim("opposite sides are equal", abs(ab - dist(C, D_)) < 1e-6 and abs(bc - dist(D_, A)) < 1e-6),
                 _claim("equal sides exactly when the diagonals are perpendicular", all4 == right),
                 _claim("corner at A is a right angle exactly when the diagonals are equal",
                        (abs((B[0] - A[0]) * (D_[0] - A[0]) + (B[1] - A[1]) * (D_[1] - A[1])) < 1e-6) == same)])


# --- Same shape, different size -----------------------------------------------------------------------------


def _scale_shape(p: dict, c: SceneCtx) -> dict:
    a, b = _int(p, "base", 2, 12, 4), _int(p, "height", 2, 12, 3)
    half = _int(p, "half_steps", 1, 6, 4)  # scale in halves, so the slider can stop at 1.5
    k = F(half, 2)
    d = Draw()
    big = [(0, 0), (float(a * k), 0), (0, float(b * k))]
    x0 = -a - max(a, b) * 0.6
    small = [(x0, 0), (x0 + a, 0), (x0, b)]
    ang = math.degrees(math.atan2(b, a))
    for s, tri, col, sides in ((0, small, "blue", (F(a), F(b))), (1, big, "orange", (a * k, b * k))):
        d.poly(s, tri, fill=col, op=0.3, color=col, w=3)
        size = max(float(sides[0]), float(sides[1]))
        d.label(s, ((tri[0][0] + tri[1][0]) / 2, -0.09 * max(a, b) * max(1, float(k)) - 0.2), nf(sides[0]), fs=13)
        d.label(s, (tri[0][0] - 0.07 * max(a, b) * max(1, float(k)) - 0.2, float(sides[1]) / 2), nf(sides[1]), fs=13)
        d.add("angle", 2, at=tri[1], r=size * 0.2, **{"from": 180 - ang, "to": 180}, label=f"{ang:.0f}°", color="green")
    d.see((x0 - 1, -0.25 * max(a, b) * max(1, float(k))), (float(a * k) + 0.5, float(b * k) + 0.3))
    steps = [f"Here is a triangle with sides {a} and {b}.", f"Multiply every side by {nf(k)}: {nf(a * k)} and {nf(b * k)}.",
             "Look at the angles: they stay the same. Only the size can change.",
             "The size did not change, so the two shapes are congruent: same shape and same size." if k == 1
             else "Same shape but a different size: the shapes are similar, not congruent."]
    return _out({"base": a, "height": b, "half_steps": half}, {**d.values(pad=0.02), "scale": nf(k), "sliderStep": 3}, steps,
                [_slider("half_steps", "Size (2 = same size)", 1, 6, half)],
                [_claim("sides stay in the same ratio", F(a * k, b * k) == F(a, b))])


# --- Powers going down past zero ---------------------------------------------------------------------------


def _power_ladder(p: dict, c: SceneCtx) -> dict:
    b, pw = _int(p, "base", 2, 10), _int(p, "power", -4, 4, -2)
    d = Draw()
    ladder = list(range(4, -5, -1))
    val = lambda e: str(b ** e) if e >= 0 else f"1/{b ** -e}"  # noqa: E731
    for i, e in enumerate(ladder):
        s = 0 if e >= 1 else 2
        col = "blue" if e > 0 else "green" if e == 0 else "purple"
        d.poly(s, _rect(i, 0, i + 0.94, 1.7), fill=col, op=0.15, color=col, w=1)
        d.label(s, (i + 0.47, 1.2), f"{b}{str(e).translate(_SUP)}", fs=14, color=col)
        d.label(s, (i + 0.47, 0.5), val(e), fs=10 if b == 10 or b > 5 else 11)
        if i:
            d.add("arrow", max(s, 1), a=(i - 0.35, -0.25), b=(i + 0.35, -0.25), color="orange", w=2)
            d.label(max(s, 1), (i, -0.65), f"÷{b}", fs=10, color="orange")
    i = ladder.index(pw)
    d.poly(3, _rect(i - 0.03, -0.05, i + 0.97, 1.75), fill="none", color="red", w=3.5)
    d.see((0, 2.6), (9, -1.6))
    name = f"{b}{str(pw).translate(_SUP)}"
    many = lambda k: " × ".join([str(b)] * k)  # noqa: E731
    last = (f"{name} = {many(pw)} = {b ** pw}." if pw > 1 else f"{name} = {b}." if pw == 1 else f"{name} = 1. Any number (not 0) to the power 0 is 1." if pw == 0
            else f"{name} = 1/{b}{str(-pw).translate(_SUP) if pw < -1 else ''} = 1/{b ** -pw}. A negative power means 1 divided by the positive power.")
    if pw == -1:
        last = f"{name} = 1/{b}. A negative power means 1 divided by the positive power."
    steps = [f"{b}³ = {many(3)} = {b ** 3}.", f"Each step to the right, the power goes down by 1 and the value is divided by {b}.",
             f"Keep going past {b}¹: {b}⁰ = 1, then {b}⁻¹ = 1/{b}, then {b}⁻² = 1/{b * b}.", last]
    return _out({"base": b, "power": pw}, {**d.values(pad=0.02), "value": val(pw), "sliderStep": 3}, steps,
                [_slider("base", "Base", 2, 10, b), _slider("power", "Power", -4, 4, pw)],
                [_claim("each power is the one before divided by the base", all(F(b) ** (e + 1) / b == F(b) ** e for e in ladder))])


R = register
R("toggle_lockers", _toggle_lockers, 5, 10, title="The locker puzzle: try it",
  guide="{count: lockers and people 9-100}: the locker/toggle puzzle; the student sends people one by one and sees which stay open")
R("factor_pairs", _factor_pairs, 4, 10, title="Factors in pairs",
  guide="{number 2-200}: factors joined in pairs; why squares have an odd number of factors, primes only 2")
R("square_tiles", _square_tiles, 4, 9, title="Square numbers from tiles",
  guide="{side 1-12}: n × n tiles in layers; square numbers, 1+3+5+… = n², square root as the side")
R("last_digit", _last_digit, 6, 9, title="What digit does it end in?",
  guide="{number 1-99, power: 2|3}: last (units) digit of squares or cubes")
R("square_between", _square_between, 6, 10, title="Between two squares",
  guide="{number 2-1000}: is it a perfect square; estimate a square root; how many numbers between two squares")
R("repeated_percent", _repeated_percent, 7, 10, title="The same percent again and again",
  guide="{start, rate, times 1-6, kind: grow|shrink, period: year|month|day|hour|half-year|bounce|time}: compound interest, population, depreciation, bouncing ball")
R("mean_level", _mean_level, 5, 10, title="The mean levels everything out",
  guide="{values: [3-10 numbers]}: mean as equal sharing; what happens when one number changes")
R("diagonal_shapes", _diagonal_shapes, 6, 9, title="Shapes from their diagonals",
  guide="{d1, d2 1-20, angle 20-90, unit}: diagonals that bisect each other make a square, rectangle, rhombus or parallelogram")
R("scale_shape", _scale_shape, 7, 10, title="Same shape, different size",
  guide="{base 2-12, height 2-12, half_steps 1-6 (scale × 2)}: similar and congruent shapes, scale drawings")
R("power_ladder", _power_ladder, 6, 9, title="Powers, zero and negative powers",
  guide="{base 2-10, power -4..4}: why a⁰ = 1 and a⁻ⁿ = 1/aⁿ, dividing by the base each time")


# --- Found by code ------------------------------------------------------------------------------------------------


def explore_candidates(text: str):
    """Requests for these scenes read from the step's own words (see lesson_scene_solve.auto_scene)."""
    t = norm(text)
    nums = list(dict.fromkeys(int(x) for x in re.findall(r"(?<![\d./])\d+(?![\d/]|\.\d)", t)))
    have = set(nums)
    if "locker" in t and "toggl" in t:
        m = re.search(r"(\d+) lockers", t)
        if m:
            yield "toggle_lockers", {"count": int(m.group(1))}
    if "locker" in t and re.search(r"\bprime|exactly twice", t):
        for n in nums:  # touched exactly twice: a prime, not a square
            if 2 < n <= 100 and len(_factors(n)) == 2:
                yield "factor_pairs", {"number": n}
    if "factor" in t and not re.search(r"prime factor|factori[sz]", t):
        for n in nums:
            if 4 <= n <= 200 and set(_factors(n)) <= have and len(_factors(n)) > 2:
                yield "factor_pairs", {"number": n}
    if re.search(r"(?:last|units?|unit'?s) digit|digit in the units|\d ends in \d", t) and re.search(r"square|cube", t):
        pw = 3 if t.count("cube") > t.count("square") else 2
        for n in [n for n in nums if 10 < n <= 99] + [n for n in nums if 1 < n < 10]:
            yield "last_digit", {"number": n, "power": pw}
    layers = re.search(r"consecutive odd|subtract odd|add(?:ing)? (?:the )?(?:first )?(?:\w+ )?odd|first \d+ odd|1\s*\+\s*3\s*\+\s*5", t)
    if layers and "square" in t or re.search(r"(?:unit|small) squares", t):
        for n in range(8, 2, -1):
            if n * n in have:
                yield "square_tiles", {"side": n}
    if re.search(r"perfect square|square root|square number|between", t) and "square" in t:
        for n in nums:
            a = math.isqrt(n)
            # The step must be asking about this number, not only mention it.
            asked = re.search(rf"\b(?:is|take|try|of|√)\s*{n}\b(?!\s*(?:squared|times))|\b{n} (?:is (?:not|between)|cannot|is a|lies)", t)
            if not asked and not re.search(r"how many (?:whole |natural )?numbers", t):
                continue
            if n > 4 and a * a != n and a * a in have and (a + 1) ** 2 in have:
                yield "square_between", {"number": n}
    if re.search(r"every year|each year|per year|compound|years|bounce|every hour|each hour|depreciat", t):
        period = "bounce" if "bounc" in t else "hour" if re.search(r"(?:every|each|per) hour", t) else "year"
        shrink = re.search(r"decreas|depreciat|loses|falls|reduc|shrink|negative rate", t)
        words = {"one": 1, "two": 2, "three": 3, "four": 4}
        times = {int(x) if x.isdigit() else words[x] for x in re.findall(r"\b(\d|one|two|three|four) (?:years|bounces|hours)", t)}
        for r in (int(x) for x in re.findall(r"(?<![\d.])(\d+)\s*(?:%|percent)", t)):
            for st in nums:
                for y in sorted(x for x in times if 2 <= x <= 6):
                    f_ = F(100 - r if shrink else 100 + r, 100)
                    if st > 10 and st != r and nf(st * f_ ** y) in _numbers(t):
                        yield "repeated_percent", {"start": st, "rate": r, "times": y, "kind": "shrink" if shrink else "grow", "period": period}
    if re.search(r"\bmean\b|average", t) and not re.search(r"assumed mean|deviation", t):
        for m in re.finditer(r"\d+(?:\.\d+)?(?:(?:, (?:and )?| and | \+ )\d+(?:\.\d+)?){2,9}", t):
            vals = re.findall(r"\d+(?:\.\d+)?", m.group())
            mean = sum(map(F, vals)) / len(vals)
            if nf(mean) in _numbers(t.replace(m.group(), "", 1)):
                yield "mean_level", {"values": vals}
    if re.search(r"negative (?:power|exponent)|power 0|exponent 0|divide", t):
        pows = re.findall(r"(?<![\d.])(\d+)(?:\^\(?(-?\d+)|([⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+))", t)
        by: dict[int, set[int]] = {}
        for b, a1, a2 in pows:
            try:
                by.setdefault(int(b), set()).add(int(a1 or a2.translate(str.maketrans("⁻⁰¹²³⁴⁵⁶⁷⁸⁹", "-0123456789"))))
            except ValueError:
                continue
        for b, es in by.items():
            low = [e for e in es if -4 <= e <= 0]
            if len(es) >= 3 and low:
                yield "power_ladder", {"base": b, "power": min(low)}
