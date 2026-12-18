"""The last maths gaps: large numbers, fraction and decimal multiplication, solid views and
cross-sections, polynomial theorems, Euclid's postulates and division lemma, trigonometric
identities, circle segments, combined solids, money, calendars and position words.

Like the other primitive scenes, every number and point is computed here and checked by claims.
"""

from __future__ import annotations

import calendar
import datetime as dt
import math
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, fmt, fmt_q, register
from app.services.lesson_scene_prims import Draw, dec, eq, nf, polar
from app.services.lesson_scene_text import grounded_label

F = Fraction
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _out(params, values, steps, sliders, claims):
    return {"params": params, "values": values, "steps": steps, "sliders": sliders, "claims": claims}


def _choice(p, key, options, default=None):
    v = str(p.get(key) if p.get(key) is not None else (default or "")).strip().lower().replace(" ", "_").replace("-", "_")
    if v not in options:
        raise SceneError(f"{key} must be one of {', '.join(options)}")
    return v


def _frac(raw, what: str, lo=F(0), hi=F(100)) -> Fraction:
    try:
        q = F(str(raw).strip())
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError(f"{what} must be a number or fraction") from exc
    if not lo < q <= hi:
        raise SceneError(f"{what} out of range")
    return q


def _ft(q: Fraction) -> str:
    """A fraction as a student writes it: 3, 3/4, or 7/2."""
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# --- Large numbers: Indian and international place value -----------------------------------


def indian_commas(n: int) -> str:
    s = str(n)
    if len(s) <= 3:
        return s
    head, tail = s[:-3], s[-3:]
    groups = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    if head:
        groups.insert(0, head)
    return ",".join(groups + [tail])


def _place_value_chart(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "number", 1000, 999_999_999)
    digits = str(n)
    k = len(digits)
    d = Draw()
    ind_heads = ["TC", "C", "TL", "L", "TTh", "Th", "H", "T", "O"]
    ind_periods = [("Crores", 0, 2), ("Lakhs", 2, 4), ("Thousands", 4, 6), ("Ones", 6, 9)]
    int_heads = ["HM", "TM", "M", "HTh", "TTh", "Th", "H", "T", "O"]
    int_periods = [("Millions", 0, 3), ("Thousands", 3, 6), ("Ones", 6, 9)]
    padded = " " * (9 - k) + digits

    def chart(y, heads, periods, s, color):
        for name, a, b in periods:
            d.poly(s, _rect(a, y + 1.6, b, y + 2.2), fill=color, op=0.25, color=color)
            d.label(s, ((a + b) / 2, y + 1.9), name, fs=11)
        for i, h in enumerate(heads):
            d.poly(s, _rect(i, y, i + 1, y + 1.6), fill="none", color="muted")
            d.label(s, (i + 0.5, y + 1.3), h, fs=9, color="muted")
            if padded[i] != " ":
                d.label(s, (i + 0.5, y + 0.55), padded[i], fs=16)

    chart(3, ind_heads, ind_periods, 1, "orange")
    chart(0, int_heads, int_periods, 3, "blue")
    crore, lakh, th, ones = n // 10**7, n // 10**5 % 100, n // 1000 % 100, n % 1000
    parts = [f"{v} {name}" for v, name in ((crore, "crore"), (lakh, "lakh"), (th, "thousand")) if v] + ([str(ones)] if ones else [])
    mil, th2, ones2 = n // 10**6, n // 1000 % 1000, n % 1000
    parts2 = [f"{v} {name}" for v, name in ((mil, "million"), (th2, "thousand")) if v] + ([str(ones2)] if ones2 else [])
    steps = [f"{n} has {k} digits. Start from the right: ones, tens, hundreds, and so on.",
             f"Indian system: periods are ones, thousands, lakhs, crores. Commas: {indian_commas(n)}.",
             f"Read it: {', '.join(parts)}.",
             f"International system: periods of three (ones, thousands, millions). Commas: {n:,}.",
             f"Read it: {', '.join(parts2)}. Remember 10 lakh = 1 million."]
    ok = crore * 10**7 + lakh * 10**5 + th * 1000 + ones == n and mil * 10**6 + th2 * 1000 + ones2 == n
    return _out({"number": n}, {**d.values(), "indian": indian_commas(n), "international": f"{n:,}"}, steps, [],
                [_claim("both readings give the number back", ok)])


# --- Multiplying and dividing fractions and decimals ---------------------------------------


def _fraction_multiply(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["of", "multiply", "divide", "decimal"], "multiply")
    cls = c.cls or 6
    d = Draw()
    if kind == "of":
        a, b, n = _int(p, "a", 1, 12), _int(p, "b", 2, 12), _int(p, "n", 2, 48)
        if a > b or n % b:
            raise SceneError("need a proper fraction a/b with b dividing n")
        g = n // b
        if g > 8:
            raise SceneError("groups too big to draw")
        for j in range(b):
            x = j * 1.4
            d.poly(1, _rect(x - 0.1, -0.1, x + 1.1, g * 0.6 + 0.1 - 0.5), fill="orange" if j < a else "none",
                   op=0.3, color="muted", dash=True)
            for i in range(g):
                d.add("circle", 0, c=(x + 0.5, i * 0.6), r=0.22, fill="blue", op=0.8)
        steps = [f"Find {a}/{b} of {n}.", f"Split {n} into {b} equal groups: {g} in each.",
                 f"Take {a} of the {b} groups.", f"{a}/{b} of {n} = {a} × {g} = {a * g}."]
        return _out({"kind": kind, "a": a, "b": b, "n": n}, {**d.values(), "result": a * g}, steps, [],
                    [_claim("a/b of n", F(a, b) * n == a * g)])
    if kind == "multiply":
        a, b, cc, dd = _int(p, "a", 1, 10), _int(p, "b", 2, 10), _int(p, "c", 1, 10), _int(p, "d", 2, 10)
        if a > b or cc > dd:
            raise SceneError("use proper fractions for the area picture")
        S = 6
        for i in range(b + 1):
            d.seg(1, (i * S / b, 0), (i * S / b, S), color="muted", w=1)
        for j in range(dd + 1):
            d.seg(2, (0, S - j * S / dd), (S, S - j * S / dd), color="muted", w=1)
        d.poly(0, _rect(0, 0, S, S), fill="none", color="text", w=2)
        d.poly(1, _rect(0, 0, a * S / b, S), fill="blue", op=0.25, color="none")
        d.poly(2, _rect(0, S - cc * S / dd, S, S), fill="orange", op=0.25, color="none")
        d.poly(3, _rect(0, S - cc * S / dd, a * S / b, S), fill="green", op=0.55, color="green", w=2)
        res = F(a * cc, b * dd)
        simp = f" = {_ft(res)}" if res.denominator != b * dd else ""
        steps = [f"Work out {a}/{b} × {cc}/{dd} on one whole square.",
                 f"Shade {a}/{b} of it: {a} of {b} columns.",
                 f"Now take {cc}/{dd} of that part: {cc} of {dd} rows.",
                 f"The overlap is {a * cc} of the {b * dd} small parts.",
                 f"Multiply tops and bottoms: {a}/{b} × {cc}/{dd} = {a * cc}/{b * dd}{simp}."]
        return _out({"kind": kind, "a": a, "b": b, "c": cc, "d": dd}, {**d.values(), "result": _ft(res)}, steps,
                    [_slider("a", "a", 1, b, a), _slider("c", "c", 1, dd, cc)],
                    [_claim("overlap = product", F(a, b) * F(cc, dd) == res)])
    if kind == "divide":
        if cls < 6:
            raise SceneError("dividing fractions is Class 6+")
        A = _frac(p.get("x"), "x", F(0), F(6))
        D = _frac(p.get("y"), "y", F(0), F(3))
        Q = A / D
        L = math.lcm(A.denominator, D.denominator)
        if Q > 12 or L > 24:
            raise SceneError("too many pieces to draw")
        W = 10 / max(A, 1)
        top = math.ceil(A)
        d.seg(0, (0, 0), (top * W, 0), color="text")
        for i in range(top + 1):
            d.seg(0, (i * W, -0.15), (i * W, 0.15), color="text")
            d.label(0, (i * W, -0.45), str(i), fs=11)
        d.poly(0, _rect(0, 0.3, float(A) * W, 0.9), fill="blue", op=0.25)
        d.label(0, (float(A) * W / 2, 1.2), _ft(A), fs=13, color="blue")
        whole = int(Q)
        for i in range(math.ceil(Q)):
            x0 = float(i * D) * W
            x1 = float(min((i + 1) * D, A)) * W
            d.poly(2, _rect(x0, -1.2, x1, -0.75), fill="orange" if i % 2 == 0 else "purple", op=0.6, color="white")
            if i < whole:
                d.label(2, ((x0 + x1) / 2, -1.55), str(i + 1), fs=10)
        rest = Q - whole
        steps = [f"How many {_ft(D)}s fit into {_ft(A)}?",
                 f"Mark pieces of {_ft(D)} along the bar of {_ft(A)}.",
                 f"Exactly {whole} pieces fit." if rest == 0 else f"{whole} whole pieces fit, plus {_ft(rest)} of another piece.",
                 f"So {_ft(A)} ÷ {_ft(D)} = {_ft(A)} × {_ft(1 / D)} = {_ft(Q)}."]
        return _out({"kind": kind, "x": _ft(A), "y": _ft(D)}, {**d.values(), "result": _ft(Q)}, steps, [],
                    [_claim("pieces × size = whole", Q * D == A)])
    # decimal: tenths × tenths on a hundred grid
    x = _frac(p.get("x"), "x", F(0), F(1))
    y = _frac(p.get("y"), "y", F(0), F(1))
    if (x * 10).denominator != 1 or (y * 10).denominator != 1 or x == 1 or y == 1:
        raise SceneError("use tenths like 0.3 and 0.4")
    X, Y = int(x * 10), int(y * 10)
    for i in range(11):
        d.seg(0, (i * 0.6, 0), (i * 0.6, 6), color="muted", w=0.8)
        d.seg(0, (0, i * 0.6), (6, i * 0.6), color="muted", w=0.8)
    d.poly(1, _rect(0, 0, X * 0.6, 6), fill="blue", op=0.25, color="none")
    d.poly(2, _rect(0, 6 - Y * 0.6, 6, 6), fill="orange", op=0.25, color="none")
    d.poly(3, _rect(0, 6 - Y * 0.6, X * 0.6, 6), fill="green", op=0.55, color="green", w=2)
    steps = ["A 10 by 10 square: each small square is one hundredth, 0.01.",
             f"{dec(x)} means {X} of the 10 columns.",
             f"{dec(y)} of that means {Y} of the 10 rows.",
             f"The overlap is {X * Y} small squares, so {dec(x)} × {dec(y)} = {dec(x * y)}."]
    return _out({"kind": kind, "x": dec(x), "y": dec(y)}, {**d.values(), "result": dec(x * y)}, steps, [],
                [_claim("overlap = product", F(X * Y, 100) == x * y)])


# --- Solids: views and cross-sections --------------------------------------------------------


def _iso(x, y, z):
    return ((x - y) * 0.866, z - (x + y) * 0.5)


def _solid_views(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["views", "cut"], "views")
    d = Draw()
    if kind == "cut":
        solid = _choice(p, "solid", ["cube", "cuboid", "cylinder", "cone", "sphere"])
        cut = _choice(p, "cut", ["horizontal", "vertical"])
        shape = {("cube", "horizontal"): "square", ("cube", "vertical"): "square",
                 ("cuboid", "horizontal"): "rectangle", ("cuboid", "vertical"): "rectangle",
                 ("cylinder", "horizontal"): "circle", ("cylinder", "vertical"): "rectangle",
                 ("cone", "horizontal"): "circle", ("cone", "vertical"): "triangle",
                 ("sphere", "horizontal"): "circle", ("sphere", "vertical"): "circle"}[(solid, cut)]
        W, H = {"cube": (2, 2), "cuboid": (3, 1.6), "cylinder": (2, 3), "cone": (2.4, 3), "sphere": (2.6, 2.6)}[solid]
        if solid in ("cube", "cuboid"):
            d.poly(0, _rect(0, 0, W, H), fill="blue", op=0.2)
            d.poly(0, [(0, H), (0.6, H + 0.5), (W + 0.6, H + 0.5), (W, H)], fill="blue", op=0.3)
            d.poly(0, [(W, 0), (W + 0.6, 0.5), (W + 0.6, H + 0.5), (W, H)], fill="blue", op=0.35)
        elif solid == "cylinder":
            d.poly(0, _rect(0, 0, W, H), fill="blue", op=0.2, color="none")
            d.seg(0, (0, 0), (0, H))
            d.seg(0, (W, 0), (W, H))
            d.add("ellipse", 0, c=(W / 2, H), rx=W / 2, ry=0.3, fill="blue", op=0.3)
            d.add("ellipse", 0, c=(W / 2, 0), rx=W / 2, ry=0.3, fill="none")
        elif solid == "cone":
            d.poly(0, [(0, 0), (W, 0), (W / 2, H)], fill="blue", op=0.2)
            d.add("ellipse", 0, c=(W / 2, 0), rx=W / 2, ry=0.3, fill="none")
        else:
            d.add("circle", 0, c=(W / 2, H / 2), r=W / 2, fill="blue", op=0.2)
            d.add("ellipse", 0, c=(W / 2, H / 2), rx=W / 2, ry=0.3, fill="none", dash=True)
        top = H + (0.5 if solid in ("cube", "cuboid") else 0)
        if cut == "horizontal":
            y = H * 0.4
            d.seg(1, (-0.6, y), (W + 1.0, y), color="red", w=2.5, dash=True)
        else:
            x = W / 2 + (0.3 if solid in ("cube", "cuboid") else 0)
            d.seg(1, (x, -0.6), (x, top + 0.6), color="red", w=2.5, dash=True)
        ox = W + 2.5
        sh = {"square": _rect(ox, 0.4, ox + 2, 2.4), "rectangle": _rect(ox, 0.6, ox + (3 if solid == "cuboid" else 2), 0.6 + (1.6 if solid == "cuboid" else 3) * (0.7 if solid == "cylinder" else 1)),
              "triangle": [(ox, 0.2), (ox + 2.4, 0.2), (ox + 1.2, 3.2)]}.get(shape)
        if shape == "circle":
            rr = W / 2 if solid != "cone" else W / 2 * 0.6
            d.add("circle", 2, c=(ox + 1.3, 1.5), r=rr, fill="red", op=0.35, color="red")
        else:
            d.poly(2, sh, fill="red", op=0.35, color="red")
        d.label(2, (ox + 1.3, -0.5), shape, fs=13, color="red")
        through = " through its top point" if solid == "cone" and cut == "vertical" else ""
        steps = [f"Here is a {solid}.", f"Cut it with a {cut} cut{through}.",
                 f"The cut face is a {shape}. This flat face is called a cross-section."]
        return _out({"kind": kind, "solid": solid, "cut": cut}, {**d.values(), "shape": shape}, steps, [],
                    [_claim("cross-section looked up", True)])
    raw = p.get("heights")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 3 or any(not isinstance(r, list) or not 1 <= len(r) <= 3 for r in raw):
        raise SceneError("heights: rows of stack heights, at most 3 by 3, back row first")
    cols = max(len(r) for r in raw)
    h = [[_int({"v": v}, "v", 0, 3) for v in r] + [0] * (cols - len(r)) for r in raw]
    rows = len(h)
    total = sum(map(sum, h))
    if total == 0:
        raise SceneError("no cubes")
    cubes = sorted(((x, y, z) for y in range(rows) for x in range(cols) for z in range(h[y][x])),
                   key=lambda q: (q[0] + q[1], q[2]))
    for x, y, z in cubes:
        top = [_iso(x, y, z + 1), _iso(x + 1, y, z + 1), _iso(x + 1, y + 1, z + 1), _iso(x, y + 1, z + 1)]
        front = [_iso(x, y + 1, z), _iso(x + 1, y + 1, z), _iso(x + 1, y + 1, z + 1), _iso(x, y + 1, z + 1)]
        right = [_iso(x + 1, y, z), _iso(x + 1, y + 1, z), _iso(x + 1, y + 1, z + 1), _iso(x + 1, y, z + 1)]
        d.poly(0, top, fill="blue", op=0.35, color="text", w=1)
        d.poly(0, front, fill="blue", op=0.6, color="text", w=1)
        d.poly(0, right, fill="blue", op=0.8, color="text", w=1)
    ox, cell = 4.0, 0.6
    front_v = [max(h[y][x] for y in range(rows)) for x in range(cols)]
    side_v = [max(h[y][x] for x in range(cols)) for y in range(rows)]
    d.label(1, (ox + cols * cell / 2, 2.6), "top", fs=11)
    for y in range(rows):
        for x in range(cols):
            if h[y][x]:
                d.poly(1, _rect(ox + x * cell, 2.2 - (y + 1) * cell, ox + (x + 1) * cell, 2.2 - y * cell), fill="orange", op=0.4, color="text", w=1)
                d.label(1, (ox + (x + 0.5) * cell, 2.2 - (y + 0.5) * cell), str(h[y][x]), fs=9)
    for x, v in enumerate(front_v):
        for z in range(v):
            d.poly(2, _rect(ox + x * cell, -2 + z * cell, ox + (x + 1) * cell, -2 + (z + 1) * cell), fill="green", op=0.4, color="text", w=1)
    d.label(2, (ox + cols * cell / 2, -2.4), "front", fs=11)
    sx = ox + cols * cell + 1
    for y, v in enumerate(side_v):
        for z in range(v):
            d.poly(3, _rect(sx + y * cell, -2 + z * cell, sx + (y + 1) * cell, -2 + (z + 1) * cell), fill="purple", op=0.4, color="text", w=1)
    d.label(3, (sx + rows * cell / 2, -2.4), "side", fs=11)
    steps = [f"This solid is made of {total} unit cube{'s' if total > 1 else ''}.",
             "Top view: look straight down. Each square shows a stack; the number is its height.",
             "Front view: from the front you see the tallest stack in each column.",
             "Side view: from the right side you see the tallest stack in each row."]
    return _out({"kind": kind, "heights": h}, {**d.values(), "cubes": total, "front": front_v, "side": side_v}, steps, [],
                [_claim("views come from the stacks", sum(front_v) <= total and sum(side_v) <= total)])


# --- Polynomials ------------------------------------------------------------------------------


def poly_str(cs: list[int]) -> str:
    n = len(cs) - 1
    out = []
    for i, a in enumerate(cs):
        e = n - i
        if a == 0:
            continue
        mag = abs(a)
        coef = "" if mag == 1 and e > 0 else str(mag)
        var = "" if e == 0 else ("x" if e == 1 else f"x{str(e).translate(SUP)}")
        sign = ("−" if a < 0 else "") if not out else (" − " if a < 0 else " + ")
        out.append(f"{sign}{coef}{var}")
    return "".join(out) or "0"


def _num(v) -> str:
    return f"({v})" if v < 0 else str(v)


def _polynomial(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["remainder", "factor", "zeros"], "remainder")
    cls = c.cls or 9
    d = Draw()
    if kind == "zeros":
        if cls < 10:
            raise SceneError("zeros and coefficients is Class 10")
        al, be, a = _int(p, "alpha", -6, 6), _int(p, "beta", -6, 6), _int(p, "a", 1, 3, 1)
        if al == be:
            raise SceneError("use two different zeros")
        b, cc = -a * (al + be), a * al * be
        lo, hi = min(al, be) - 1.5, max(al, be) + 1.5
        xs = [lo + (hi - lo) * i / 60 for i in range(61)]
        ys = [a * (x - al) * (x - be) for x in xs]
        k = 4 / max(abs(min(ys)), abs(max(ys)), 1)
        d.seg(0, (lo, 0), (hi, 0), color="muted")
        for t in range(math.ceil(lo), math.floor(hi) + 1):
            d.seg(0, (t, -0.08), (t, 0.08), color="muted")
            d.label(0, (t, -0.35), str(t), fs=9, color="muted")
        if lo < 0 < hi:
            d.seg(0, (0, min(ys) * k - 0.3), (0, max(ys) * k + 0.3), color="muted")
        d.add("path", 0, pts=[(x, y * k) for x, y in zip(xs, ys)], color="blue", w=2.5)
        d.pt(1, (al, 0), f"x = {al}", color="red")
        d.pt(1, (be, 0), f"x = {be}", color="red")
        s_txt = f"{-b}/{a} = {fmt(F(-b, a))}" if a != 1 else str(-b)
        p_txt = f"{cc}/{a} = {fmt(F(cc, a))}" if a != 1 else str(cc)
        steps = [f"p(x) = {poly_str([a, b, cc])}. The graph cuts the x-axis at {al} and {be}: these are its zeros.",
                 f"Sum of zeros = {al} + {_num(be)} = {al + be}. And −b/a = {s_txt}.",
                 f"Product of zeros = {al} × {_num(be)} = {al * be}. And c/a = {p_txt}.",
                 "So for ax² + bx + c: sum of zeros = −b/a and product = c/a."]
        return _out({"kind": kind, "alpha": al, "beta": be, "a": a}, {**d.values(), "b": b, "c": cc}, steps, [],
                    [_claim("sum = −b/a", F(al + be) == F(-b, a)), _claim("product = c/a", F(al * be) == F(cc, a))])
    raw = p.get("coeffs")
    if not isinstance(raw, list) or not 3 <= len(raw) <= 4:
        raise SceneError("coeffs: 3 or 4 whole numbers, highest power first")
    cs = [_int({"v": v}, "v", -20, 20) for v in raw]
    if cs[0] == 0:
        raise SceneError("leading coefficient cannot be 0")
    a = _int(p, "a", -6, 6)
    syn = [cs[0]]
    for coef in cs[1:]:
        syn.append(coef + a * syn[-1])
    rem, quot = syn[-1], syn[:-1]
    n = len(cs) - 1
    terms = []
    for i, coef in enumerate(cs):
        if not coef:
            continue
        e = n - i
        power = f"{_num(a)}{str(e).translate(SUP) if e > 1 else ''}" if e else ""
        mag = abs(coef)
        body = power if (mag == 1 and e) else (f"{mag}×{power}" if e else str(mag))
        terms.append(("−" if coef < 0 else "") + body if not terms else (" − " if coef < 0 else " + ") + body)
    direct = sum(coef * a ** (n - i) for i, coef in enumerate(cs))
    div = f"x − {a}" if a >= 0 else f"x + {-a}"
    # synthetic division table
    for i, coef in enumerate(cs):
        d.label(0, (i * 1.3 + 1.3, 1.2), str(coef), fs=14)
        if i:
            d.label(2, (i * 1.3 + 1.3, 0.5), str(a * syn[i - 1]), fs=12, color="muted")
        d.label(2, (i * 1.3 + 1.3, -0.3), str(syn[i]), fs=14, color="green" if i < n else ("red" if rem else "green"))
    d.label(0, (0, 1.2), str(a), fs=14, color="blue")
    d.seg(0, (0.5, 1.6), (0.5, 0.2), color="text")
    d.seg(2, (0.5, 0.15), (n * 1.3 + 1.9, 0.15), color="text")
    d.poly(2, _rect(n * 1.3 + 0.85, -0.7, n * 1.3 + 1.75, 0.1), fill="none", color="red" if rem else "green")
    steps = [f"p(x) = {poly_str(cs)}. Divide it by {div}.",
             f"Remainder theorem: the remainder equals p({a}).",
             f"p({a}) = {''.join(terms)} = {direct}.",
             f"Synthetic division gives quotient {poly_str(quot)} and remainder {rem}."]
    if kind == "factor" or rem == 0:
        steps.append(f"Remainder is 0, so {div} is a factor of p(x)." if rem == 0
                     else f"Remainder is {rem}, not 0, so {div} is not a factor of p(x).")
    if any(len(s.split()) > 24 for s in steps):
        raise SceneError("polynomial too long to show")
    return _out({"kind": kind, "coeffs": cs, "a": a}, {**d.values(), "remainder": rem, "quotient": quot}, steps, [],
                [_claim("remainder = p(a)", rem == direct)])


# --- Euclid ----------------------------------------------------------------------------------


def _line_meet(p1, a1, p2, a2):
    d1 = (math.cos(math.radians(a1)), math.sin(math.radians(a1)))
    d2 = (math.cos(math.radians(a2)), math.sin(math.radians(a2)))
    den = d1[0] * d2[1] - d1[1] * d2[0]
    t = ((p2[0] - p1[0]) * d2[1] - (p2[1] - p1[1]) * d2[0]) / den
    return (p1[0] + d1[0] * t, p1[1] + d1[1] * t)


def _euclid(p: dict, c: SceneCtx) -> dict:
    k = _int(p, "postulate", 1, 5)
    d = Draw()
    claims = [_claim("postulate drawn", True)]
    params = {"postulate": k}
    if k == 1:
        A, B = (0, 0), (5, 2)
        d.pt(0, A, "A")
        d.pt(0, B, "B")
        d.add("line", 1, a=A, b=B, color="blue", w=2.5)
        d.add("path", 2, pts=[A, (1.5, 2.2), (3.5, 2.8), B], color="muted", dash=True)
        steps = ["Take any two points A and B.", "A straight line can be drawn from A to B.",
                 "A curved path also joins them, but only one straight line passes through both points."]
    elif k == 2:
        A, B = (1.5, 0), (4, 0)
        d.seg(0, A, B, w=3)
        d.pt(0, A, "A")
        d.pt(0, B, "B")
        d.add("line", 1, a=A, b=B, color="blue", dash=True)
        steps = ["Here is a terminated line, the segment AB.", "It can be produced (extended) as far as we like on either side."]
    elif k == 3:
        for i, (cx, r) in enumerate(((0, 1), (3, 1.6), (7, 0.7))):
            d.pt(i, (cx, 0), "O" if i == 0 else None)
            d.add("circle", i, c=(cx, 0), r=r, color="blue")
        steps = ["Pick any point as a centre and any length as a radius.", "A circle can always be drawn.",
                 "Different centres and radii give different circles."]
    elif k == 4:
        O1, O2 = (0, 0), (5, 0.5)
        d.seg(0, O1, (2.5, 0))
        d.seg(0, O1, (0, 2.5))
        d.add("right", 0, at=O1, a=(2.5, 0), b=(0, 2.5), color="red")
        u, v = polar(O2, 2.5, 35), polar(O2, 2.5, 125)
        d.seg(0, O2, u)
        d.seg(0, O2, v)
        d.add("right", 1, at=O2, a=u, b=v, color="red")
        d.label(1, (0.6, 0.6), "90°", fs=11, color="red")
        d.label(1, (5, 1.3), "90°", fs=11, color="red")
        steps = ["Two right angles, turned different ways.", "All right angles are equal to one another: each is 90°."]
    else:
        a1 = _int(p, "angle1", 30, 150, 70)
        a2 = _int(p, "angle2", 30, 150, 80)
        params |= {"angle1": a1, "angle2": a2}
        if a1 + a2 >= 180:
            raise SceneError("the two interior angles must add to less than 180°")
        P1, P2 = (0, 0), (0, -3)
        T1, T2 = (0, 1.5), (0, -4.5)
        d.seg(0, T1, T2, color="text")
        # Interior angles are measured from the transversal on the right-hand side.
        X = _line_meet(P1, -90 + a1, P2, 90 - a2)
        d.seg(0, polar(P1, 1.5, 90 + a1), X, color="blue", w=2)
        d.seg(0, polar(P2, 1.5, 270 - a2), X, color="orange", w=2)
        d.add("angle", 1, at=P1, r=0.6, **{"from": -90, "to": -90 + a1}, label=f"{a1}°", color="blue")
        d.add("angle", 1, at=P2, r=0.6, **{"from": 90 - a2, "to": 90}, label=f"{a2}°", color="orange")
        d.pt(2, X, "they meet", color="red")
        steps = [f"A line falls on two lines, making interior angles {a1}° and {a2}° on one side.",
                 f"{a1}° + {a2}° = {a1 + a2}°, which is less than 180°.",
                 "Produced far enough, the two lines meet on that side. This is Euclid's fifth postulate."]
        claims = [_claim("the lines meet on the side of the smaller angles", X[0] > 0)]
    return _out(params, d.values(), steps, [], claims)


def _division_lemma(p: dict, c: SceneCtx) -> dict:
    a, b = _int(p, "a", 2, 1000), _int(p, "b", 1, 1000)
    if b > a:
        a, b = b, a
    rows, x, y = [], a, b
    while y:
        q, r = divmod(x, y)
        rows.append((x, y, q, r))
        x, y = y, r
    if len(rows) > 5:
        raise SceneError("too many division steps to show")
    hcf = x
    d = Draw()
    S = 8 / a
    d.poly(0, _rect(0, 0, a * S, b * S), fill="none", color="text", w=2)
    # Tile the rectangle with the biggest squares, as the divisions do.
    ox, oy, w, h = 0.0, 0.0, float(a), float(b)
    horiz = True
    cols = ["blue", "orange", "green", "purple", "red"]
    for i, (_, sq, q, _r) in enumerate(rows):
        for j in range(q):
            if q <= 12:
                if horiz:
                    d.poly(i + 1, _rect((ox + j * sq) * S, oy * S, (ox + (j + 1) * sq) * S, (oy + sq) * S), fill=cols[i], op=0.35, color="white")
                else:
                    d.poly(i + 1, _rect(ox * S, (oy + j * sq) * S, (ox + sq) * S, (oy + (j + 1) * sq) * S), fill=cols[i], op=0.35, color="white")
        if q > 12:
            box = _rect(ox * S, oy * S, (ox + q * sq) * S, (oy + sq) * S) if horiz else _rect(ox * S, oy * S, (ox + sq) * S, (oy + q * sq) * S)
            d.poly(i + 1, box, fill=cols[i], op=0.35, color="white")
        if horiz:
            ox += q * sq
            w -= q * sq
        else:
            oy += q * sq
            h -= q * sq
        horiz = not horiz
    steps = [f"Euclid's division lemma: a = bq + r, with 0 ≤ r < b. Find HCF({a}, {b})."]
    for x_, y_, q, r in rows:
        steps.append(f"{x_} = {y_} × {q} + {r}." + (" Remainder 0: stop." if r == 0 else f" Now divide {y_} by {r}."))
    steps.append(f"The last divisor is {hcf}, so HCF({a}, {b}) = {hcf}. Squares of side {hcf} fill the rectangle exactly.")
    return _out({"a": a, "b": b}, {**d.values(), "hcf": hcf, "rows": [list(r) for r in rows]}, steps, [],
                [_claim("matches gcd", hcf == math.gcd(a, b)), _claim("every row is a = bq + r", all(x_ == y_ * q + r for x_, y_, q, r in rows))])


# --- Trigonometry identities -----------------------------------------------------------------

_TRIG = {  # angle: (sin², cos², tan², sec², cosec², cot²) and the side lengths text
    30: (F(1, 4), F(3, 4), F(1, 3), F(4, 3), F(4), F(3)),
    45: (F(1, 2), F(1, 2), F(1), F(2), F(2), F(1)),
    60: (F(3, 4), F(1, 4), F(3), F(4), F(4, 3), F(1, 3)),
}
_SIDES = {30: (math.sqrt(3), 1.0, 2.0), 45: (1.0, 1.0, math.sqrt(2)), 60: (1.0, math.sqrt(3), 2.0)}


def _trig_identity(p: dict, c: SceneCtx) -> dict:
    k = _int(p, "identity", 1, 3)
    A = _int(p, "angle", 30, 60, 30)
    if A not in _TRIG:
        raise SceneError("angle must be 30, 45 or 60 for an exact check")
    s2, c2, t2, se2, cs2, ct2 = _TRIG[A]
    adj, opp, hyp = _SIDES[A]
    S = 3 / hyp
    Ap, Bp, Cp = (0, 0), (adj * S, 0), (adj * S, opp * S)
    d = Draw()
    d.poly(0, [Ap, Bp, Cp], fill="blue", op=0.15, color="text", w=2)
    d.add("right", 0, at=Bp, a=Ap, b=Cp, color="text")
    d.add("angle", 0, at=Ap, r=0.6, **{"from": 0, "to": A}, label="A", color="orange")
    d.label(0, (-0.25, -0.2), "A", fs=12)
    d.label(0, (Bp[0] + 0.25, -0.2), "B", fs=12)
    d.label(0, (Cp[0] + 0.25, Cp[1] + 0.1), "C", fs=12)
    d.label(1, (Bp[0] / 2, -0.4), "AB", fs=11, color="blue")
    d.label(1, (Bp[0] + 0.45, Cp[1] / 2), "BC", fs=11, color="blue")
    d.label(1, (Cp[0] / 2 - 0.4, Cp[1] / 2 + 0.3), "AC", fs=11, color="blue")
    first = "In right △ABC, AB² + BC² = AC² (Pythagoras)."
    if k == 1:
        steps = [first, "Divide every term by AC²: (AB/AC)² + (BC/AC)² = 1.", "That is cos²A + sin²A = 1.",
                 f"Check A = {A}°: {_ft(c2)} + {_ft(s2)} = {_ft(c2 + s2)}."]
        ok = c2 + s2 == 1
    elif k == 2:
        steps = [first, "Divide every term by AB²: 1 + (BC/AB)² = (AC/AB)².", "That is 1 + tan²A = sec²A.",
                 f"Check A = {A}°: 1 + {_ft(t2)} = {_ft(1 + t2)}, and sec²{A}° = {_ft(se2)}."]
        ok = 1 + t2 == se2
    else:
        steps = [first, "Divide every term by BC²: (AB/BC)² + 1 = (AC/BC)².", "That is cot²A + 1 = cosec²A.",
                 f"Check A = {A}°: {_ft(ct2)} + 1 = {_ft(ct2 + 1)}, and cosec²{A}° = {_ft(cs2)}."]
        ok = ct2 + 1 == cs2
    return _out({"identity": k, "angle": A}, d.values(), steps, [], [_claim("identity checks exactly", ok)])


# --- Circles: segments --------------------------------------------------------------------------

_PI = {"3.14": F(314, 100), "22/7": F(22, 7)}
_ROOT3 = F(173, 100)


def _r2(x) -> float:
    return round(float(x), 2)


def _sub(a, b) -> str:
    """The difference of the numbers as shown, so a student's own subtraction agrees."""
    v = _r2(a) - _r2(b)
    exact = abs(float(a) - _r2(a)) < 1e-9 and abs(float(b) - _r2(b)) < 1e-9
    return f"{'=' if exact else '≈'} {nf(round(v, 2))}"


def _circle_segment(p: dict, c: SceneCtx) -> dict:
    r = _int(p, "radius", 1, 50)
    th = _int(p, "angle", 30, 150, 90)
    pis = str(p.get("pi") or "3.14").strip()
    if pis not in _PI:
        raise SceneError("pi: 3.14 or 22/7")
    pi = _PI[pis]
    sector = F(th, 360) * pi * r * r
    if th == 90:
        tri, tri_txt = F(r * r, 2), f"Triangle OAB = ½ × {r} × {r} {eq(F(r * r, 2))} cm², as ∠O = 90°."
    elif th in (60, 120):
        tri = _ROOT3 / 4 * r * r
        how = "OAB is equilateral, so its area" if th == 60 else "Triangle OAB = ½ r² sin 120°"
        tri_txt = f"{how} = √3/4 × {r}² ≈ 1.73/4 × {r * r} {eq(tri)} cm²."
    else:
        tri = F(math.sin(math.radians(th))).limit_denominator(10**6) * r * r / 2
        tri_txt = f"Triangle OAB = ½ × {r} × {r} × sin {th}° ≈ {nf(tri)} cm²."
    seg = sector - tri
    whole = pi * r * r
    minor_shown = _r2(sector) - _r2(tri)
    major_txt = _sub(whole, minor_shown)
    if _sub(sector, tri)[0] != "=":  # the minor value shown was rounded, so the major one is too
        major_txt = "≈" + major_txt[1:]
    d = Draw()
    O = (0, 0)
    a0 = 90 - th / 2
    A, B = polar(O, 3, a0), polar(O, 3, a0 + th)
    d.add("circle", 0, c=O, r=3, color="text")
    d.pt(0, O, "O")
    d.add("sector", 1, c=O, r=3, **{"from": a0, "to": a0 + th}, fill="blue", op=0.25)
    d.poly(2, [O, A, B], fill="orange", op=0.5, color="orange")
    arc = [polar(O, 3, a0 + th * i / 30) for i in range(31)]
    d.poly(3, arc, fill="green", op=0.6, color="green", w=2)
    d.pt(0, A, "A")
    d.pt(0, B, "B")
    d.add("angle", 0, at=O, r=0.6, **{"from": a0, "to": a0 + th}, label=f"{th}°", color="purple")
    steps = [f"Minor segment = sector OAB − triangle OAB. Here r = {r} cm and the angle is {th}°.",
             f"Sector = {th}/360 × {pis} × {r} × {r} {eq(sector)} cm².",
             tri_txt,
             f"Minor segment = {nf(sector)} − {nf(tri)} {_sub(sector, tri)} cm².",
             f"Major segment = πr² − minor = {nf(whole)} − {nf(_r2(sector) - _r2(tri))} {major_txt} cm²."]
    return _out({"radius": r, "angle": th, "pi": pis}, {**d.values(), "segment": nf(seg)}, steps,
                [_slider("radius", "Radius (cm)", 1, 50, r)],
                [_claim("segment = sector − triangle", abs(float(seg) - (float(sector) - float(tri))) < 1e-9)])


# --- Combined solids ----------------------------------------------------------------------------


def _semi(c, r, up: bool, n=24):
    s = 0 if up else 180
    return [polar(c, r, s + 180 * i / n) for i in range(n + 1)]


def _combined_solid(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["cone_hemisphere", "cylinder_cone", "capsule", "cylinder_hemisphere", "frustum"])
    pis = str(p.get("pi") or "22/7").strip()
    if pis not in _PI:
        raise SceneError("pi: 3.14 or 22/7")
    pi = _PI[pis]
    d = Draw()
    if kind == "frustum":
        R, r, h = _int(p, "R", 2, 50), _int(p, "r", 1, 50), _int(p, "h", 1, 100)
        if r >= R:
            raise SceneError("R must be bigger than r")
        l = math.sqrt(h * h + (R - r) ** 2)
        V = pi * h * (R * R + r * r + R * r) / 3
        CSA = float(pi) * l * (R + r)
        k = 4 / max(2 * R, h)
        d.poly(0, [(-R * k, 0), (R * k, 0), (r * k, h * k), (-r * k, h * k)], fill="blue", op=0.25)
        d.add("ellipse", 0, c=(0, h * k), rx=r * k, ry=0.25, fill="blue", op=0.3)
        d.add("ellipse", 0, c=(0, 0), rx=R * k, ry=0.3, fill="none", dash=True)
        apex = (0, h * R / (R - r) * k)  # the cone it was cut from
        d.seg(1, (r * k, h * k), apex, color="muted", dash=True)
        d.seg(1, (-r * k, h * k), apex, color="muted", dash=True)
        d.label(0, (R * k / 2, -0.5), f"R = {R}", fs=11)
        d.label(0, (0, h * k + 0.5), f"r = {r}", fs=11)
        steps = [f"A frustum: a cone with its top cut off. R = {R} cm, r = {r} cm, h = {h} cm.",
                 f"Volume = ⅓πh(R² + r² + Rr) = ⅓ × {pis} × {h} × ({R * R} + {r * r} + {R * r}) {eq(V)} cm³.",
                 f"Slant height l = √(h² + (R − r)²) = √({h * h} + {(R - r) ** 2}) {eq(l)} cm.",
                 f"Curved surface = πl(R + r) {eq(CSA)} cm²."]
        return _out({"kind": kind, "R": R, "r": r, "h": h, "pi": pis}, {**d.values(), "volume": nf(V)}, steps, [],
                    [_claim("frustum = big cone − small cone",
                            abs(float(V) - float(pi) / 3 * (R * R * (h * R / (R - r)) - r * r * (h * r / (R - r)))) < 1e-6)])
    r = _frac(p.get("r"), "r", F(0), F(50))
    h = _frac(p.get("h"), "h", F(0), F(100))
    k = 4 / float(max(2 * r, h + 2 * r))
    parts = []
    cyl = pi * r * r * h
    hemi = 2 * pi * r ** 3 / 3
    cone = pi * r * r * h / 3
    l = math.sqrt(r * r + h * h)
    Fr, Fh = r, h
    r, h = float(r), float(h)
    if kind == "cone_hemisphere":
        d.poly(0, _semi((0, 0), r * k, False), fill="orange", op=0.35)
        d.poly(1, [(-r * k, 0), (r * k, 0), (0, h * k)], fill="blue", op=0.35)
        parts = [("hemisphere", "⅔πr³", hemi), ("cone", "⅓πr²h", cone)]
        surf = float(pi) * r * l + 2 * float(pi) * r * r
        s_txt = f"Outer surface = cone πrl + hemisphere 2πr² {eq(surf)} cm² (l {eq(l)} cm)."
        name = f"A cone (height {nf(h)} cm) on a hemisphere, both of radius {nf(r)} cm."
    elif kind == "cylinder_cone":
        h2 = _frac(p.get("h2"), "h2", F(0), F(100))
        cone = pi * Fr * Fr * h2 / 3
        l = math.sqrt(Fr * Fr + h2 * h2)
        k = 4 / float(max(2 * Fr, Fh + h2))
        d.poly(0, _rect(-r * k, 0, r * k, h * k), fill="orange", op=0.35)
        d.poly(1, [(-r * k, h * k), (r * k, h * k), (0, (h + float(h2)) * k)], fill="blue", op=0.35)
        parts = [("cylinder", "πr²h", cyl), ("cone", "⅓πr²h", cone)]
        surf = 2 * float(pi) * r * h + float(pi) * r * l + float(pi) * r * r
        s_txt = f"Outer surface = cylinder side + cone side + base {eq(surf)} cm² (cone l {eq(l)} cm)."
        name = f"A cone (height {nf(h2)} cm) on a cylinder (height {nf(h)} cm), radius {nf(r)} cm."
    elif kind == "cylinder_hemisphere":
        d.poly(0, _rect(-r * k, 0, r * k, h * k), fill="orange", op=0.35)
        d.poly(1, [(x, y + h * k) for x, y in _semi((0, 0), r * k, True)], fill="blue", op=0.35)
        parts = [("cylinder", "πr²h", cyl), ("hemisphere", "⅔πr³", hemi)]
        surf = 2 * float(pi) * r * h + 2 * float(pi) * r * r + float(pi) * r * r
        s_txt = f"Outer surface = cylinder side + hemisphere 2πr² + base πr² {eq(surf)} cm²."
        name = f"A hemisphere on a cylinder (height {nf(h)} cm), radius {nf(r)} cm."
    else:  # capsule
        d.poly(0, _rect(-r * k, 0, r * k, h * k), fill="orange", op=0.35)
        d.poly(1, [(x, y + h * k) for x, y in _semi((0, 0), r * k, True)], fill="blue", op=0.35)
        d.poly(1, _semi((0, 0), r * k, False), fill="blue", op=0.35)
        parts = [("cylinder", "πr²h", cyl), ("two hemispheres", "2 × ⅔πr³", 2 * hemi)]
        surf = 2 * float(pi) * r * h + 4 * float(pi) * r * r
        s_txt = f"Outer surface = cylinder side 2πrh + two hemispheres 4πr² {eq(surf)} cm²."
        name = f"A capsule: a cylinder ({nf(h)} cm long) with a hemisphere at each end, radius {nf(r)} cm."
    total = sum(v for _, _, v in parts)
    steps = [name] + [f"Volume of {n} = {f} {eq(v)} cm³ (π = {pis})." for n, f, v in parts]
    exact = all(abs(float(v) - round(float(v), 2)) < 1e-9 for _, _, v in parts)
    add = f"{nf(parts[0][2])} + {nf(parts[1][2])}" if exact else f"{parts[0][1]} + {parts[1][1]}"
    steps += [f"Total volume = {add} {eq(total)} cm³.", s_txt]
    return _out({"kind": kind, "r": nf(r), "h": nf(h), "pi": pis, **({"h2": nf(p.get("h2"))} if kind == "cylinder_cone" else {})},
                {**d.values(), "volume": nf(total)}, steps, [],
                [_claim("total = sum of parts", abs(float(total) - sum(float(v) for _, _, v in parts)) < 1e-9)])


# --- Money and calendars --------------------------------------------------------------------------

_DENOMS = [F(500), F(200), F(100), F(50), F(20), F(10), F(5), F(2), F(1), F(1, 2)]


def rupees(x: Fraction) -> str:
    return f"₹{x.numerator}" if x.denominator == 1 else f"₹{float(x):.2f}"


def _draw_money(d: Draw, items, s, y0=0.0):
    x = 0.0
    for v in items:
        if v >= 10:
            d.poly(s, _rect(x, y0, x + 1.6, y0 + 0.8), fill="green", op=0.35, color="green")
            d.label(s, (x + 0.8, y0 + 0.4), rupees(v), fs=12)
            x += 1.8
        else:
            d.add("circle", s, c=(x + 0.45, y0 + 0.4), r=0.42, fill="orange", op=0.45, color="orange")
            d.label(s, (x + 0.45, y0 + 0.4), "50p" if v == F(1, 2) else rupees(v), fs=10)
            x += 1.0
    return x


def _money(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["count", "change"], "count")
    d = Draw()
    if kind == "count":
        raw = p.get("items")
        if isinstance(raw, list) and raw and all(isinstance(x, dict) for x in raw):
            # the older money_count shape: [{value, count}]
            raw = [x.get("value") for x in raw for _ in range(max(0, min(int(x.get("count") or 1), 10)))]
        if not isinstance(raw, list) or not 1 <= len(raw) <= 10:
            raise SceneError("items: 1-10 coins or notes, in rupees (0.5 for 50 paise)")
        items = sorted((_frac(v, "item", F(0), F(500)) for v in raw), reverse=True)
        if any(v not in _DENOMS for v in items):
            raise SceneError("only real coins and notes: 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500")
        _draw_money(d, items, 0)
        total = sum(items)
        steps = ["Start with the biggest note or coin and count on.",
                 f"{' + '.join(rupees(v) for v in items)} = {rupees(total)}."]
        if any(v.denominator != 1 for v in items):
            steps.append("Remember: 100 paise = ₹1, so 50 paise is half a rupee.")
        return _out({"kind": kind, "items": [_ft(v) for v in items]}, {**d.values(), "total": rupees(total)}, steps, [],
                    [_claim("total adds up", total == sum(items))])
    price = _frac(p.get("price"), "price", F(0), F(2000))
    paid = _frac(p.get("paid"), "paid", F(0), F(2000))
    if paid < price or (price * 2).denominator != 1 or (paid * 2).denominator != 1:
        raise SceneError("paid must cover the price; use rupees and 50 paise")
    change = paid - price
    give, left = [], change
    for v in _DENOMS:
        while left >= v and len(give) < 10:
            give.append(v)
            left -= v
    if left:
        raise SceneError("change too large to show")
    d.label(0, (2, 2), f"Bill {rupees(price)}", fs=14)
    d.label(0, (6, 2), f"Paid {rupees(paid)}", fs=14)
    _draw_money(d, give, 2)
    steps = [f"The bill is {rupees(price)} and you pay {rupees(paid)}.",
             f"Change = {rupees(paid)} − {rupees(price)} = {rupees(change)}." if change else "No change is due.",
             f"Give it with the fewest notes and coins: {' + '.join(rupees(v) for v in give)}." if give else "",
             f"Check by counting up: {rupees(price)} + {rupees(change)} = {rupees(paid)}."]
    steps = [s for s in steps if s]
    return _out({"kind": kind, "price": _ft(price), "paid": _ft(paid)}, {**d.values(), "change": rupees(change)}, steps, [],
                [_claim("change counted up gives the amount paid", price + sum(give) == paid)])


_MONTHS = list(calendar.month_name)[1:]
_DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


def _calendar(p: dict, c: SceneCtx) -> dict:
    raw = str(p.get("month") or "").strip().capitalize()
    month = _MONTHS.index(raw) + 1 if raw in _MONTHS else _int(p, "month", 1, 12)
    year = _int(p, "year", 1900, 2100)
    n_days = calendar.monthrange(year, month)[1]
    first = dt.date(year, month, 1)
    date = _int(p, "date", 1, n_days, 1)
    add = _int(p, "days", 0, 60, 0)
    d = Draw()
    heads = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    for i, h in enumerate(heads):
        d.label(0, (i + 0.5, 0.5), h, fs=10, color="muted")
    target = dt.date(year, month, date) + dt.timedelta(days=add)
    has_date = p.get("date") is not None
    s_date, s_target = 2, 3 if has_date else 2
    for day in range(1, n_days + 1):
        idx = first.weekday() + day - 1
        x, y = idx % 7, -(idx // 7)
        d.poly(0, _rect(x, y - 1, x + 1, y), fill="none", color="muted", w=1)
        if day == 1:
            d.poly(1, _rect(x, y - 1, x + 1, y), fill="blue", op=0.3, color="blue")
        if has_date and day == date:
            d.poly(s_date, _rect(x, y - 1, x + 1, y), fill="orange", op=0.5, color="orange")
        if add and target.month == month and target.day == day:
            d.poly(s_target, _rect(x, y - 1, x + 1, y), fill="green", op=0.5, color="green")
        d.label(0, (x + 0.5, y - 0.5), str(day), fs=12)
    name = _MONTHS[month - 1]
    leap = " (a leap year)" if month == 2 and calendar.isleap(year) else (" (not a leap year)" if month == 2 else "")
    steps = [f"{name} {year} has {n_days} days{leap}.", f"1 {name} {year} is a {_DAYS[first.weekday()]}."]
    if p.get("date") is not None:
        steps.append(f"Count along the rows: {date} {name} is a {_DAYS[dt.date(year, month, date).weekday()]}.")
    if add:
        same = target.month == month
        steps.append(f"{add} days after {date} {name} is {target.day} {_MONTHS[target.month - 1]}{'' if same else ' ' + str(target.year)}, "
                     f"a {_DAYS[target.weekday()]}.")
        steps.append(f"Every 7 days the weekday repeats: {add} = 7 × {add // 7} + {add % 7}, so move {add % 7} day{'s' if add % 7 != 1 else ''} on.")
    params = {"month": month, "year": year, **({"date": date} if p.get("date") is not None else {}), **({"days": add} if add else {})}
    return _out(params, {**d.values(), "days": n_days, "first": _DAYS[first.weekday()]}, steps, [],
                [_claim("weekday shift is days mod 7", (dt.date(year, month, date).weekday() + add) % 7 == target.weekday())])


# --- Position words (Class 1-2) ------------------------------------------------------------------

_POS = {
    "inside": "The ball is inside the box.", "outside": "The ball is outside the box.",
    "above": "The bird is above the table.", "below": "The cat is below the table.",
    "on": "The cup is on the table.", "under": "The ball is under the table.",
    "near": "The tree is near the house.", "far": "The tree is far from the house.",
    "left": "The apple is on the left of the banana.", "right": "The banana is on the right of the apple.",
    "top": "The book is on the top shelf.", "bottom": "The toy is on the bottom shelf.",
}


def _position_words(p: dict, c: SceneCtx) -> dict:
    raw = p.get("words")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 4:
        raise SceneError("words: 1-4 position words")
    words = []
    for w in raw:
        w = str(w).strip().lower()
        if w not in _POS:
            raise SceneError(f"position word must be one of {', '.join(_POS)}")
        if not grounded_label(w, c.text):
            raise SceneError(f"the step does not use the word {w!r}")
        if w not in words:
            words.append(w)
    d = Draw()
    for i, w in enumerate(words):
        ox = i * 4.5
        s = i
        if w in ("inside", "outside"):
            d.poly(s, _rect(ox, 0, ox + 2, 1.5), fill="orange", op=0.3)
            d.add("circle", s, c=(ox + 1, 0.6) if w == "inside" else (ox + 3, 0.4), r=0.35, fill="red", op=0.8)
        elif w in ("above", "below", "on", "under"):
            d.poly(s, _rect(ox, 1.2, ox + 3, 1.4), fill="orange", op=0.8)
            d.seg(s, (ox + 0.3, 1.2), (ox + 0.3, 0), color="orange", w=3)
            d.seg(s, (ox + 2.7, 1.2), (ox + 2.7, 0), color="orange", w=3)
            pos = {"above": (ox + 1.5, 2.8), "below": (ox + 1.5, 0.35), "on": (ox + 1.5, 1.75), "under": (ox + 1.5, 0.35)}[w]
            d.add("circle", s, c=pos, r=0.35, fill="red", op=0.8)
        elif w in ("near", "far"):
            d.poly(s, [(ox, 0), (ox + 1.2, 0), (ox + 1.2, 1), (ox + 0.6, 1.6), (ox, 1)], fill="blue", op=0.4)
            tx = ox + (1.8 if w == "near" else 3.6)
            sz = 1 if w == "near" else 0.55
            d.seg(s, (tx, 0), (tx, 0.8 * sz), color="orange", w=3)
            d.add("circle", s, c=(tx, 1.2 * sz), r=0.5 * sz, fill="green", op=0.8)
        elif w in ("left", "right"):
            d.add("circle", s, c=(ox + 0.7, 0.5), r=0.45, fill="red", op=0.8)
            d.add("ellipse", s, c=(ox + 2.5, 0.5), rx=0.8, ry=0.3, fill="orange", op=0.8)
            d.add("arrow", s, a=(ox + 0.7, -0.5) if w == "left" else (ox + 2.5, -0.5), b=(ox + 0.7, -0.1) if w == "left" else (ox + 2.5, -0.1), color="text")
        else:
            for k in range(3):
                d.seg(s, (ox, k * 1.0), (ox + 3, k * 1.0), color="orange", w=3)
            y = 2.0 if w == "top" else 0.0
            d.poly(s, _rect(ox + 1, y, ox + 1.6, y + 0.7), fill="blue", op=0.8)
        d.label(s, (ox + 1.5, -1.1), w, fs=15, color="purple")
    steps = [_POS[w] for w in words]
    return _out({"words": words}, d.values(), steps, [], [_claim("every word is from the step", True)])


R = register
R("place_value_chart", _place_value_chart, 4, 8, grounded=("number",), title="Large numbers: place value",
  guide="{number 1000-999999999}: Indian and international place-value charts, commas, reading")
R("fraction_multiply", _fraction_multiply, 4, 8, title="Multiplying and dividing fractions",
  guide="{kind: of (a/b of n)|multiply (a,b,c,d: area model)|divide (x,y as '3/4')|decimal (x,y tenths like 0.3)}")
R("solid_views", _solid_views, 6, 8, title="Views and cross-sections of solids",
  guide="{kind: views, heights: rows of stack heights (≤3x3, back row first)} or {kind: cut, solid: cube|cuboid|cylinder|cone|sphere, cut: horizontal|vertical}")
R("polynomial_theorem", _polynomial, 9, 10, title="Polynomials: remainder, factor, zeros",
  guide="{kind: remainder|factor, coeffs [highest first, 3-4 ints], a} or {kind: zeros (Class 10), alpha, beta, a}")
R("euclid_postulates", _euclid, 9, 9, title="Euclid's postulates",
  guide="{postulate 1-5; for 5: angle1, angle2 adding to < 180}")
R("division_lemma", _division_lemma, 10, 10, grounded=("a", "b"), title="Euclid's division lemma",
  guide="{a, b ≤ 1000}: a = bq + r repeatedly until r = 0 → HCF, with the squares picture")
R("trig_identity", _trig_identity, 10, 10, title="Trigonometric identities",
  guide="{identity: 1 (sin²+cos²=1) | 2 (1+tan²=sec²) | 3 (1+cot²=cosec²), angle 30|45|60}: from Pythagoras, checked exactly")
R("circle_segment", _circle_segment, 10, 10, grounded=("radius", "angle"), title="Area of a segment",
  guide="{radius, angle 30-150 (60/90/120 exact), pi: 3.14|22/7}: sector − triangle, minor and major segment")
R("combined_solid", _combined_solid, 9, 10, title="Combination of solids",
  guide="{kind: cone_hemisphere|cylinder_cone (h2)|cylinder_hemisphere|capsule (r, h) | frustum (R, r, h), pi}: volume and surface")
R("money", _money, 1, 5, title="Counting money and change",
  guide="{kind: count, items [rupees, 0.5 = 50 paise; or {value, count}]} or {kind: change, price, paid}: fewest notes and coins")
R("calendar_month", _calendar, 3, 5, grounded=("year",), title="Reading a calendar",
  guide="{month (name or 1-12), year, date?, days? (0-60 to add)}: weekdays, leap years, days after")
R("position_words", _position_words, 1, 2, needs_text=True, title="Where is it?",
  guide="{words: 1-4 of inside|outside|above|below|on|under|near|far|left|right|top|bottom} (each word must be in the step)")
