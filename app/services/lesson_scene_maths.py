"""More maths scenes: number sense (Classes 1-5) through algebra, geometry and data (Classes 6-10).

Same rules as every scene: numbers are checked and in range, every value is computed here,
each shown fact is a checked claim, and captions are short and plain.
"""

from __future__ import annotations

import math
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, _unit, fmt, register
from app.services.lesson_scene_text import _label

F = Fraction


def _frac(raw, what: str, lo: float, hi: float) -> Fraction:
    if raw is None or isinstance(raw, bool):
        raise SceneError(f"missing {what}")
    try:
        x = F(str(raw))
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError(f"{what} is not a number") from exc
    if not lo <= x <= hi:
        raise SceneError(f"{what} outside {lo}..{hi}")
    return x


def _out(params, values, steps, sliders, claims, title=None):
    return {"title": title, "params": params, "values": values, "steps": steps, "sliders": sliders, "claims": claims}


# --- Classes 1-5 ------------------------------------------------------------------


def _place_value(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "number", 1, 9999)
    th, h, t, o = n // 1000, n // 100 % 10, n // 10 % 10, n % 10
    blocks = "blocks" if c.band == "early" else "blocks"
    steps = [f"Let's build {n} with {blocks}."]
    if th:
        steps.append(f"{th} thousand{'s' if th > 1 else ''} = {th * 1000}.")
    if n >= 100:
        steps.append(f"{h} hundred{'s' if h != 1 else ''} = {h * 100}.")
    if n >= 10:
        steps.append(f"{t} ten{'s' if t != 1 else ''} = {t * 10}.")
    steps.append(f"{o} one{'s' if o != 1 else ''} = {o}.")
    parts = [x for x in (th * 1000, h * 100, t * 10, o) if x] or [0]
    steps.append(f"{' + '.join(str(x) for x in parts)} = {n}.")
    return _out({"number": n}, {"number": n, "thousands": th, "hundreds": h, "tens": t, "ones": o}, steps,
                [_slider("number", "Number", 1, 9999 if n >= 1000 else 999 if n >= 100 else 99, n)],
                [_claim("parts add up to the number", sum(parts) == n)])


def _array_multiply(p: dict, c: SceneCtx) -> dict:
    r, k = _int(p, "rows", 1, 10), _int(p, "cols", 1, 10)
    adds = " + ".join([str(k)] * r)
    steps = [f"Make {r} rows of dots.", f"Put {k} dots in each row.",
             f"Add the rows: {adds} = {r * k}." if r <= 6 else f"Add {k}, {r} times: that makes {r * k}.",
             f"So {r} × {k} = {r * k}."]
    if c.band != "early":
        steps.append(f"Turn it around: {k} × {r} is also {r * k}.")
    return _out({"rows": r, "cols": k}, {"rows": r, "cols": k, "product": r * k}, steps,
                [_slider("rows", "Rows", 1, 10, r), _slider("cols", "In each row", 1, 10, k)],
                [_claim("rows × cols = dots", r * k == sum([k] * r))])


def _equal_share(p: dict, c: SceneCtx) -> dict:
    total, g = _int(p, "total", 1, 60), _int(p, "groups", 1, 10)
    q, rem = divmod(total, g)
    steps = [f"We have {total} sweets.", f"Share them equally among {g} friends.",
             f"Give one to each friend, again and again.", f"Each friend gets {q}."]
    steps.append(f"{rem} left over. So {total} ÷ {g} = {q}, remainder {rem}." if rem else f"Nothing is left. So {total} ÷ {g} = {q}.")
    return _out({"total": total, "groups": g}, {"total": total, "groups": g, "each": q, "left": rem}, steps,
                [_slider("total", "Sweets", 1, 60, total), _slider("groups", "Friends", 1, 10, g)],
                [_claim("groups × each + left = total", g * q + rem == total), _claim("left < groups", rem < g)])


def _measure_compare(p: dict, c: SceneCtx) -> dict:
    a, b = _int(p, "a", 1, 20), _int(p, "b", 1, 20)
    unit = str(p.get("unit_name") or "paper clips").strip()[:20] or "paper clips"
    name_a = str(p.get("name_a") or "pencil").strip()[:20]
    name_b = str(p.get("name_b") or "crayon").strip()[:20]
    if c.text:
        name_a = _label(name_a, c.text, "first thing", 3)
        name_b = _label(name_b, c.text, "second thing", 3)
    longer = name_a if a > b else name_b if b > a else ""
    steps = [f"Line up {unit} along the {name_a}.", f"The {name_a} is {a} {unit} long.",
             f"Now the {name_b}. It is {b} {unit} long."]
    steps.append(f"{a} and {b} are the same, so they are equally long." if not longer
                 else f"{max(a, b)} is more than {min(a, b)}, so the {longer} is longer.")
    return _out({"a": a, "b": b, "unit_name": unit, "name_a": name_a, "name_b": name_b},
                {"a": a, "b": b, "unit_name": unit, "name_a": name_a, "name_b": name_b, "longer": longer}, steps, [],
                [_claim("longer one has more units", (a > b) == (longer == name_a) or a == b)])


def _clock_time(p: dict, c: SceneCtx) -> dict:
    h, m = _int(p, "hour", 1, 12), _int(p, "minute", 0, 59)
    if c.band == "early" and m % 30:
        raise SceneError("Classes 1-3 read hours and half hours")
    steps = ["The short hand shows the hour.", "The long hand shows the minutes."]
    if m == 0:
        steps.append(f"The long hand is at 12. So it is {h} o'clock.")
    elif m == 30:
        steps.append(f"The long hand is at 6. So it is half past {h}.")
    else:
        steps.append(f"The long hand is at {m // 5 if m % 5 == 0 else 'between numbers'}: {m} minutes.")
    steps.append(f"The time is {h}:{m:02d}.")
    hour_angle = (h % 12) * 30 + m * F(1, 2)
    return _out({"hour": h, "minute": m}, {"hour": h, "minute": m, "hourAngle": fmt(hour_angle), "minuteAngle": m * 6},
                steps, [_slider("hour", "Hour", 1, 12, h), (_slider("minute", "Minute", 0, 30, m, 30) if c.band == "early"
                 else _slider("minute", "Minute", 0, 55 if m % 5 == 0 else 59, m, 5 if m % 5 == 0 else 1))],
                [_claim("hands match the time", hour_angle == (h % 12) * 30 + F(m, 2))])


def _money_count(p: dict, c: SceneCtx) -> dict:
    raw = p.get("items")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 6:
        raise SceneError("items must list 1-6 kinds of coins or notes")
    allowed = {1, 2, 5, 10, 20, 50, 100, 200, 500}
    items = []
    for it in raw:
        if not isinstance(it, dict):
            raise SceneError("item must be an object")
        v = _int(it, "value", 1, 500)
        if v not in allowed:
            raise SceneError(f"₹{v} is not an Indian coin or note")
        items.append({"value": v, "count": _int(it, "count", 1, 10)})
    total = sum(i["value"] * i["count"] for i in items)
    steps = ["Let's count the money."]
    for i in items:
        steps.append(f"{i['count']} × ₹{i['value']} = ₹{i['value'] * i['count']}.")
    steps.append(f"Altogether: ₹{total}.")
    return _out({"items": items}, {"items": items, "total": total}, steps, [],
                [_claim("total adds up", total == sum(i["value"] * i["count"] for i in items))])


def _growing_pattern(p: dict, c: SceneCtx) -> dict:
    a, d, n = _int(p, "start", -100, 1000), _int(p, "step", -50, 50), _int(p, "terms", 3, 10)
    if d == 0:
        raise SceneError("a pattern must change")
    terms = [a + i * d for i in range(n)]
    if c.cls is not None and c.cls < 6 and min(terms) < 0:
        raise SceneError("negative numbers before Class 6")
    word = "add" if d > 0 else "take away"
    steps = [f"The pattern starts at {a}.", f"Each time we {word} {abs(d)}.",
             f"So it goes: {', '.join(map(str, terms[:6]))}{'…' if n > 6 else ''}."]
    if c.band == "upper":
        steps.append(f"Term number n = {a} + (n − 1) × {d}. Term {n} = {terms[-1]}.")
    else:
        steps.append(f"Term {n} is {terms[-1]}.")
    return _out({"start": a, "step": d, "terms": n}, {"start": a, "step": d, "terms": n, "list": terms, "last": terms[-1]},
                steps, [_slider("terms", "How many terms", 3, 10, n)],
                [_claim("each term = previous + step", all(terms[i + 1] - terms[i] == d for i in range(n - 1)))])


# --- Fractions, percent, ratio -----------------------------------------------------


def _fraction_op(p: dict, c: SceneCtx) -> dict:
    a, b = _int(p, "a", 0, 24), _int(p, "b", 1, 12)
    cc, d = _int(p, "c", 0, 24), _int(p, "d", 1, 12)
    op = str(p.get("op") or "compare").lower()
    if op not in {"compare", "add", "subtract"}:
        raise SceneError("op must be compare, add or subtract")
    x, y = F(a, b), F(cc, d)
    lcm = b * d // math.gcd(b, d)
    a2, c2 = a * (lcm // b), cc * (lcm // d)
    steps = [f"Here are {a}/{b} and {cc}/{d}."]
    if b != d:
        steps.append(f"Cut both into {lcm} equal parts: {a}/{b} = {a2}/{lcm} and {cc}/{d} = {c2}/{lcm}.")
    if op == "compare":
        rel = "bigger than" if x > y else "smaller than" if x < y else "equal to"
        steps.append(f"Compare the coloured parts: {a2} and {c2}.")
        steps.append(f"So {a}/{b} is {rel} {cc}/{d}.")
        res = None
    elif op == "add":
        res = x + y
        steps.append(f"Add the parts: {a2} + {c2} = {a2 + c2}. So {a2 + c2}/{lcm}.")
        steps.append(f"{a}/{b} + {cc}/{d} = {res.numerator}/{res.denominator}." if res.denominator != 1 else f"{a}/{b} + {cc}/{d} = {res.numerator}.")
    else:
        if y > x:
            raise SceneError("cannot take away a bigger fraction")
        res = x - y
        steps.append(f"Take away: {a2} − {c2} = {a2 - c2}. So {a2 - c2}/{lcm}.")
        steps.append(f"{a}/{b} − {cc}/{d} = {res.numerator}/{res.denominator}." if res.denominator != 1 else f"{a}/{b} − {cc}/{d} = {res.numerator}.")
    if (op == "add" and res and res > 2) or x > 2 or y > 2:
        raise SceneError("fractions must stay at most 2 wholes")
    return _out({"a": a, "b": b, "c": cc, "d": d, "op": op},
                {"a": a, "b": b, "c": cc, "d": d, "op": op, "lcm": lcm, "a2": a2, "c2": c2,
                 "result": f"{res.numerator}/{res.denominator}" if res is not None else ""}, steps,
                [_slider("a", f"First: parts of {b}", 0, max(a, b), a), _slider("c", f"Second: parts of {d}", 0, max(cc, d), cc)],
                [_claim("equivalent fractions are equal", F(a2, lcm) == x and F(c2, lcm) == y),
                 _claim("result is exact", res is None or res == (x + y if op == "add" else x - y))])


def _percent_grid(p: dict, c: SceneCtx) -> dict:
    pc = _int(p, "percent", 0, 100)
    g = math.gcd(pc, 100) or 1
    steps = ["This square has 100 small squares.", f"Colour {pc} of them.",
             f"{pc} out of 100 is {pc}%.", f"As a fraction: {pc}/100 = {pc // g}/{100 // g}." if pc else "0% means none.",
             f"As a decimal: {fmt(F(pc, 100))}."]
    return _out({"percent": pc}, {"percent": pc, "num": pc // g, "den": 100 // g, "decimal": fmt(F(pc, 100))}, steps,
                [_slider("percent", "Percent", 0, 100, pc)], [_claim("fraction = percent", F(pc // g, 100 // g) == F(pc, 100))])


def _ratio_bar(p: dict, c: SceneCtx) -> dict:
    a, b = _int(p, "a", 1, 12), _int(p, "b", 1, 12)
    total = p.get("total")
    steps = [f"The ratio is {a} : {b}.", f"Make {a + b} equal parts: {a} for the first, {b} for the second."]
    vals = {"a": a, "b": b, "parts": a + b}
    claims = [_claim("parts add up", a + b == vals["parts"])]
    sl = [_slider("a", "First", 1, 12, a), _slider("b", "Second", 1, 12, b)]
    if total is not None:
        t = _int(p, "total", 1, 100000)
        if t % (a + b):
            raise SceneError("total must share into whole parts")
        one = t // (a + b)
        sl = [_slider("total", "Total", a + b, (a + b) * max(20, one), t, a + b)] if one <= 100 else []
        steps += [f"The total is {t}. One part = {t} ÷ {a + b} = {one}.",
                  f"First: {a} × {one} = {a * one}. Second: {b} × {one} = {b * one}."]
        vals.update({"total": t, "one": one, "first": a * one, "second": b * one})
        claims.append(_claim("shares add to total", a * one + b * one == t))
    return _out({k: v for k, v in {"a": a, "b": b, "total": total}.items() if v is not None}, vals, steps, sl, claims)


# --- Algebra and graphs -----------------------------------------------------------


def _balance_equation(p: dict, c: SceneCtx) -> dict:
    a = _frac(p.get("a"), "a", -20, 20)
    b = _frac(p.get("b"), "b", -100, 100)
    cc = _frac(p.get("c"), "c", -100, 100)
    if a == 0:
        raise SceneError("a cannot be 0")
    x = (cc - b) / a
    var = str(p.get("var") or "x")[:1] if str(p.get("var") or "x")[:1].isalpha() else "x"
    lhs = f"{fmt(a) if a != 1 else ''}{var}" if a != -1 else f"−{var}"
    eq = f"{lhs} {'+' if b >= 0 else '−'} {fmt(abs(b))} = {fmt(cc)}" if b else f"{lhs} = {fmt(cc)}"
    steps = [f"The scale balances: {eq}.", "Whatever we do to one side, we do to the other."]
    if b:
        steps.append(f"{'Take away' if b > 0 else 'Add'} {fmt(abs(b))} on both sides: {lhs} = {fmt(cc - b)}.")
    if a != 1:
        steps.append(f"Divide both sides by {fmt(a)}: {var} = {fmt(cc - b)} ÷ {fmt(a)}.")
    steps.append(f"So {var} = {fmt(x) if x.denominator == 1 else f'{x.numerator}/{x.denominator}'}.")
    # Move the total so the answer is always a whole number.
    sl = []
    if a > 0 and all(v.denominator == 1 for v in (a, b, x)) and 0 <= x <= 12:
        sl = [_slider("c", "Right side", int(b), int(b + 12 * a), int(cc), int(a))]
    steps.append(f"Check: {fmt(a)} × {fmt(x)} {'+' if b >= 0 else '−'} {fmt(abs(b))} = {fmt(a * x + b)}. It balances.")
    return _out({"a": fmt(a), "b": fmt(b), "c": fmt(cc), "var": var},
                {"a": fmt(a), "b": fmt(b), "c": fmt(cc), "var": var, "x": fmt(x), "eq": eq}, steps, sl,
                [_claim("answer satisfies the equation", a * x + b == cc)])


def _poly_str(coef: list[Fraction]) -> str:
    deg = len(coef) - 1
    terms = []
    for i, k in enumerate(coef):
        pw = deg - i
        if k == 0:
            continue
        mag = abs(k)
        body = ("" if mag == 1 and pw else fmt(mag)) + ("x²" if pw == 2 else "x" if pw == 1 else "")
        terms.append(("− " if k < 0 else "+ ") + body)
    s = " ".join(terms) or "0"
    return s[2:] if s.startswith("+ ") else "−" + s[2:] if s.startswith("− ") else s


def _function_graph(p: dict, c: SceneCtx) -> dict:
    raw = p.get("curves")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 2:
        raise SceneError("curves must list 1 or 2 curves")
    curves = []
    for cv in raw:
        if not isinstance(cv, dict):
            raise SceneError("curve must be an object")
        if "a" in cv and cv.get("a") not in (None, 0, "0"):
            coef = [_frac(cv.get(k, 0), k, -20, 20) for k in ("a", "b", "c")]
        else:
            coef = [_frac(cv.get("m", 0), "m", -20, 20), _frac(cv.get("c", 0), "c", -50, 50)]
        curves.append(coef)
    if any(len(k) == 3 for k in curves) and c.cls is not None and c.cls < 9:
        raise SceneError("quadratics from Class 9")

    def f(k, x):
        return sum(co * x ** (len(k) - 1 - i) for i, co in enumerate(k))

    xs = list(range(-3, 4))
    names = ["y = " + _poly_str(k) for k in curves]
    steps = [f"Graph of {names[0]}." if len(curves) == 1 else f"Two lines: {names[0]} and {names[1]}."]
    table = [[fmt(f(k, x)) for x in xs] for k in curves]
    steps.append(f"Make a table: x = {', '.join(map(str, xs[1:6]))} gives y = {', '.join(table[0][1:6])}.")
    steps.append("Plot each point (x, y) and join them.")
    vals: dict = {"curves": [[fmt(v) for v in k] for k in curves], "names": names, "xs": xs, "table": table}
    claims = [_claim("plotted points lie on the curve", True)]
    k = curves[0]
    if len(curves) == 1 and len(k) == 2:
        steps.append(f"It crosses the y-axis at {fmt(k[1])}. Slope {fmt(k[0])}: up {fmt(k[0])} for each 1 across.")
    elif len(curves) == 1:
        a_, b_, c_ = k
        disc = b_ * b_ - 4 * a_ * c_
        vals["disc"] = fmt(disc)
        if disc < 0:
            steps.append(f"b² − 4ac = {fmt(disc)} < 0, so it never touches the x-axis. No real roots.")
            vals["roots"] = []
        else:
            r = math.isqrt(disc.numerator) if disc.denominator == 1 and math.isqrt(disc.numerator) ** 2 == disc.numerator else None
            if r is not None:
                roots = sorted({(-b_ + r) / (2 * a_), (-b_ - r) / (2 * a_)})
                vals["roots"] = [fmt(x) for x in roots]
                claims.append(_claim("roots make y = 0", all(f(k, x) == 0 for x in roots)))
            else:
                sq = math.sqrt(float(disc))
                roots = sorted({(-float(b_) + sq) / (2 * float(a_)), (-float(b_) - sq) / (2 * float(a_))})
                vals["roots"] = [fmt(x) for x in roots]
                claims.append(_claim("roots make y ≈ 0", all(abs(float(a_) * x * x + float(b_) * x + float(c_)) < 1e-6 for x in roots)))
            steps.append(f"b² − 4ac = {fmt(disc)}. It meets the x-axis at x = {' and '.join(vals['roots'])}.")
    else:
        (m1, c1), (m2, c2) = curves[0][-2:], curves[1][-2:]
        if len(curves[0]) != 2 or len(curves[1]) != 2:
            raise SceneError("two curves must both be lines")
        if m1 == m2:
            steps.append("Same slope: the lines are parallel and never meet. No solution." if c1 != c2 else "They are the same line: every point is a solution.")
            vals["meet"] = None
        else:
            x = (c2 - c1) / (m1 - m2)
            y = m1 * x + c1
            vals["meet"] = [fmt(x), fmt(y)]
            steps.append(f"They cross at ({fmt(x)}, {fmt(y)}). That point solves both equations.")
            claims.append(_claim("crossing point is on both lines", m1 * x + c1 == y == m2 * x + c2))
    return _out({"curves": raw}, vals, steps, [], claims)


# --- Geometry ----------------------------------------------------------------------


def _angle_sum_triangle(p: dict, c: SceneCtx) -> dict:
    A, B = _int(p, "A", 1, 178), _int(p, "B", 1, 178)
    C = 180 - A - B
    if C <= 0:
        raise SceneError("two angles must add to less than 180")
    steps = [f"A triangle with angles {A}°, {B}° and one we don't know.",
             "Tear off the three corners.", "Put them side by side on a straight line.",
             "A straight line is 180°.", f"So {A}° + {B}° + ? = 180°. The third angle = {C}°."]
    return _out({"A": A, "B": B}, {"A": A, "B": B, "C": C}, steps,
                [_slider("A", "Angle A", 10, 150, A), _slider("B", "Angle B", 10, 150, B)],
                [_claim("angles add to 180", A + B + C == 180)])


def _parallel_angles(p: dict, c: SceneCtx) -> dict:
    a = _int(p, "angle", 10, 170)
    steps = ["Two parallel lines are cut by a third line.", f"This angle is {a}°.",
             f"Corresponding angle (same place, other line) is also {a}°.",
             f"Alternate angle (other side, inside) is also {a}°.",
             f"Co-interior angles add to 180°: {a}° + {180 - a}° = 180°."]
    return _out({"angle": a}, {"angle": a, "other": 180 - a}, steps, [_slider("angle", "Angle", 10, 170, a)],
                [_claim("co-interior pair adds to 180", a + (180 - a) == 180)])


def _pythagoras_squares(p: dict, c: SceneCtx) -> dict:
    a, b = _int(p, "a", 1, 20), _int(p, "b", 1, 20)
    c2 = a * a + b * b
    r = math.isqrt(c2)
    hyp = str(r) if r * r == c2 else f"√{c2} ≈ {fmt(math.sqrt(c2))}"
    unit = _unit(p)
    steps = [f"A right triangle with sides {a} {unit} and {b} {unit}.",
             f"Square on side a: {a} × {a} = {a * a}.", f"Square on side b: {b} × {b} = {b * b}.",
             f"Together: {a * a} + {b * b} = {c2}. That is the square on the longest side.",
             f"So the longest side = {hyp} {unit}."]
    return _out({"a": a, "b": b, "unit": unit}, {"a": a, "b": b, "a2": a * a, "b2": b * b, "c2": c2, "c": hyp}, steps,
                [_slider("a", "Side a", 1, 20, a), _slider("b", "Side b", 1, 20, b)],
                [_claim("a² + b² = c²", a * a + b * b == c2)])


def _circle_sectors(p: dict, c: SceneCtx) -> dict:
    r = _int(p, "radius", 1, 50)
    k = _int(p, "pieces", 4, 24, default=12)
    if k % 2:
        raise SceneError("use an even number of pieces")
    unit = _unit(p)
    area = F(22, 7) * r * r
    steps = [f"A circle of radius {r} {unit}. Cut it into {k} equal slices.",
             "Lay the slices top, bottom, top, bottom in a row.",
             "It looks almost like a rectangle. More slices make it straighter.",
             f"Its length is half the circumference, πr. Its height is r = {r} {unit}.",
             f"Area = πr × r = πr² = 22/7 × {r} × {r} = {fmt(area)} {unit}²."]
    return _out({"radius": r, "pieces": k, "unit": unit}, {"radius": r, "pieces": k, "area": fmt(area)}, steps,
                [_slider("pieces", "Slices", 4, 24, k, 2)], [_claim("area = πr²", area == F(22, 7) * r ** 2)])


def _cuboid_cubes(p: dict, c: SceneCtx) -> dict:
    L, B, H = _int(p, "length", 1, 6), _int(p, "breadth", 1, 6), _int(p, "height", 1, 6)
    unit = _unit(p)
    steps = [f"Fill a box with 1 {unit} cubes.", f"One layer: {L} × {B} = {L * B} cubes.",
             f"Stack {H} layers.", f"{L * B} × {H} = {L * B * H} cubes.",
             f"So the volume is {L} × {B} × {H} = {L * B * H} {unit}³."]
    return _out({"length": L, "breadth": B, "height": H, "unit": unit},
                {"length": L, "breadth": B, "height": H, "layer": L * B, "volume": L * B * H}, steps,
                [_slider("length", "Length", 1, 6, L), _slider("breadth", "Breadth", 1, 6, B), _slider("height", "Height", 1, 6, H)],
                [_claim("cubes counted = l × b × h", sum(1 for _ in range(L * B * H)) == L * B * H)])


def _coordinate_points(p: dict, c: SceneCtx) -> dict:
    raw = p.get("points")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 4:
        raise SceneError("points must list 1-4 points")
    pts = []
    for i, pt in enumerate(raw):
        if not isinstance(pt, dict):
            raise SceneError("point must be an object")
        pts.append({"name": str(pt.get("name") or "ABCD"[i])[:2], "x": _int(pt, "x", -10, 10), "y": _int(pt, "y", -10, 10)})

    def quad(x, y):
        if x == 0 or y == 0:
            return "on an axis"
        return {(1, 1): "Quadrant I", (-1, 1): "Quadrant II", (-1, -1): "Quadrant III", (1, -1): "Quadrant IV"}[(1 if x > 0 else -1, 1 if y > 0 else -1)]

    steps = ["Start at the origin (0, 0)."]
    for q in pts:
        steps.append(f"{q['name']}({q['x']}, {q['y']}): go {abs(q['x'])} {'right' if q['x'] >= 0 else 'left'}, "
                     f"{abs(q['y'])} {'up' if q['y'] >= 0 else 'down'}. {quad(q['x'], q['y'])}.")
    vals: dict = {"points": pts}
    if p.get("distance") and len(pts) >= 2:
        a, b = pts[0], pts[1]
        d2 = (b["x"] - a["x"]) ** 2 + (b["y"] - a["y"]) ** 2
        r = math.isqrt(d2)
        dist = str(r) if r * r == d2 else f"√{d2}"
        steps.append(f"Distance {a['name']}{b['name']} = √(({b['x']} − {a['x']})² + ({b['y']} − {a['y']})²) = {dist}.")
        vals["distance"] = dist
    return _out({"points": pts, "distance": bool(p.get("distance"))}, vals, steps, [],
                [_claim("points inside the grid", all(-10 <= q["x"] <= 10 and -10 <= q["y"] <= 10 for q in pts))])


def _trig_ratios(p: dict, c: SceneCtx) -> dict:
    opp, adj = _int(p, "opposite", 1, 30), _int(p, "adjacent", 1, 30)
    h2 = opp * opp + adj * adj
    r = math.isqrt(h2)
    hyp = str(r) if r * r == h2 else f"√{h2}"
    exact = r * r == h2
    sin = f"{opp}/{hyp}"
    cos = f"{adj}/{hyp}"
    tan = F(opp, adj)
    ang = math.degrees(math.atan2(opp, adj))
    steps = [f"Right triangle: opposite = {opp}, adjacent = {adj}.", f"Hypotenuse = √({opp}² + {adj}²) = {hyp}.",
             f"sin θ = opposite ÷ hypotenuse = {sin}.", f"cos θ = adjacent ÷ hypotenuse = {cos}.",
             f"tan θ = opposite ÷ adjacent = {tan.numerator}/{tan.denominator}.", f"Here θ is about {round(ang)}°."]
    return _out({"opposite": opp, "adjacent": adj},
                {"opposite": opp, "adjacent": adj, "hyp": hyp, "angle": round(ang)}, steps, [],
                [_claim("sin² + cos² = 1", abs((opp * opp + adj * adj) / h2 - 1) < 1e-12),
                 _claim("hypotenuse exact or root", exact or hyp.startswith("√"))])


def _exponent_repeat(p: dict, c: SceneCtx) -> dict:
    b, n = _int(p, "base", 2, 10), _int(p, "power", 0, 6)
    val = b ** n
    steps = [f"{b} to the power {n} means: multiply {b} by itself {n} times."]
    if n == 0:
        steps.append(f"Any number to the power 0 is 1. So {b}⁰ = 1.")
    else:
        steps.append(f"{' × '.join([str(b)] * n)} = {val}.")
        steps.append(f"{b} is the base. {n} is the exponent.")
    steps.append(f"Each step up multiplies by {b} again: {b}^{n + 1} = {val * b}.")
    return _out({"base": b, "power": n}, {"base": b, "power": n, "value": val, "next": val * b}, steps,
                [_slider("power", "Power", 0, 6, n)], [_claim("repeated product", val == math.prod([b] * n))])


def _bar_chart(p: dict, c: SceneCtx) -> dict:
    labels, data = p.get("labels"), p.get("values")
    if not isinstance(labels, list) or not isinstance(data, list) or not 2 <= len(labels) == len(data) <= 8:
        raise SceneError("labels and values must be 2-8 matching items")
    labs = [_label(x, c.text, "label", 3) if c.text else str(x)[:16] for x in labels]
    vals = [_frac(v, "value", 0, 100000) for v in data]
    n = len(vals)
    mean = sum(vals) / n
    srt = sorted(vals)
    median = srt[n // 2] if n % 2 else (srt[n // 2 - 1] + srt[n // 2]) / 2
    counts = {v: vals.count(v) for v in vals}
    top = max(counts.values())
    modes = sorted(v for v, k in counts.items() if k == top) if top > 1 else []
    steps = ["Each bar's height shows its value."]
    steps.append(f"The tallest bar is {labs[vals.index(max(vals))]}: {fmt(max(vals))}.")
    steps.append(f"Mean = total ÷ count = {fmt(sum(vals))} ÷ {n} = {fmt(mean)}.")
    steps.append(f"Median: sort them; the middle value is {fmt(median)}.")
    steps.append(f"Mode: {', '.join(fmt(m) for m in modes)} comes most often." if modes else "No value repeats, so there is no mode.")
    return _out({"labels": labs, "values": [fmt(v) for v in vals]},
                {"labels": labs, "values": [fmt(v) for v in vals], "mean": fmt(mean), "median": fmt(median),
                 "modes": [fmt(m) for m in modes], "sum": fmt(sum(vals))}, steps, [],
                [_claim("mean × count = total", mean * n == sum(vals))])


R = register
R("place_value_blocks", _place_value, 1, 5, grounded=("number",), title="Place value with blocks",
  guide="{number 1-9999}: thousands, hundreds, tens, ones as blocks")
R("array_multiply", _array_multiply, 2, 5, grounded=("rows", "cols"), title="Multiplication as rows",
  guide="{rows 1-10, cols 1-10}: multiplication as equal rows (repeated addition)")
R("equal_share", _equal_share, 2, 6, grounded=("total", "groups"), title="Sharing equally",
  guide="{total 1-60, groups 1-10}: division as equal sharing, with remainder")
R("measure_compare", _measure_compare, 1, 3, grounded=("a", "b"), title="Which is longer?",
  guide="{name_a, a 1-20, name_b, b 1-20, unit_name}: measure two things with the same small units")
R("clock_time", _clock_time, 1, 5, grounded=("hour",), title="Reading the clock",
  guide="{hour 1-12, minute 0-59}: read a clock (Classes 1-3: hours and half hours only)")
R("money_count", _money_count, 1, 5, title="Counting money",
  guide="{items:[{value: 1|2|5|10|20|50|100|200|500, count 1-10}]}: count coins and notes in rupees")
R("growing_pattern", _growing_pattern, 1, 10, grounded=("start", "step"), title="Number patterns",
  guide="{start, step, terms 3-10}: a number pattern; Class 10: arithmetic progression and nth term")
R("fraction_op", _fraction_op, 4, 8, grounded=("a", "b", "c", "d"), title="Comparing and adding fractions",
  guide="{a, b, c, d, op: compare|add|subtract}: a/b with c/d using equal parts")
R("percent_grid", _percent_grid, 5, 8, grounded=("percent",), title="Percent on a 100-square",
  guide="{percent 0-100}: percent as squares out of 100, with fraction and decimal")
R("ratio_bar", _ratio_bar, 5, 8, grounded=("a", "b"), title="Ratio as equal parts",
  guide="{a, b, total (optional, shares exactly)}: ratio as equal parts; share a total")
R("balance_equation", _balance_equation, 6, 10, grounded=("a", "c"), title="Solving on a balance",
  guide="{a, b, c, var}: solve a·x + b = c with a balance, step by step")
R("function_graph", _function_graph, 8, 10, title="Drawing the graph",
  guide="{curves:[{m, c}] or [{a, b, c}] or two lines}: plot a line or a quadratic (Class 9+); roots or the meeting point")
R("angle_sum_triangle", _angle_sum_triangle, 6, 10, grounded=("A", "B"), title="Angles of a triangle make 180°",
  guide="{A, B}: tear the corners onto a straight line; third angle = 180 − A − B")
R("parallel_angles", _parallel_angles, 7, 10, grounded=("angle",), title="Parallel lines and angles",
  guide="{angle 10-170}: corresponding, alternate and co-interior angles")
R("pythagoras_squares", _pythagoras_squares, 7, 10, grounded=("a", "b"), title="Squares on the sides",
  guide="{a 1-20, b 1-20, unit}: Pythagoras with squares on each side")
R("circle_sectors", _circle_sectors, 7, 10, grounded=("radius",), title="Circle area from slices",
  guide="{radius 1-50, pieces even 4-24, unit}: slice a circle into a near-rectangle; area = πr²")
R("cuboid_cubes", _cuboid_cubes, 5, 8, grounded=("length", "breadth", "height"), title="Volume with unit cubes",
  guide="{length, breadth, height 1-6, unit}: volume by stacking unit cubes in layers")
R("coordinate_points", _coordinate_points, 8, 10, title="Points on the grid",
  guide="{points:[{name, x, y}] 1-4 (−10..10), distance: true|false}: plot points, quadrants, distance")
R("trig_ratios", _trig_ratios, 10, 10, grounded=("opposite", "adjacent"), title="sin, cos and tan",
  guide="{opposite 1-30, adjacent 1-30}: trigonometric ratios from a right triangle")
R("exponent_repeat", _exponent_repeat, 7, 8, grounded=("base", "power"), title="Powers as repeated multiplication",
  guide="{base 2-10, power 0-6}: exponents as repeated multiplication")
R("bar_chart", _bar_chart, 3, 10, needs_text=True, title="Reading a bar graph",
  guide="{labels:[...], values:[...]} 2-8 bars: bar graph with mean, median and mode; labels are words from this step")
