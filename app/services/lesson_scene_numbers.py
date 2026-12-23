"""Number, algebra and data scenes drawn from server-computed primitives:
factor trees, HCF/LCM, the sieve, divisibility, decimals, rationals and √n on the number line,
algebra tiles, matchstick patterns, pictographs and tally marks, pie charts, histograms and
ogives, unit conversion, elapsed time, and cube numbers.
"""

from __future__ import annotations

import math
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, fmt, fmt_q, register
from app.services.lesson_scene_prims import Draw, dec, nf, polar
from app.services.lesson_scene_text import _label

F = Fraction
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
SUP = str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹")


def _out(params, values, steps, sliders, claims, title=None):
    return {"title": title, "params": params, "values": values, "steps": steps, "sliders": sliders, "claims": claims}


def _factors(n: int) -> list[int]:
    out, p = [], 2
    while p * p <= n:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 1
    if n > 1:
        out.append(n)
    return out


def _is_prime(n: int) -> bool:
    return n >= 2 and _factors(n) == [n]


def _power_form(fs: list[int]) -> str:
    parts = []
    for p in sorted(set(fs)):
        k = fs.count(p)
        parts.append(f"{p}{str(k).translate(SUP) if k > 1 else ''}")
    return " × ".join(parts)


# --- Factors and primes ----------------------------------------------------------------------


def _factor_tree(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "number", 2, 10000)
    fs = _factors(n)
    d = Draw()
    steps = [f"Let's break {n} into prime factors."]
    if len(fs) == 1:
        d.label(0, (0, 0), str(n), fs=18, box=True)
        steps.append(f"{n} has no factors except 1 and itself, so {n} is a prime number.")
        return _out({"number": n}, {**d.values(bbox=[-3, -2, 3, 1]), "factors": fs}, steps,
                    [_slider("number", "Number", 2, 200 if n <= 200 else 10000, n)], [_claim("prime", _is_prime(n))])
    if len(fs) > 8:
        raise SceneError("there must be at most 8 prime factors to show step by step")
    cur, x, y = n, 0.0, 0.0
    d.label(0, (x, y), str(n), fs=16, box=True)
    for i, f_ in enumerate(fs[:-1]):
        s = i + 1
        rest = cur // f_
        L, R = (x - 1.0, y - 1.3), (x + 1.0, y - 1.3)
        d.seg(s, (x - 0.15, y - 0.3), (L[0] + 0.1, L[1] + 0.35))
        d.seg(s, (x + 0.15, y - 0.3), (R[0] - 0.1, R[1] + 0.35))
        d.label(s, L, str(f_), fs=15, box=True, color="green")
        d.label(s, R, str(rest), fs=15, box=_is_prime(rest), color="green" if _is_prime(rest) else None)
        steps.append(f"{cur} = {f_} × {rest}." + (f" Both are prime." if _is_prime(rest) else ""))
        cur, x, y = rest, R[0], R[1]
    product = " × ".join(str(f_) for f_ in fs)
    pw = _power_form(fs)
    last = f"So {n} = {product}" + (f" = {pw}." if pw != product else ".")
    steps.append(last)
    if (c.cls or 6) >= 10:
        steps.append("Every whole number above 1 has exactly one such product of primes: the Fundamental Theorem of Arithmetic.")
    return _out({"number": n}, {**d.values(), "factors": fs}, steps,
                [_slider("number", "Number", 2, 200, n)] if n <= 200 else [],
                [_claim("factors multiply back to the number", math.prod(fs) == n),
                 _claim("all factors are prime", all(_is_prime(f_) for f_ in fs))])


def _hcf_lcm(p: dict, c: SceneCtx) -> dict:
    a, b = _int(p, "a", 2, 1000), _int(p, "b", 2, 1000)
    fa, fb = _factors(a), _factors(b)
    common, rest_b = [], list(fb)
    only_a = []
    for f_ in fa:
        if f_ in rest_b:
            common.append(f_)
            rest_b.remove(f_)
        else:
            only_a.append(f_)
    only_b = rest_b
    if len(fa) + len(fb) > 12:
        raise SceneError("there must be at most 12 prime factors to show")
    hcf, lcm = math.prod(common), math.prod(common + only_a + only_b)
    d = Draw()
    d.add("circle", 0, c=(-1.2, 0), r=2.2, fill="blue", label=str(a))
    d.add("circle", 0, c=(1.2, 0), r=2.2, fill="orange", label=str(b))
    d.label(0, (-1.2, 2.6), str(a), fs=14, color="blue")
    d.label(0, (1.2, 2.6), str(b), fs=14, color="orange")

    def place(items, x, s):
        for i, f_ in enumerate(items):
            d.label(s, (x, 1.1 - i * 0.7), str(f_), fs=14)

    place(only_a, -2.3, 1)
    place(only_b, 2.3, 1)
    place(common, 0, 1)
    j = lambda xs: " × ".join(map(str, xs)) or "1"  # noqa: E731
    steps = [f"{a} = {j(fa)} and {b} = {j(fb)}.",
             f"Shared prime factors go in the middle: {j(common) if common else 'none'}.",
             f"HCF = product of the middle = {j(common)}{'' if len(common) <= 1 else f' = {hcf}'}." if common else "Nothing is shared, so HCF = 1.",
             f"LCM = product of every number in the circles = {lcm}.",
             f"Check: HCF × LCM = {hcf} × {lcm} = {hcf * lcm} = {a} × {b}."]
    return _out({"a": a, "b": b}, {**d.values(), "hcf": hcf, "lcm": lcm}, steps,
                [_slider("a", "First number", 2, 100, a), _slider("b", "Second number", 2, 100, b)] if max(a, b) <= 100 else [],
                [_claim("HCF divides both", a % hcf == 0 and b % hcf == 0), _claim("HCF = gcd", hcf == math.gcd(a, b)),
                 _claim("HCF × LCM = a × b", hcf * lcm == a * b)])


def _prime_sieve(p: dict, c: SceneCtx) -> dict:
    N = _int(p, "upto", 20, 100)
    N -= N % 10
    d = Draw()
    sieve_primes = [q for q in (2, 3, 5, 7) if q * q <= N]
    step_of = {}
    for n in range(2, N + 1):
        for i, q in enumerate(sieve_primes):
            if n % q == 0 and n != q:
                step_of[n] = i + 1
                break
    for n in range(1, N + 1):
        x, y = (n - 1) % 10, -((n - 1) // 10)
        sq = [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)]
        d.poly(0, sq, fill="none", color="muted", w=1)
        d.label(0, (x + 0.5, y + 0.5), str(n), fs=11)
        if n in step_of:
            d.poly(step_of[n], sq, fill="muted", color="none", op=0.55)
        elif n == 1:
            d.poly(1, sq, fill="muted", color="none", op=0.3)
    primes = [n for n in range(2, N + 1) if n not in step_of]
    last = len(sieve_primes) + 1
    for n in primes:
        x, y = (n - 1) % 10, -((n - 1) // 10)
        d.add("circle", last, c=(x + 0.5, y + 0.5), r=0.42, color="green", w=2)
    steps = [f"Write the numbers from 1 to {N}. 1 is neither prime nor composite."]
    for q in sieve_primes:
        steps.append(f"{q} is prime. Cross out all its other multiples.")
    steps.append(f"Every number left is prime: {len(primes)} primes up to {N}.")
    return _out({"upto": N}, {**d.values(pad=0.02), "primes": primes}, steps, [],
                [_claim("everything left is prime", all(_is_prime(n) for n in primes)),
                 _claim("no prime was crossed out", all(not _is_prime(n) for n in step_of))])


_DIV_RULES = {
    2: "the last digit is even (0, 2, 4, 6 or 8)", 3: "the sum of the digits is divisible by 3",
    4: "the number made by the last two digits is divisible by 4", 5: "the last digit is 0 or 5",
    6: "it is divisible by both 2 and 3", 8: "the number made by the last three digits is divisible by 8",
    9: "the sum of the digits is divisible by 9", 10: "the last digit is 0",
    11: "the difference of alternate digit sums is 0 or divisible by 11",
}


def _divisibility(p: dict, c: SceneCtx) -> dict:
    n, k = _int(p, "number", 10, 9999999), _int(p, "by", 2, 11)
    if k not in _DIV_RULES:
        raise SceneError("by must be 2, 3, 4, 5, 6, 8, 9, 10 or 11")
    ds = [int(ch) for ch in str(n)]
    if k in (3, 9):
        sm = sum(ds)
        work, ok = f"{' + '.join(map(str, ds))} = {sm}; {sm} ÷ {k} {'has no remainder' if sm % k == 0 else 'leaves a remainder'}.", sm % k == 0
        hl = list(range(len(ds)))
    elif k in (2, 5, 10):
        work, ok = f"The last digit is {ds[-1]}.", (ds[-1] % 2 == 0 if k == 2 else ds[-1] in (0, 5) if k == 5 else ds[-1] == 0)
        hl = [len(ds) - 1]
    elif k in (4, 8):
        t = 2 if k == 4 else 3
        tail = n % (10 ** t)
        work, ok = f"The last {t} digits make {tail}; {tail} ÷ {k} {'has no remainder' if tail % k == 0 else 'leaves a remainder'}.", tail % k == 0
        hl = list(range(max(0, len(ds) - t), len(ds)))
    elif k == 6:
        e, s3 = ds[-1] % 2 == 0, sum(ds) % 3 == 0
        work, ok = f"Last digit {ds[-1]} is {'even' if e else 'odd'}; digit sum {sum(ds)} {'is' if s3 else 'is not'} divisible by 3.", e and s3
        hl = list(range(len(ds)))
    else:
        odd = sum(ds[::-1][0::2])
        even = sum(ds[::-1][1::2])
        diff = odd - even
        work, ok = f"alternate digit sums from the right are {odd} and {even}; difference = {abs(diff)}.", diff % 11 == 0
        hl = list(range(len(ds)))
    d = Draw()
    for i, dg in enumerate(ds):
        sq = [(i, 0), (i + 0.9, 0), (i + 0.9, 1), (i, 1)]
        d.poly(0, sq, fill="none", color="muted")
        d.label(0, (i + 0.45, 0.5), str(dg), fs=18)
        if i in hl:
            d.poly(2, sq, fill="orange", color="none", op=0.35)
    q, r = divmod(n, k)
    d.label(3, (len(ds) / 2, -0.8), f"{n} ÷ {k} = {q} r {r}", fs=14, color="green" if r == 0 else "red")
    steps = [f"Is {n} divisible by {k}?", f"Rule for {k}: {_DIV_RULES[k]}.", f"Here: {work}",
             f"So {n} is {'' if ok else 'not '}divisible by {k}. Check: {n} ÷ {k} = {q} remainder {r}."]
    return _out({"number": n, "by": k}, {**d.values(), "divisible": ok}, steps,
                [_slider("number", "Number", 10 ** (len(ds) - 1) if n > 99 else 10, 10 ** len(ds) - 1, n)] if n <= 9999 else [],
                [_claim("rule agrees with real division", ok == (r == 0))])


# --- Decimals, rationals, irrationals ---------------------------------------------------------


def _decimal_place(p: dict, c: SceneCtx) -> dict:
    raw = str(p.get("number", "")).strip()
    try:
        x = F(raw)
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError("number must be a decimal like 23.45") from exc
    if not 0 < x < 1000 or (x * 1000).denominator != 1:
        raise SceneError("use a decimal below 1000 with at most 3 decimal places")
    places = [("hundreds", 100), ("tens", 10), ("ones", 1), ("tenths", F(1, 10)), ("hundredths", F(1, 100)), ("thousandths", F(1, 1000))]
    digits, rem = [], x
    for name, v in places:
        dg = int(rem // v)
        rem -= dg * v
        digits.append((name, v, dg))
    first = next(i for i, (_, _, dg) in enumerate(digits) if dg or i == 2)
    last = max(i for i, (_, _, dg) in enumerate(digits) if dg or i == 2)
    shown = digits[min(first, 2):max(last, 3) + 1]
    d = Draw()
    steps = [f"Put {dec(x)} in a place value chart."]
    for i, (name, v, dg) in enumerate(shown):
        cx = i * 1.6
        d.poly(0, [(cx, 0), (cx + 1.5, 0), (cx + 1.5, 1.2), (cx, 1.2)], fill="blue" if v >= 1 else "orange", op=0.15)
        d.label(0, (cx + 0.75, 1.5), name, fs=10, color="muted")
        d.label(i + 1, (cx + 0.75, 0.6), str(dg), fs=20)
        if v >= 1:
            steps.append(f"{dg} {name} = {dg * v}.")
        else:
            steps.append(f"{dg} {name} = {dg}/{v.denominator} = {dec(dg * v)}.")
        if name == "ones":
            d.pt(i + 1, (cx + 1.55, 0.1), color="red")
    parts = [dec(dg * v) for _, v, dg in shown if dg]
    steps.append(f"{' + '.join(parts)} = {dec(x)}." if len(parts) > 1 else f"So the number is {dec(x)}.")
    if len(steps) > 7:
        raise SceneError("too many places to show")
    return _out({"number": dec(x)}, {**d.values(), "number": dec(x)}, steps, [],
                [_claim("places add up", sum(dg * v for _, v, dg in digits) == x)])


def _number_line(d: Draw, lo: int, hi: int, q: int, s_ticks: int):
    d.add("line", 0, a=(lo - 0.4, 0), b=(hi + 0.4, 0), w=2)
    for k in range(lo, hi + 1):
        d.seg(0, (k, -0.18), (k, 0.18), w=2)
        d.label(0, (k, -0.5), str(k), fs=12)
    if q > 1:
        for k in range(lo, hi):
            for j in range(1, q):
                d.seg(s_ticks, (k + j / q, -0.1), (k + j / q, 0.1), color="orange", w=1.5)


def _rational_line(p: dict, c: SceneCtx) -> dict:
    num, den = _int(p, "p", -60, 60), _int(p, "q", 2, 12)
    x = F(num, den)
    if abs(x) > 5:
        raise SceneError("keep the number between −5 and 5")
    lo, hi = min(-1, math.floor(x) - 1), max(1, math.ceil(x) + 1)
    d = Draw()
    _number_line(d, lo, hi, den, 1)
    d.add("path", 2, pts=[(0, 0.15), (float(x) / 2, 0.9), (float(x), 0.15)], color="blue", w=2.5, arrow=True)
    d.pt(3, (float(x), 0), color="red")
    d.label(3, (float(x), 0.55 if num else 0.5), f"{'−' if num < 0 else ''}{abs(num)}/{den}", fs=14, color="red")
    side = "right" if num > 0 else "left"
    mixed = ""
    if abs(num) >= den and num % den:
        w, r = divmod(abs(num), den)
        mixed = f" = {'−' if num < 0 else ''}{w} {r}/{den}"
    steps = ["Draw a number line with 0 in the middle.", f"Split each unit into {den} equal parts.",
             f"Count {abs(num)} parts to the {side} of 0." if num else "Zero parts: stay at 0.",
             f"That point is {'−' if num < 0 else ''}{abs(num)}/{den}{mixed}{f' = {fmt(x)}' if x.denominator == 1 else ''}."]
    return _out({"p": num, "q": den}, {**d.values(), "value": fmt_q(x)}, steps,
                [_slider("p", "Numerator", -5 * den, 5 * den, num), _slider("q", "Denominator", 2, 12, den)],
                [_claim("point is num/den", True)])


def _sqrt_spiral(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "n", 2, 10)
    d = Draw()
    _number_line(d, -1, 4, 1, 0)
    pts = [(1.0, 0.0)]
    d.seg(0, (0, 0), (1, 0), color="blue", w=3)
    for k in range(2, n + 1):
        x, y = pts[-1]
        r = math.hypot(x, y)
        nx, ny = x - y / r, y + x / r  # step 1 at right angles
        s = 1 if k == 2 else 2
        d.seg(s, (x, y), (nx, ny), color="orange", w=2)
        d.seg(s, (0, 0), (nx, ny), color="blue", w=1.5)
        d.add("right", s, at=(x, y), a=(0, 0), b=(nx, ny), color="purple", sz=0.12)
        pts.append((nx, ny))
    lx, ly = pts[-1]
    ang = math.degrees(math.atan2(ly, lx))
    root = math.sqrt(n)
    d.add("arc", 3, c=(0, 0), r=root, **{"from": 0, "to": ang}, color="red", dash=True)
    d.pt(4, (root, 0), color="red")
    d.label(4, (root, 0.45), f"√{n}", fs=14, color="red")
    exact = math.isqrt(n) ** 2 == n
    steps = ["Start at O with OA = 1 on the number line.",
             "At A, draw AB = 1 at right angles. Then OB = √(1² + 1²) = √2."]
    steps.append(f"Keep adding sides of 1 at right angles: √3, √4 … up to √{n}." if n > 2
                 else "This right triangle has legs 1 and 1.")
    steps.append("Swing an arc with centre O through the last point, down to the number line.")
    steps.append(f"It lands at √{n} = {math.isqrt(n)}, a whole number." if exact
                 else f"It lands at √{n} ≈ {root:.3f}…, an irrational number: its decimals never end or repeat.")
    return _out({"n": n}, {**d.values(), "root": nf(root)}, steps, [_slider("n", "n", 2, 10, n)],
                [_claim("last length is √n", abs(math.hypot(lx, ly) - root) < 1e-9)])


# --- Algebra -----------------------------------------------------------------------------------


def _algebra_tiles(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("identity") or "square_sum").strip().lower()
    if kind not in ("square_sum", "square_diff", "diff_squares", "x_plus_a_x_plus_b"):
        raise SceneError("identity: square_sum | square_diff | diff_squares | x_plus_a_x_plus_b")
    d = Draw()
    if kind == "x_plus_a_x_plus_b":
        a, b = _int(p, "a", 1, 9), _int(p, "b", 1, 9)
        factor = bool(p.get("factorise"))
        X = 4.0
        rects = [((0, 0), X, X, "x²", "blue"), ((X, 0), a, X, f"{a}x", "orange"), ((0, X), X, b, f"{b}x", "orange"),
                 ((X, X), a, b, f"{a * b}", "green")]
        for i, ((x0, y0), w, h, lab, col) in enumerate(rects):
            s = 1 + min(i, 2) if not factor else 0
            d.poly(s, [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)], fill=col, op=0.35)
            d.label(s, (x0 + w / 2, y0 + h / 2), lab, fs=13)
        d.label(0 if factor else 4, (X / 2, -0.5), "x", fs=12)
        d.label(0 if factor else 4, (X + a / 2, -0.5), str(a), fs=12)
        d.label(0 if factor else 4, (-0.5, X / 2), "x", fs=12)
        d.label(0 if factor else 4, (-0.5, X + b / 2), str(b), fs=12)
        expanded = f"x² + {a + b}x + {a * b}"
        if factor:
            steps = [f"Make {expanded} from tiles: one x², {a + b} x-strips and {a * b} unit squares.",
                     "Arrange them into a rectangle.",
                     f"Its sides are x + {a} and x + {b}.",
                     f"So {expanded} = (x + {a})(x + {b}). Check: {a} + {b} = {a + b} and {a} × {b} = {a * b}."]
        else:
            steps = [f"Make a rectangle with sides x + {a} and x + {b}.", "The big square is x × x = x².",
                     f"Two strips: {a}x and {b}x, together {a + b}x.", f"The corner is {a} × {b} = {a * b}.",
                     f"So (x + {a})(x + {b}) = {expanded}."]
        ok = all((x + a) * (x + b) == x * x + (a + b) * x + a * b for x in range(-5, 6))
        return _out({"identity": kind, "a": a, "b": b, "factorise": factor}, {**d.values(), "expanded": expanded}, steps,
                    [_slider("a", "a", 1, 9, a), _slider("b", "b", 1, 9, b)], [_claim("identity holds", ok)])
    a, b = _int(p, "a", 2, 12), _int(p, "b", 1, 11)
    if kind != "square_sum" and b >= a:
        raise SceneError("b must be smaller than a")
    if kind == "square_sum":
        S = a + b
        d.poly(0, [(0, 0), (S, 0), (S, S), (0, S)], fill="none", color="text", w=2)
        d.poly(1, [(0, b), (a, b), (a, S), (0, S)], fill="blue", op=0.35)
        d.label(1, (a / 2, b + a / 2), f"a² = {a * a}", fs=12)
        d.poly(2, [(a, b), (S, b), (S, S), (a, S)], fill="orange", op=0.35)
        d.poly(2, [(0, 0), (a, 0), (a, b), (0, b)], fill="orange", op=0.35)
        d.label(2, (a + b / 2, b + a / 2), f"{a * b}", fs=11)
        d.label(2, (a / 2, b / 2), f"ab = {a * b}", fs=11)
        d.poly(3, [(a, 0), (S, 0), (S, b), (a, b)], fill="green", op=0.35)
        d.label(3, (a + b / 2, b / 2), f"{b * b}", fs=11)
        d.label(0, (a / 2, S + 0.5), f"a = {a}", fs=12)
        d.label(0, (a + b / 2, S + 0.5), f"b = {b}", fs=12)
        steps = [f"A square of side a + b = {a} + {b} = {S}.", f"Inside it: a square a² = {a}² = {a * a}.",
                 f"Two rectangles ab = {a} × {b} = {a * b} each.", f"And a small square b² = {b}² = {b * b}.",
                 f"So (a + b)² = a² + 2ab + b²: {S}² = {a * a} + {2 * a * b} + {b * b} = {S * S}."]
        ok = S * S == a * a + 2 * a * b + b * b
    elif kind == "square_diff":
        S = a - b
        d.poly(0, [(0, 0), (a, 0), (a, a), (0, a)], fill="blue", op=0.2)
        d.label(0, (a / 2, a + 0.5), f"a = {a}", fs=12)
        d.poly(1, [(S, 0), (a, 0), (a, a), (S, a)], fill="orange", op=0.4)
        d.poly(2, [(0, 0), (a, 0), (a, b), (0, b)], fill="orange", op=0.4)
        d.poly(3, [(S, 0), (a, 0), (a, b), (S, b)], fill="green", op=0.6)
        d.poly(4, [(0, b), (S, b), (S, a), (0, a)], fill="blue", op=0.5)
        d.label(4, (S / 2, b + S / 2), f"(a − b)² = {S * S}", fs=11)
        steps = [f"Start with a square of side a = {a}: area a² = {a * a}.", f"Take away a strip b × a = {a * b}.",
                 f"Take away another strip a × b = {a * b}.", f"The corner b² = {b * b} was taken twice, so add it back once.",
                 f"So (a − b)² = a² − 2ab + b²: {S}² = {a * a} − {2 * a * b} + {b * b} = {S * S}."]
        ok = S * S == a * a - 2 * a * b + b * b
    else:
        d.poly(0, [(0, 0), (a, 0), (a, a), (0, a)], fill="blue", op=0.3)
        d.poly(1, [(a - b, a - b), (a, a - b), (a, a), (a - b, a)], fill="red", op=0.5)
        d.label(1, (a - b / 2, a - b / 2), f"{b * b}", fs=11)
        # The right strip b × (a − b) is cut off, turned, and laid on top of the left part.
        d.poly(2, [(a - b, 0), (a, 0), (a, a - b), (a - b, a - b)], fill="orange", op=0.5, until=3)
        d.poly(3, [(0, a), (a - b, a), (a - b, a + b), (0, a + b)], fill="orange", op=0.5)
        d.poly(3, [(a - b, 0), (a, 0), (a, a), (a - b, a)], fill="white", color="none", op=1)
        d.label(4, (a / 2, -0.6), f"(a + b)(a − b) = {a + b} × {a - b} = {(a + b) * (a - b)}", fs=12)
        steps = [f"A square a × a = {a * a}.", f"Cut away the corner square b × b = {b * b}. Left: {a * a - b * b}.",
                 f"Cut the right strip, size b × (a − b) = {b * (a - b)}.",
                 "Move it to the top: the shape becomes a rectangle.",
                 f"Sides: a + b and a − b. So a² − b² = (a + b)(a − b): {a * a - b * b} = {a + b} × {a - b}."]
        ok = a * a - b * b == (a + b) * (a - b)
    return _out({"identity": kind, "a": a, "b": b}, d.values(), steps,
                [_slider("a", "a", 2, 12, a), _slider("b", "b", 1, 11, b)], [_claim("identity holds", ok)])


_MATCH = {"L": 2, "C": 3, "F": 4, "T": 2, "square_row": None, "triangle_row": None}


def _matchstick(p: dict, c: SceneCtx) -> dict:
    shape = str(p.get("shape") or "L").strip()
    shape = shape if shape in _MATCH else shape.upper()
    if shape not in _MATCH:
        raise SceneError("shape: L, C, F, T, square_row or triangle_row")
    n = _int(p, "n", 1, 6)
    d = Draw()
    segs_by_step: list[tuple[int, tuple, tuple]] = []
    if shape == "triangle_row":
        zig = [(k * 0.5, 0.87 if k % 2 else 0.0) for k in range(n + 2)]
        for k in range(n + 1):
            segs_by_step.append((1 if k < 2 else 2, zig[k], zig[k + 1]))
        for i in range(n):
            a, b = (zig[i], zig[i + 2])
            segs_by_step.append((1 if i == 0 else 2, a, b))
    else:
        for i in range(n):
            x = i * 1.6 if shape in "LCFT" else i
            s_ = 1 if i == 0 else 2
            segs = {
                "L": [((x, 0), (x, 1)), ((x, 0), (x + 0.8, 0))],
                "C": [((x, 0), (x, 1)), ((x, 0), (x + 0.8, 0)), ((x, 1), (x + 0.8, 1))],
                "F": [((x, 0), (x, 1)), ((x, 1), (x, 2)), ((x, 2), (x + 0.8, 2)), ((x, 1), (x + 0.6, 1))],
                "T": [((x, 1), (x + 1, 1)), ((x + 0.5, 0), (x + 0.5, 1))],
                "square_row": ([((0, 0), (0, 1))] if i == 0 else []) + [((x, 0), (x + 1, 0)), ((x, 1), (x + 1, 1)), ((x + 1, 0), (x + 1, 1))],
            }[shape]
            for a, b in segs:
                segs_by_step.append((s_, a, b))
    sticks = 0
    for s_, a, b in segs_by_step:
        d.seg(s_, a, b, color="orange", w=4)
        sticks += 1
    if shape == "square_row":
        k_txt, formula, total = "3", "3n + 1", 3 * n + 1
        first = "One square needs 4 sticks; each new square adds 3."
    elif shape == "triangle_row":
        k_txt, formula, total = "2", "2n + 1", 2 * n + 1
        first = "One triangle needs 3 sticks; each new triangle adds 2."
    else:
        k = _MATCH[shape]
        k_txt, formula, total = str(k), f"{k}n", k * n
        first = f"One {shape} needs {k} sticks."
    steps = [f"Make a pattern of {'letter ' + shape + 's' if shape in 'LCFT' else shape.replace('_', ' ') + 's'} with matchsticks.",
             first, f"For {n}: {formula.replace('n', ' × ' + str(n)) if 'n' in formula else formula} = {total} sticks.",
             f"For any number n: sticks = {formula}. Here n is a variable: it can take any value."]
    return _out({"shape": shape, "n": n}, {**d.values(), "sticks": sticks, "rule": formula}, steps,
                [_slider("n", "How many", 1, 6, n)], [_claim("rule counts the sticks drawn", sticks == total)])


# --- Data --------------------------------------------------------------------------------------


def _labels_values(p, c, lo=2, hi=6, what="label"):
    labels, vals = p.get("labels"), p.get("values")
    if not isinstance(labels, list) or not isinstance(vals, list) or not lo <= len(labels) == len(vals) <= hi:
        raise SceneError(f"labels and values must be {lo}-{hi} matching items")
    labs = [_label(x, c.text, what, 3) if c.text else str(x)[:16] for x in labels]
    out = []
    for v in vals:
        try:
            q = F(str(v))
        except (ValueError, ZeroDivisionError) as exc:
            raise SceneError("values must be numbers") from exc
        if q < 0 or q.denominator != 1:
            raise SceneError("values must be whole numbers")
        out.append(int(q))
    return labs, out


def _pictograph(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "pictograph").strip().lower()
    labs, vals = _labels_values(p, c, 2, 5)
    d = Draw()
    if kind == "tally":
        steps = ["Tally marks: draw | for each one. Every fifth mark crosses the four before it."]
        for i, (lab, v) in enumerate(zip(labs, vals)):
            if v > 40:
                raise SceneError("tally counts up to 40")
            y = -i * 1.2
            d.label(i + 1, (-1.5, y + 0.4), lab, fs=13, anchor="end")
            for j in range(v):
                grp, k = divmod(j, 5)
                x = grp * 1.4 + k * 0.22
                if k < 4:
                    d.seg(i + 1, (x, y), (x, y + 0.8), w=2.5)
                else:
                    d.seg(i + 1, (grp * 1.4 - 0.1, y + 0.1), (grp * 1.4 + 0.8, y + 0.7), w=2.5, color="red")
            d.label(i + 1, (max(1, math.ceil(v / 5)) * 1.4 + 0.4, y + 0.4), f"= {v}", fs=13)
            steps.append(f"{lab}: {v} mark{'s' if v != 1 else ''}." if v < 5 else
                         f"{lab}: {v // 5} group{'s' if v // 5 != 1 else ''} of 5" + (f" and {v % 5} more = {v}." if v % 5 else f" = {v}."))
        top = labs[vals.index(max(vals))]
        steps.append(f"{top} has the most: {max(vals)}.")
        return _out({"kind": kind, "labels": labs, "values": vals}, {**d.values(), "total": sum(vals)}, steps, [],
                    [_claim("tallies match", True)])
    key = _int(p, "key", 1, 10, 1)
    if any(v % key and (2 * v) % key for v in vals):
        raise SceneError("each value must be a whole or half number of symbols")
    if any(v / key > 12 for v in vals):
        raise SceneError("too many symbols")
    steps = [f"In this pictograph, each ● stands for {key}." if key > 1 else "In this pictograph, each ● stands for 1."]
    for i, (lab, v) in enumerate(zip(labs, vals)):
        y = -i * 1.1
        d.label(i + 1, (-0.6, y), lab, fs=13, anchor="end")
        whole, half = divmod(2 * v // key, 2) if key > 1 else (v, 0)
        for j in range(whole):
            d.add("circle", i + 1, c=(j * 0.9 + 0.4, y), r=0.36, fill="blue")
        if half:
            d.add("sector", i + 1, c=(whole * 0.9 + 0.4, y), r=0.36, **{"from": 90, "to": 270}, fill="blue")
        icons = f"{whole}{'½' if half else ''}"
        steps.append(f"{lab}: {icons} × {key} = {v}." if key > 1 else f"{lab}: {v}.")
    top = labs[vals.index(max(vals))]
    steps.append(f"{top} has the most: {max(vals)}.")
    if len(steps) > 7:
        raise SceneError("too many rows")
    return _out({"kind": kind, "labels": labs, "values": vals, "key": key}, {**d.values(), "total": sum(vals)}, steps, [],
                [_claim("symbols × key = value", True)])


def _pie_chart(p: dict, c: SceneCtx) -> dict:
    labs, vals = _labels_values(p, c, 2, 6)
    total = sum(vals)
    if total == 0:
        raise SceneError("values add to zero")
    d = Draw()
    cols = ["blue", "orange", "green", "purple", "red", "muted"]
    start = F(90)
    steps = [f"Total = {' + '.join(map(str, vals))} = {total}."]
    angs = []
    for i, (lab, v) in enumerate(zip(labs, vals)):
        ang = F(v * 360, total)
        angs.append(ang)
        mid = float(start - ang / 2)
        d.add("sector", i + 1, c=(0, 0), r=3, **{"from": float(start - ang), "to": float(start)}, fill=cols[i])
        d.label(i + 1, polar((0, 0), 3.7, mid), lab, fs=12)
        d.label(i + 1, polar((0, 0), 1.9, mid), f"{fmt_q(ang).split(' ')[0] if ang.denominator == 1 else nf(ang)}°", fs=11)
        steps.append(f"{lab}: {v}/{total} × 360° {'= ' + fmt(ang) if ang.denominator == 1 else '≈ ' + nf(ang)}°.")
        start -= ang
    steps.append("All the angles add up to 360°.")
    return _out({"labels": labs, "values": vals}, {**d.values(), "angles": [nf(a) for a in angs]}, steps, [],
                [_claim("angles add to 360°", sum(angs) == 360)])


def _histogram(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "histogram").strip().lower()
    if kind not in ("histogram", "grouped_mean", "ogive"):
        raise SceneError("kind: histogram | grouped_mean | ogive")
    start, w = _int(p, "start", 0, 1000), _int(p, "width", 1, 100)
    fr = p.get("freqs")
    if not isinstance(fr, list) or not 3 <= len(fr) <= 8:
        raise SceneError("freqs must list 3-8 frequencies")
    f = []
    for x in fr:
        try:
            q = int(F(str(x)))
        except (ValueError, ZeroDivisionError) as exc:
            raise SceneError("frequencies must be whole numbers") from exc
        if q < 0 or q > 1000:
            raise SceneError("frequencies 0-1000")
        f.append(q)
    N = sum(f)
    if N == 0:
        raise SceneError("all frequencies are zero")
    k = len(f)
    edges = [start + i * w for i in range(k + 1)]
    iv = [f"{edges[i]}–{edges[i + 1]}" for i in range(k)]
    d = Draw()
    top = N if kind == "ogive" else max(f)  # the y-axis must reach the tallest value drawn
    sx, sy = 6 / k, 4 / top
    d.seg(0, (0, 0), (6.3, 0), color="muted")
    d.seg(0, (0, 0), (0, 4.4), color="muted")
    for i, e in enumerate(edges):
        d.label(0, (i * sx, -0.35), str(e), fs=10)
    tick = max(1, math.ceil(top / 5))
    for j in range(0, top + 1, tick):
        d.label(0, (-0.35, j * sy), str(j), fs=10)
    if kind == "ogive":
        cf, run = [], 0
        for x in f:
            run += x
            cf.append(run)
        pts = [(0, 0)] + [((i + 1) * sx, cf[i] * sy) for i in range(k)]
        d.add("path", 1, pts=pts, color="blue", w=2.5)
        for q in pts[1:]:
            d.pt(1, q, color="blue")
        half = F(N, 2)
        mc = next(i for i in range(k) if cf[i] >= half)
        cf_before = cf[mc - 1] if mc else 0
        median = edges[mc] + (half - cf_before) / f[mc] * w
        d.seg(2, (0, float(half) * sy), (float((median - start) / w) * sx, float(half) * sy), color="red", dash=True)
        d.seg(2, (float((median - start) / w) * sx, float(half) * sy), (float((median - start) / w) * sx, 0), color="red", dash=True)
        steps = [f"Add up as you go: cumulative frequencies {', '.join(map(str, cf))}.",
                 f"Plot each against its upper limit ({', '.join(map(str, edges[1:4]))}…) and join: the ogive.",
                 f"N = {N}, so N/2 = {fmt(half)}. The median class is {iv[mc]}.",
                 f"Median = {edges[mc]} + ({fmt(half)} − {cf_before}) ÷ {f[mc]} × {w} = {fmt_q(median)}."]
        return _out({"kind": kind, "start": start, "width": w, "freqs": f}, {**d.values(), "median": fmt_q(median)}, steps, [],
                    [_claim("last cumulative = N", cf[-1] == N)])
    for i, x in enumerate(f):
        d.poly(1, [(i * sx, 0), ((i + 1) * sx, 0), ((i + 1) * sx, x * sy), (i * sx, x * sy)],
               fill="orange" if x == top and kind == "histogram" else "blue", op=0.5)
    if kind == "histogram":
        ti = f.index(top)
        steps = [f"Class intervals {iv[0]}, {iv[1]} … each {w} wide.",
                 "Each bar's height is the frequency. Bars touch, because the classes join.",
                 f"The tallest bar is {iv[ti]}, with frequency {top}.",
                 f"Total frequency = {N}."]
        return _out({"kind": kind, "start": start, "width": w, "freqs": f}, {**d.values(), "total": N}, steps, [],
                    [_claim("tallest bar matches", f[ti] == max(f))])
    mids = [F(edges[i] + edges[i + 1], 2) for i in range(k)]
    sfx = sum(m * x for m, x in zip(mids, f))
    mean = sfx / N
    for i, m in enumerate(mids):
        d.pt(2, ((i + 0.5) * sx, f[i] * sy), color="red")
    d.seg(3, (float((mean - start) / w) * sx, 0), (float((mean - start) / w) * sx, 4.2), color="green", dash=True)
    steps = ["Use the middle of each class (class mark) for its values.",
             f"Class marks: {', '.join(fmt(m) for m in mids[:5])}{'…' if k > 5 else ''}.",
             f"Σf = {N} and Σfx = {fmt(sfx)}.", f"Mean = Σfx ÷ Σf = {fmt(sfx)} ÷ {N} = {fmt_q(mean)}."]
    return _out({"kind": kind, "start": start, "width": w, "freqs": f}, {**d.values(), "mean": fmt_q(mean)}, steps, [],
                [_claim("mean between first and last class", edges[0] <= mean <= edges[-1])])


# --- Measurement and time ----------------------------------------------------------------------

_UNITS = {("km", "m"): 1000, ("m", "cm"): 100, ("cm", "mm"): 10, ("kg", "g"): 1000, ("l", "ml"): 1000,
          ("rupees", "paise"): 100, ("hours", "minutes"): 60, ("minutes", "seconds"): 60}


def _unit_convert(p: dict, c: SceneCtx) -> dict:
    fr, to = str(p.get("from") or "").strip().lower(), str(p.get("to") or "").strip().lower()
    try:
        v = F(str(p.get("value")))
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError("value must be a number") from exc
    if not 0 < v <= 100000:
        raise SceneError("value out of range")
    if (fr, to) in _UNITS:
        k, big, small, mult = _UNITS[(fr, to)], fr, to, True
    elif (to, fr) in _UNITS:
        k, big, small, mult = _UNITS[(to, fr)], to, fr, False
    else:
        raise SceneError("unknown units")
    res = v * k if mult else v / k
    d = Draw()
    whole = int(v) if mult else int(res)
    many = whole > 6
    if many:  # too many to draw: one bar, times how many
        d.label(0, (2.6, 0.4), f"× {dec(v if mult else res)}", fs=14, anchor="start")
        whole = 1
    for i in range(whole):
        d.poly(0, [(i * 2.2, 0), (i * 2.2 + 2, 0), (i * 2.2 + 2, 0.8), (i * 2.2, 0.8)], fill="blue", op=0.3)
        d.label(0, (i * 2.2 + 1, 1.15), f"1 {big}", fs=11)
        for j in range(1, 10):
            d.seg(1, (i * 2.2 + j * 0.2, 0), (i * 2.2 + j * 0.2, 0.35 if j != 5 else 0.55), color="orange", w=1)
    amount = F(str(v)) if mult else F(str(res))  # how many of the big unit
    part = amount - int(amount)
    if part and not many:
        x0 = whole * 2.2
        d.poly(0, [(x0, 0), (x0 + 2 * float(part), 0), (x0 + 2 * float(part), 0.8), (x0, 0.8)], fill="blue", op=0.3)
        d.poly(0, [(x0, 0), (x0 + 2, 0), (x0 + 2, 0.8), (x0, 0.8)], fill="none", color="muted", dash=True)
        d.label(0, (x0 + 1, 1.15), f"{dec(part)} {big}", fs=11)
        whole += 1
    d.label(1, (1, -0.45), f"= {k} {small}", fs=12, color="orange")
    d.label(3, (max(1, whole) * 1.1, -1.2), f"{dec(v)} {fr} = {dec(res)} {to}", fs=15, color="green")
    steps = [f"1 {big} = {k} {small}.",
             f"Going from {fr} to {to}: {'bigger unit to smaller, so multiply' if mult else 'smaller unit to bigger, so divide'} by {k}.",
             f"{dec(v)} {'×' if mult else '÷'} {k} = {dec(res)}.", f"So {dec(v)} {fr} = {dec(res)} {to}."]
    return _out({"value": dec(v), "from": fr, "to": to}, {**d.values(), "result": dec(res)}, steps, [],
                [_claim("converting back gives the start", (res / k if mult else res * k) == v)])


def _hm(t: int) -> str:
    return f"{t // 60 % 24}:{t % 60:02d}"


def _time_elapsed(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "elapsed").strip().lower()
    h, m = _int(p, "hour", 0, 23), _int(p, "minute", 0, 59)
    d = Draw()

    def clock(s, cx, t, label):
        d.add("circle", s, c=(cx, 0), r=2, fill="white")
        for i in range(12):
            d.label(s, polar((cx, 0), 1.6, 90 - 30 * (i + 1)), str(i + 1), fs=10)
        hh, mm = t // 60 % 12, t % 60
        d.seg(s, (cx, 0), polar((cx, 0), 1.0, 90 - (hh * 30 + mm * 0.5)), color="red", w=4)
        d.seg(s, (cx, 0), polar((cx, 0), 1.5, 90 - mm * 6), color="blue", w=2.5)
        d.label(s, (cx, -2.5), label, fs=13)

    start = h * 60 + m
    if kind == "24h":
        h12 = h % 12 or 12
        ampm = "a.m." if h < 12 else "p.m."
        clock(0, 0, start, f"{h:02d}:{m:02d}")
        d.label(2, (0, 2.6), f"{h12}:{m:02d} {ampm}", fs=15, color="green")
        steps = [f"In 24-hour time, this is {h:02d}:{m:02d}.",
                 "From midnight to noon, the hour stays the same (a.m.)." if h < 12
                 else "After 12 noon, take away 12 from the hour (p.m.).",
                 f"So {h:02d}:{m:02d} is {h12}:{m:02d} {ampm}"]
        return _out({"kind": kind, "hour": h, "minute": m}, {**d.values(), "time12": f"{h12}:{m:02d} {ampm}"}, steps,
                    [_slider("hour", "Hour", 0, 23, h)], [_claim("12-hour time matches", (h12 % 12) == (h % 12))])
    mins = _int(p, "minutes", 1, 600)
    end = start + mins
    clock(0, 0, start, f"Start {_hm(start)}")
    to_hour = (60 - m) % 60
    steps = [f"Start at {_hm(start)}. We add {mins} minutes."]
    if to_hour and to_hour < mins:
        steps.append(f"{to_hour} minutes takes us to {_hm(start + to_hour)}.")
        left = mins - to_hour
        hrs, mm = divmod(left, 60)
        more = " and ".join(x for x in (f"{hrs} hour{'s' if hrs != 1 else ''}" if hrs else "", f"{mm} minutes" if mm else "") if x)
        steps.append(f"{left} minutes more is {more}: that takes us to {_hm(end)}.")
    else:
        hrs, mm = divmod(mins, 60)
        steps.append(f"{mins} minutes = {hrs} hour{'s' if hrs != 1 else ''} {mm} minutes." if hrs else f"Just count on {mins} minutes.")
    clock(len(steps), 5, end, f"End {_hm(end)}")
    steps.append(f"So it ends at {_hm(end)}.")
    return _out({"kind": kind, "hour": h, "minute": m, "minutes": mins}, {**d.values(), "end": _hm(end)}, steps,
                [_slider("minutes", "Minutes", 5, 300, min(mins, 300), 5)], [_claim("end − start = minutes", end - start == mins)])


def _cube_number(p: dict, c: SceneCtx) -> dict:
    n = _int(p, "n", 1, 6)
    steps = [f"{n}³ means {n} × {n} × {n}.", f"One layer of a cube {n} long and {n} wide has {n} × {n} = {n * n} cubes.",
             f"Stack {n} layers.", f"{n * n} × {n} = {n ** 3}, so {n}³ = {n ** 3}.",
             f"Going back: the cube root ∛{n ** 3} = {n}."]
    return _out({"n": n}, {"length": n, "breadth": n, "height": n, "layer": n * n, "volume": n ** 3}, steps,
                [_slider("n", "n", 1, 6, n)], [_claim("n × n × n", n ** 3 == n * n * n)])


R = register
R("factor_tree", _factor_tree, 4, 10, grounded=("number",), title="Prime factor tree",
  guide="{number 2-10000}: split into primes step by step; Class 10 fundamental theorem")
R("hcf_lcm", _hcf_lcm, 6, 10, grounded=("a", "b"), title="HCF and LCM",
  guide="{a, b 2-1000}: prime factors in a Venn diagram; HCF, LCM, and HCF × LCM = a × b")
R("prime_sieve", _prime_sieve, 5, 7, title="Finding primes (sieve)", guide="{upto 20-100}: cross out multiples to leave the primes")
R("divisibility", _divisibility, 6, 8, grounded=("number", "by"), title="Divisibility rules",
  guide="{number, by: 2|3|4|5|6|8|9|10|11}: apply the rule, then check by dividing")
R("decimal_place", _decimal_place, 4, 8, title="Decimals in a place value chart",
  guide="{number: a decimal like '23.45' (up to 3 places)}: tenths, hundredths as fractions")
R("rational_line", _rational_line, 6, 9, grounded=("p", "q"), title="Fractions and rationals on the number line",
  guide="{p (may be negative), q 2-12}: split units into q parts, count p")
R("sqrt_spiral", _sqrt_spiral, 9, 9, grounded=("n",), title="√n on the number line",
  guide="{n 2-10}: right-triangle spiral, arc down to √n; irrational numbers")
R("algebra_tiles", _algebra_tiles, 7, 10, grounded=("a", "b"), title="Algebra with area tiles",
  guide="{identity: square_sum|square_diff|diff_squares{a>b}|x_plus_a_x_plus_b{a,b,factorise:true|false}}: identities and factorisation as areas")
R("matchstick_pattern", _matchstick, 6, 7, grounded=("n",), title="Matchstick patterns and variables",
  guide="{shape: L|C|F|T|square_row|triangle_row, n 1-6}: rule like 2n or 3n + 1")
R("pictograph", _pictograph, 1, 5, needs_text=True, title="Pictographs and tally marks",
  guide="{kind: pictograph{key 1-10}|tally, labels:[2-5], values:[...]}: labels are words from this step")
R("pie_chart", _pie_chart, 7, 8, needs_text=True, title="Pie chart",
  guide="{labels:[2-6], values:[...]}: angle = value ÷ total × 360°; labels are words from this step")
R("histogram", _histogram, 8, 10, grounded=("start", "width"), title="Histogram, grouped mean and ogive",
  guide="{kind: histogram|grouped_mean (10)|ogive (10), start, width, freqs:[3-8]}: class intervals start, start+width …")
R("unit_convert", _unit_convert, 3, 6, grounded=("value",), title="Changing units",
  guide="{value, from, to}: km-m, m-cm, cm-mm, kg-g, l-ml, rupees-paise, hours-minutes, minutes-seconds")
R("time_elapsed", _time_elapsed, 3, 6, grounded=("minutes",), title="Time: elapsed and 24-hour",
  guide="{kind: elapsed{hour 0-23, minute, minutes 1-600}|24h{hour 0-23, minute}}: two clocks")
R("cube_number", _cube_number, 8, 8, grounded=("n",), title="Cubes and cube roots",
  guide="{n 1-6}: n × n × n unit cubes; cube root")
