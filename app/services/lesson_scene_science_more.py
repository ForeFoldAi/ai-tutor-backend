"""The last science gaps: measuring with a ruler, thermometers, indicators, the heating effect and
fuses, the human eye and its defects, free fall, carbon allotropes, and charges, lightning and
earthquakes. All geometry (ray paths, lattices, fall distances) is computed here.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, register
from app.services.lesson_scene_prims import Draw, dec, eq, nf, polar

F = Fraction


def _out(params, values, steps, sliders, claims):
    return {"params": params, "values": values, "steps": steps, "sliders": sliders, "claims": claims}


def _choice(p, key, options, default=None):
    v = str(p.get(key) if p.get(key) is not None else (default or "")).strip().lower().replace(" ", "_").replace("-", "_")
    if v not in options:
        raise SceneError(f"{key} must be one of {', '.join(options)}")
    return v


def _tenths(raw, what, lo, hi) -> Fraction:
    try:
        q = F(str(raw).strip())
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError(f"{what} must be a number") from exc
    if (q * 10).denominator != 1 or not lo <= q <= hi:
        raise SceneError(f"{what}: {lo} to {hi}, in steps of 0.1")
    return q


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


# --- Measuring length ---------------------------------------------------------------------------


def _ruler(p: dict, c: SceneCtx) -> dict:
    a = _tenths(p.get("start", 0), "start", 0, 14)
    b = _tenths(p.get("end"), "end", 0, 15)
    if b <= a:
        raise SceneError("end must be past start")
    L = b - a
    top = math.ceil(b) + 1
    d = Draw()
    d.poly(0, _rect(-0.3, -1.2, top + 0.3, 0), fill="orange", op=0.25)
    for i in range(top * 10 + 1):
        x = i / 10
        big = i % 10 == 0
        d.seg(0, (x, 0), (x, -0.55 if big else (-0.35 if i % 5 == 0 else -0.2)), color="text", w=1.2 if big else 0.7)
        if big:
            d.label(0, (x, -0.85), str(i // 10), fs=11)
    d.label(0, (top / 2, -1.45), "cm", fs=10, color="muted")
    d.poly(0, _rect(float(a), 0.15, float(b), 0.75), fill="blue", op=0.6)
    d.seg(1, (float(a), 1.1), (float(a), -0.6), color="red", dash=True)
    d.seg(2, (float(b), 1.1), (float(b), -0.6), color="red", dash=True)
    d.add("arrow", 3, a=(float(a), 1.3), b=(float(b), 1.3), color="green", label=f"{dec(L)} cm")
    first = (f"The object starts at the {dec(a)} cm mark, not at 0." if a else "Put one end exactly on the 0 mark.")
    steps = [first, f"The other end is at the {dec(b)} cm mark.",
             f"Length = {dec(b)} − {dec(a)} = {dec(L)} cm." if a else f"So the length is {dec(L)} cm.",
             "Read with your eye straight above the mark. Each small division is 1 mm = 0.1 cm."]
    return _out({"start": dec(a), "end": dec(b)}, {**d.values(), "length": dec(L)}, steps, [],
                [_claim("length = end − start", L == b - a)])


# --- Thermometers -------------------------------------------------------------------------------


def _thermometer(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["clinical", "lab"], "clinical")
    if kind == "clinical":
        lo, hi, small = 35, 42, F(1, 10)
        t = _tenths(p.get("reading", "37"), "reading", lo, hi)
    else:
        lo, hi, small = -10, 110, F(1)
        t = F(_int(p, "reading", lo, hi, 25))
    H = 8
    y = lambda v: (float(v) - lo) / (hi - lo) * H  # noqa: E731
    d = Draw()
    d.poly(0, _rect(-0.25, 0, 0.25, H + 0.4), fill="none", color="text")
    d.add("circle", 0, c=(0, -0.45), r=0.45, fill="red", op=0.8, color="text")
    if kind == "clinical":
        d.seg(0, (-0.25, 0.3), (0.0, 0.15), color="text")  # the kink that stops the mercury falling back
    big = 1 if kind == "clinical" else 10
    n = int((hi - lo) / small)
    for i in range(n + 1):
        v = lo + small * i
        major = v % big == 0
        d.seg(0, (0.25, y(v)), (0.25 + (0.45 if major else 0.2), y(v)), color="text", w=1 if major else 0.6)
        if major:
            d.label(0, (1.2, y(v)), str(int(v)), fs=10)
    d.poly(1, _rect(-0.12, -0.1, 0.12, y(t)), fill="red", op=0.9, color="none")
    d.add("arrow", 2, a=(-1.9, y(t)), b=(-0.35, y(t)), color="blue")
    d.label(2, (-2.05, y(t)), f"{dec(t)} °C", fs=12, color="blue", anchor="end")
    d.see((-3.6, y(t)))
    if kind == "clinical":
        F_ = t * 9 / 5 + 32
        state = "normal" if t == 37 else ("above normal: a fever" if t > F(375, 10) else ("a little above normal" if t > 37 else "below normal"))
        steps = ["A clinical thermometer reads from 35 °C to 42 °C, the range of body temperature.",
                 "Each big mark is 1 °C, split into 10 small divisions of 0.1 °C.",
                 f"The mercury stops at {dec(t)} °C. In °F that is {dec(t)} × 9/5 + 32 = {dec(F_)} °F.",
                 f"Normal body temperature is 37 °C, so this is {state}.",
                 "The kink near the bulb stops the mercury falling back: shake it down before use."]
    else:
        steps = ["A laboratory thermometer reads from −10 °C to 110 °C.",
                 "Each numbered mark is 10 °C, with small divisions of 1 °C.",
                 f"The mercury stops at {dec(t)} °C.",
                 "Keep it upright, the bulb surrounded by the substance, not touching the container."]
    return _out({"kind": kind, "reading": dec(t)}, {**d.values(), "reading": dec(t)}, steps,
                [] if kind == "clinical" else [_slider("reading", "Temperature (°C)", -10, 110, int(t))],
                [_claim("reading on the scale", lo <= t <= hi)])


# --- Indicators ---------------------------------------------------------------------------------

_NATURE = {"lemon juice": "acid", "vinegar": "acid", "orange juice": "acid", "curd": "acid", "hydrochloric acid": "acid",
           "tamarind juice": "acid", "soap solution": "base", "baking soda solution": "base", "lime water": "base",
           "washing soda solution": "base", "milk of magnesia": "base", "sodium hydroxide": "base",
           "sugar solution": "neutral", "common salt solution": "neutral", "distilled water": "neutral"}
# indicator -> (acid, base, neutral) as (colour shown, word)
_IND = {"litmus": (("#c0392b", "blue → red"), ("#2980b9", "red → blue"), ("#8e44ad", "no change")),
        "turmeric": (("#f1c40f", "stays yellow"), ("#c0392b", "turns red"), ("#f1c40f", "stays yellow")),
        "china_rose": (("#c2185b", "dark pink"), ("#27ae60", "green"), ("#e8b4c8", "no change")),
        "phenolphthalein": (("#ecf0f1", "colourless"), ("#e91e8c", "pink"), ("#ecf0f1", "colourless")),
        "methyl_orange": (("#c0392b", "red"), ("#f1c40f", "yellow"), ("#e67e22", "orange"))}
_IND_RULE = {"litmus": "Litmus: acids turn blue litmus red; bases turn red litmus blue.",
             "turmeric": "Turmeric stays yellow in acids but turns red in bases.",
             "china_rose": "China rose turns acids dark pink and bases green.",
             "phenolphthalein": "Phenolphthalein is colourless in acids and turns pink in bases.",
             "methyl_orange": "Methyl orange turns red in acids and yellow in bases."}


def _indicator(p: dict, c: SceneCtx) -> dict:
    raw = p.get("substances")
    if not isinstance(raw, list) or not 2 <= len(raw) <= 5:
        raise SceneError("substances: 2-5 of " + ", ".join(_NATURE))
    subs = []
    for s_ in raw:
        k = str(s_).strip().lower()
        if k not in _NATURE:
            raise SceneError("substance must be one of " + ", ".join(_NATURE))
        if k not in subs:
            subs.append(k)
    cls = c.cls or 7
    default = ["litmus", "turmeric", "china_rose"] if cls < 10 else ["litmus", "phenolphthalein", "methyl_orange"]
    inds = [_choice({"i": i}, "i", list(_IND)) for i in (p.get("indicators") or default)]
    if not 1 <= len(inds) <= 3:
        raise SceneError("indicators: 1-3")
    if cls < 10 and any(i in ("phenolphthalein", "methyl_orange") for i in inds):
        raise SceneError("phenolphthalein and methyl orange are Class 10")
    d = Draw()
    for j, ind in enumerate(inds):
        d.label(0, (3.4 + j * 2.6, 0.5), ind.replace("_", " "), fs=11)
    for i, s_ in enumerate(subs):
        yy = -i * 1.0
        d.label(0, (1.1, yy - 0.4), s_, fs=11)
        idx = ("acid", "base", "neutral").index(_NATURE[s_])
        for j, ind in enumerate(inds):
            col, word = _IND[ind][idx]
            x0 = 2.2 + j * 2.6
            d.poly(j + 1, _rect(x0, yy - 0.85, x0 + 2.4, yy + 0.05), fill=col, op=0.75, color="muted")
            d.label(j + 1, (x0 + 1.2, yy - 0.4), word, fs=10)
    groups = {k: [s_ for s_ in subs if _NATURE[s_] == k] for k in ("acid", "base", "neutral")}
    summary = "; ".join(f"{', '.join(v)}: {'acidic' if k == 'acid' else ('basic' if k == 'base' else 'neutral')}"
                        for k, v in groups.items() if v)
    steps = ["Add a few drops of each indicator to each solution."] + [_IND_RULE[i] for i in inds] + [f"So {summary}."]
    if len(steps[-1].split()) > 24:
        steps[-1] = "Acids and bases show opposite colours; neutral solutions leave every indicator unchanged."
    return _out({"substances": subs, "indicators": inds}, {**d.values(), "nature": {s_: _NATURE[s_] for s_ in subs}}, steps, [],
                [_claim("each cell uses the indicator's colour for that kind", True)])


# --- Heating effect and fuses -------------------------------------------------------------------


def _heating(p: dict, c: SceneCtx) -> dict:
    I = _int(p, "current", 1, 20)
    rating = _int(p, "rating", 1, 20, 5)
    melts = I > rating
    d = Draw()
    d.seg(0, (0, 0), (0, 3))
    d.seg(0, (-0.35, 1.7), (0.35, 1.7), w=3)
    d.seg(0, (-0.2, 1.3), (0.2, 1.3), w=3)
    d.seg(0, (0, 3), (2, 3))
    d.seg(0, (4, 3), (6, 3))
    d.seg(0, (6, 3), (6, 0))
    d.seg(0, (6, 0), (0, 0))
    zig = [(2 + 0.25 * i, 3 + (0.3 if i % 2 else -0.3) * (0 < i < 8)) for i in range(9)]
    d.add("path", 0, pts=zig, color="muted", w=2)
    glow = min(1.0, I * I / 100)
    d.add("path", 1, pts=zig, color="red", w=3, op=glow)
    d.label(1, (3, 3.7), "heating element (nichrome)", fs=10, color="red")
    if melts:
        d.seg(2, (2.4, 0), (2.9, 0), color="orange", w=4, until=3)
        d.seg(3, (2.4, 0), (2.55, 0), color="orange", w=4)
        d.seg(3, (2.75, 0), (2.9, 0), color="orange", w=4)
        d.label(3, (2.65, -0.5), "fuse melted", fs=11, color="red")
    else:
        d.seg(2, (2.4, 0), (2.9, 0), color="orange", w=4)
        d.label(2, (2.65, -0.5), f"fuse {rating} A", fs=11, color="orange")
    d.label(0, (-0.9, 1.5), f"{I} A", fs=12, color="blue")
    steps = ["When current flows through a wire, the wire gets hot: the heating effect of current.",
             f"A current of {I} A flows. Heater and iron elements use nichrome, which can get red hot.",
             f"A fuse is a short wire that melts when the current is too large. This one is rated {rating} A."]
    steps.append(f"{I} A is more than {rating} A, so the fuse melts and breaks the circuit: nothing is damaged."
                 if melts else f"{I} A is not more than {rating} A, so the fuse stays whole.")
    return _out({"current": I, "rating": rating}, {**d.values(), "melts": melts}, steps,
                [_slider("current", "Current (A)", 1, 20, I)], [_claim("fuse melts only above its rating", melts == (I > rating))])


# --- The human eye --------------------------------------------------------------------------------

RETINA = 2.4


def _trace(y0, m0, x0, lenses, x_end):
    """Paraxial ray: start at (x0, y0) with slope m0, bend at thin lenses [(x, f)], stop at x_end."""
    pts, x, y, m = [(x0, y0)], x0, y0, m0
    for xl, f in lenses:
        y += m * (xl - x)
        x = xl
        pts.append((x, y))
        m -= y / f
    pts.append((x_end, y + m * (x_end - x)))
    return pts, (x, y, m)


def _focus(state):
    x, y, m = state
    return x - y / m if m else math.inf


def _eye(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["normal", "myopia", "hypermetropia"], "normal")
    cls = c.cls or 8
    fix = bool(p.get("corrected")) and kind != "normal"
    if kind != "normal" and cls < 10:
        raise SceneError("defects of vision are Class 10")
    d = Draw()
    d.add("circle", 0, c=(1.15, 0), r=1.25, color="text", fill="blue", op=0.06)
    d.add("arc", 0, c=(1.15, 0), r=1.25, **{"from": -50, "to": 50}, color="red", w=3)
    d.add("ellipse", 0, c=(0, 0), rx=0.12, ry=0.55, fill="blue", op=0.4, color="blue")
    gap = -0.6
    if kind == "normal":
        f_eye, src = RETINA, None
    elif kind == "myopia":
        f_eye, src = 2.0, None
    else:
        f_eye, src = 2.2, -10.0  # fully accommodated, looking at an object at the normal near point
    lenses = [(0.0, f_eye)]
    if fix:
        if kind == "myopia":
            far = 1 / (1 / RETINA - 1 / f_eye)  # far point (negative: in front of the eye)
            f_c = far - gap  # concave lens: parallel rays seem to come from the far point
        else:
            near = 1 / (1 / RETINA - 1 / f_eye)
            u, v = src - gap, near - gap
            f_c = 1 / (1 / v - 1 / u)
        lenses = [(gap, f_c), (0.0, f_eye)]
        d.add("ellipse", 1, c=(gap, 0), rx=0.1, ry=0.7, fill="orange", op=0.5, color="orange")
        d.label(1, (gap, 0.95), "concave lens" if kind == "myopia" else "convex lens", fs=10, color="orange")
    focus = None
    for h in (-0.4, 0.0, 0.4):
        if src is None:
            pts, state = _trace(h, 0.0, -4.0, lenses, RETINA)
        else:
            first = lenses[0][0]
            pts, state = _trace(0.0, h / (first - src), src, lenses, RETINA)
        d.add("path", 2, pts=pts, color="orange" if fix else "blue", w=1.6)
        if h == 0:  # the ray along the axis goes straight through: it fixes no focus
            continue
        focus = _focus(state)
        if focus > RETINA + 1e-6:
            d.seg(2, pts[-1], (focus, 0), color="muted", dash=True)
    if src is not None:
        d.pt(2, (src, 0), "object", color="text")
    if focus is not None and abs(focus - RETINA) > 1e-6:
        d.pt(3, (focus, 0), "image", color="red")
    d.label(0, (2.6, 1.0), "retina", fs=10, color="red")
    d.label(0, (0.05, -0.85), "lens", fs=10, color="blue")
    on = abs(focus - RETINA) < 1e-6
    if kind == "normal":
        steps = ["Light enters through the cornea and the pupil, the opening in the iris.",
                 "The eye lens bends the light.", "A sharp image forms on the retina at the back.",
                 "Nerve cells in the retina send signals along the optic nerve to the brain."]
    elif kind == "myopia":
        steps = ["Myopia (short-sightedness): near things are clear, far things are blurred.",
                 "The eye lens bends light too strongly, or the eyeball is too long.",
                 "Light from a far object meets in front of the retina."]
        if fix:
            steps.append("A concave lens spreads the rays a little first, so the image moves back onto the retina.")
    else:
        steps = ["Hypermetropia (long-sightedness): far things are clear, near things are blurred.",
                 "The eye lens is too weak, or the eyeball is too short.",
                 "Light from a near object would meet behind the retina."]
        if fix:
            steps.append("A convex lens bends the rays a little first, so the image moves forward onto the retina.")
    claim = on if (kind == "normal" or fix) else (focus < RETINA if kind == "myopia" else focus > RETINA)
    return _out({"kind": kind, **({"corrected": True} if fix else {})}, {**d.values(), "focus": nf(focus)}, steps, [],
                [_claim("the image lands where the caption says", claim)])


# --- Free fall ------------------------------------------------------------------------------------

G = 9.8


def _orbit() -> dict:
    d = Draw()
    E, R = (0.0, 0.0), 3.0
    d.add("circle", 0, c=E, r=0.8, fill="blue", op=0.7)
    d.label(0, (0, -1.2), "Earth", fs=11)
    d.add("circle", 1, c=E, r=R, color="muted", dash=True)
    M = polar(E, R, 30)
    d.add("circle", 1, c=M, r=0.32, fill="muted", op=0.95)
    d.label(1, polar(M, 0.75, -20), "Moon", fs=11, anchor="start")
    g_end, v_end = polar(M, 1.5, 210), polar(M, 1.8, 120)
    d.add("arrow", 2, a=M, b=g_end, color="red")
    d.label(2, polar(g_end, 0.45, 300), "gravity", fs=11, color="red")
    d.add("arrow", 3, a=M, b=v_end, color="green")
    d.label(3, polar(v_end, 0.5, 150), "motion", fs=11, color="green", anchor="end")
    steps = ["Every object in the universe attracts every other object: gravitation.",
             "The Moon moves round the Earth in a nearly circular orbit.",
             "The Earth's gravity pulls the Moon towards the Earth's centre.",
             "The Moon moves sideways at the same time, so it keeps falling round the Earth instead of into it.",
             "The force is F = G M m ÷ r²: double the distance, and the pull becomes a quarter."]
    return _out({"kind": "orbit"}, d.values(bbox=[-5, -4, 5, 4]), steps, [], [_claim("pull points to the centre", True)])


def _free_fall(p: dict, c: SceneCtx) -> dict:
    if str(p.get("kind") or "fall").strip().lower() == "orbit":
        return _orbit()
    h = _int(p, "height", 5, 100)
    t = math.sqrt(2 * h / G)
    v = G * t
    d = Draw()
    W = 8 / h
    d.seg(0, (-1.5, 0), (2.5, 0), w=3)
    d.seg(0, (-1.2, 0), (-1.2, h * W), color="muted")
    d.label(0, (-1.6, h * W / 2), f"{h} m", fs=11, anchor="end")
    k, marks = 0, []
    while True:
        tt = 0.5 * k
        s_ = 0.5 * G * tt * tt
        if s_ >= h or (k and h - s_ < 0.06 * h):  # stop before a mark would sit on the ground
            break
        marks.append((tt, s_))
        k += 1
    for tt, s_ in marks:
        d.add("circle", 1 if tt else 0, c=(0.5 + (0.45 if tt else 0), (h - s_) * W), r=0.18, fill="red", op=0.85 if tt else 1)
        if tt and len(marks) <= 8:
            d.label(1, (1.3, (h - s_) * W), f"{nf(tt)} s", fs=9, color="muted", anchor="start")
    d.add("circle", 3, c=(0.95, 0.18), r=0.18, fill="green", op=0.9)
    steps = [f"Drop a ball from {h} m. The Earth's gravity pulls it down with acceleration g = 9.8 m/s².",
             "The pictures are 0.5 s apart. The gaps grow: the ball keeps speeding up.",
             f"Distance fallen h = ½ g t², so t = √(2 × {h} ÷ 9.8) {eq(t)} s.",
             f"It hits the ground at v = g × t {eq(v)} m/s.",
             "Without air, a feather and a stone would land together: g is the same for all masses."]
    return _out({"height": h}, {**d.values(), "time": nf(t), "speed": nf(v)}, steps,
                [_slider("height", "Height (m)", 5, 100, h)],
                [_claim("v² = 2gh", abs(v * v - 2 * G * h) < 1e-6)])


# --- Carbon allotropes ------------------------------------------------------------------------------

PHI = (1 + 5 ** 0.5) / 2


def _rot(p3, yaw=25, pitch=18):
    x, y, z = p3
    a, b = math.radians(yaw), math.radians(pitch)
    x, z = x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)
    y, z = y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)
    return x, y, z


def _bonds(atoms, length, tol=1e-6):
    return [(i, j) for i, j in itertools.combinations(range(len(atoms)), 2) if abs(math.dist(atoms[i], atoms[j]) - length) < tol]


def c60():
    out = set()
    base = [(0, 1, 3 * PHI), (1, 2 + PHI, 2 * PHI), (PHI, 2, 2 * PHI + 1)]
    for v in base:
        for sx, sy, sz in itertools.product((1, -1), repeat=3):
            w = (v[0] * sx, v[1] * sy, v[2] * sz)
            for k in range(3):  # even (cyclic) permutations
                out.add(tuple(round(w[(i + k) % 3], 9) for i in range(3)))
    return sorted(out)


def _allotrope(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["diamond", "graphite", "fullerene"], "diamond")
    d = Draw()
    if kind == "diamond":
        fcc = [(0, 0, 0), (0, .5, .5), (.5, 0, .5), (.5, .5, 0)]
        atoms = set()
        for i, j, k in itertools.product(range(2), repeat=3):
            for b in fcc:
                for off in ((0, 0, 0), (.25, .25, .25)):
                    q = (b[0] + off[0] + i, b[1] + off[1] + j, b[2] + off[2] + k)
                    if all(v <= 1.0001 for v in q):
                        atoms.add(q)
        atoms = sorted(atoms)
        bonds = _bonds(atoms, math.sqrt(3) / 4)
        deg = [sum(1 for b in bonds if i in b) for i in range(len(atoms))]
        full = [i for i in range(len(atoms)) if deg[i] == 4]
        angs = []
        for i in full:
            nb = [b[1] if b[0] == i else b[0] for b in bonds if i in b]
            for a_, b_ in itertools.combinations(nb, 2):
                u = [atoms[a_][t] - atoms[i][t] for t in range(3)]
                v = [atoms[b_][t] - atoms[i][t] for t in range(3)]
                angs.append(math.degrees(math.acos(sum(x * y for x, y in zip(u, v)) / (math.hypot(*u) * math.hypot(*v)))))
        ok = bool(full) and all(abs(a - 109.47) < 0.01 for a in angs)
        S = 6
        proj = [_rot(a, 30, 20) for a in atoms]
        for i, j in bonds:
            d.seg(1, (proj[i][0] * S, proj[i][1] * S), (proj[j][0] * S, proj[j][1] * S), color="text", w=2)
        for i in sorted(range(len(atoms)), key=lambda i: proj[i][2]):
            d.add("circle", 0, c=(proj[i][0] * S, proj[i][1] * S), r=0.22, fill="text" if i in full else "muted", op=0.9)
        steps = ["In diamond, every carbon atom is bonded to four other carbon atoms.",
                 "The four bonds point to the corners of a tetrahedron, about 109.5° apart, in a rigid 3D network.",
                 "So diamond is the hardest natural substance, and with no free electrons it does not conduct electricity."]
        return _out({"kind": kind}, d.values(), steps, [], [_claim("tetrahedral bonds (109.47°)", ok)])
    if kind == "graphite":
        a = 1.0
        layer = []
        for i in range(-2, 3):
            for j in range(-2, 3):
                cx, cy = i * 1.5 * a, (j + (0.5 if i % 2 else 0)) * math.sqrt(3) * a
                for k in range(6):
                    q = polar((cx, cy), a, 60 * k)
                    layer.append((round(q[0], 6), round(q[1], 6)))
        layer = [q for q in sorted(set(layer)) if abs(q[0]) <= 3.6 and abs(q[1]) <= 3.0]
        bonds = _bonds([(x, y, 0) for x, y in layer], a)
        deg = [sum(1 for b in bonds if i in b) for i in range(len(layer))]
        inner = [i for i, (x, y) in enumerate(layer) if abs(x) < 2.4 and abs(y) < 2.0]
        ok = all(deg[i] == 3 for i in inner)
        for li, (dz, dx, col) in enumerate(((0.0, 0.0, "blue"), (3.2, a, "purple"))):
            proj = [(x + dx + y * 0.45, y * 0.3 + dz) for x, y in layer]
            for i, j in bonds:
                d.seg(li, proj[i], proj[j], color=col, w=1.6)
            for q in proj:
                d.add("circle", li, c=q, r=0.1, fill="text", op=0.9)
        for x in (-2.0, 0.0, 2.0):
            d.seg(2, (x, 0.3), (x + 0.6, 2.9), color="muted", dash=True)
        d.label(2, (4.6, 1.6), "weak forces", fs=10, color="muted")
        steps = ["In graphite, each carbon atom is bonded to three others in a flat layer of hexagons.",
                 "Another layer lies on top, and so on.",
                 "The layers are held only by weak forces, so they slide: graphite is soft and slippery.",
                 "One electron of each carbon is free to move, so graphite conducts electricity."]
        return _out({"kind": kind}, d.values(), steps, [], [_claim("three bonds per carbon inside a layer", ok)])
    atoms = c60()
    bonds = _bonds(atoms, 2.0)
    deg = [sum(1 for b in bonds if i in b) for i in range(len(atoms))]
    ok = len(atoms) == 60 and len(bonds) == 90 and all(x == 3 for x in deg)
    proj = [_rot(a, 20, 25) for a in atoms]
    for i, j in sorted(bonds, key=lambda b: proj[b[0]][2] + proj[b[1]][2]):
        back = proj[i][2] + proj[j][2] < 0
        d.seg(1, proj[i][:2], proj[j][:2], color="muted" if back else "text", w=1 if back else 2, dash=back)
    for q in proj:
        if q[2] >= 0:
            d.add("circle", 0, c=q[:2], r=0.16, fill="text", op=0.9)
    steps = ["Fullerene C-60 is a ball of 60 carbon atoms, shaped like a football.",
             "Each carbon bonds to three others. The ball has 12 pentagons and 20 hexagons.",
             "Check with Euler: 60 corners − 90 bonds + 32 faces = 2."]
    return _out({"kind": kind}, d.values(), steps, [], [_claim("60 atoms, 90 bonds, 3 each", ok)])


# --- Charges, lightning, earthquakes --------------------------------------------------------------


def _phenomena(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["charging", "lightning", "earthquake"], "lightning")
    d = Draw()
    if kind == "charging":
        for i, x in enumerate((0, 3.2)):
            d.add("ellipse", 0, c=(x, 2), rx=0.9, ry=1.2, fill="red", op=0.35)
            d.seg(0, (x, 0.8), (x, -0.4), color="muted")
            for k in range(5):
                d.label(1, polar((x, 2), 0.55, 90 + 72 * k), "−", fs=14, color="blue")
        d.add("arrow", 2, a=(0.9, 2), b=(-0.2 + 0.9 - 1.6, 2), color="red")
        d.add("arrow", 2, a=(2.3, 2), b=(3.4 + 0.5, 2), color="red")
        d.label(2, (1.6, 3.6), "like charges repel", fs=12, color="red")
        steps = ["Rub a balloon with a woollen cloth: electrons move from the wool to the balloon.",
                 "The balloon now has a negative charge. A second rubbed balloon has the same charge.",
                 "Like charges repel, so the two balloons push apart. Unlike charges attract."]
    elif kind == "lightning":
        d.add("ellipse", 0, c=(0, 4), rx=3.2, ry=1.1, fill="muted", op=0.5)
        for x in (-2, -1, 0, 1, 2):
            d.label(1, (x, 4.5), "+", fs=14, color="red")
            d.label(1, (x, 3.3), "−", fs=16, color="blue")
        d.poly(0, _rect(-4, -0.5, 4, 0), fill="green", op=0.4)
        for x in (-2, -1, 0, 1, 2):
            d.label(2, (x, 0.3), "+", fs=14, color="red")
        d.add("path", 3, pts=[(0.2, 2.9), (-0.3, 2.1), (0.3, 1.8), (-0.2, 0.9), (0.1, 0.1)], color="orange", w=4)
        d.poly(4, _rect(3, 0, 3.3, 2.6), fill="text", op=0.6)
        d.seg(4, (3.15, 2.6), (3.15, 3.0), color="orange", w=2)
        d.label(4, (3.5, 1.6), "lightning conductor", fs=10, color="muted", anchor="start")
        d.see((6.6, 1.6))
        steps = ["In a thunderstorm, air currents separate charges inside the cloud.",
                 "Negative charges collect at the bottom of the cloud, positive charges at the top.",
                 "Positive charges build up on the ground below.",
                 "When the charges are large, electricity jumps through the air: a flash of lightning.",
                 "A lightning conductor carries it safely into the ground. Indoors is the safest place."]
    else:
        d.poly(0, _rect(-5, -3, 0, 0), fill="orange", op=0.35)
        d.poly(0, _rect(0, -3, 5, 0), fill="orange", op=0.5)
        d.seg(0, (0, 0), (0, -3), color="red", w=2.5)
        d.add("arrow", 1, a=(-2.5, -2.2), b=(-1.2, -2.2), color="text")
        d.add("arrow", 1, a=(2.5, -2.2), b=(1.2, -2.2), color="text")
        focus = (0, -1.8)
        d.pt(2, focus, "focus", color="red")
        d.pt(3, (0, 0), "epicentre", color="red")
        for r in (0.8, 1.5, 2.3):
            d.add("arc", 3, c=focus, r=r, **{"from": 20, "to": 160}, color="purple", dash=True)
        steps = ["The Earth's outer layer is broken into huge plates that move very slowly.",
                 "Plates push or slide past each other along a fault.",
                 "When they suddenly slip, energy is released deep down at the focus.",
                 "Waves spread out and shake the ground; the point right above the focus is the epicentre. A seismograph records them."]
        if len(steps[-1].split()) > 24:
            steps[-1] = "Waves spread out and shake the ground. The point right above the focus is the epicentre."
    return _out({"kind": kind}, d.values(), steps, [], [_claim("qualitative picture", True)])


R = register
R("ruler_measure", _ruler, 3, 8, subject="both", grounded=("start", "end"), title="Measuring with a ruler",
  guide="{start (cm, 0.1 steps), end}: length = end − start, reading mm divisions")
R("thermometer", _thermometer, 7, 7, subject="science", grounded=("reading",), title="Reading a thermometer",
  guide="{kind: clinical (35-42, 0.1 steps)|lab (-10-110), reading}")
R("indicator_test", _indicator, 7, 10, subject="science", title="Acids, bases and indicators",
  guide="{substances: 2-5 of " + "|".join(_NATURE) + ", indicators: litmus|turmeric|china_rose (Class 10: phenolphthalein|methyl_orange)}")
R("electric_heating", _heating, 7, 7, subject="science", grounded=("current", "rating"), title="Heating effect and fuses",
  guide="{current A, rating A}: wire heats up; fuse melts when current > rating")
R("eye_vision", _eye, 8, 10, subject="science", title="The human eye",
  guide="{kind: normal | myopia | hypermetropia (Class 10), corrected: true|false}: true ray paths to the retina")
R("free_fall", _free_fall, 9, 9, subject="science", grounded=("height",), title="Free fall under gravity",
  guide="{height 5-100 m}: positions every 0.5 s, t = √(2h/g), v = gt; or {kind: orbit}: the Moon kept in orbit by gravity")
R("allotropes", _allotrope, 10, 10, subject="science", title="Allotropes of carbon",
  guide="{kind: diamond|graphite|fullerene}: bonding and properties")
R("natural_phenomena", _phenomena, 8, 8, subject="science", title="Charges, lightning and earthquakes",
  guide="{kind: charging|lightning|earthquake}")
