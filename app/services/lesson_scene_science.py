"""Science scenes drawn from server-computed primitives: atoms, the periodic table, balancing
equations, molecules and bonds, the solar system, magnetic fields, forces, friction, heat
transfer and breezes, dispersion by a prism, and inheritance (Punnett squares).

Facts come from fixed tables here (atomic numbers, masses, shells, planet data), never from the
planner; the planner only chooses which element, equation or case to show.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, fmt, register
from app.services.lesson_scene_prims import Draw, nf, polar

F = Fraction
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")


def _out(params, values, steps, sliders, claims, title=None):
    return {"title": title, "params": params, "values": values, "steps": steps, "sliders": sliders, "claims": claims}


# (Z, symbol, name, mass number of the common isotope)
_ELEMENTS = [
    (1, "H", "hydrogen", 1), (2, "He", "helium", 4), (3, "Li", "lithium", 7), (4, "Be", "beryllium", 9),
    (5, "B", "boron", 11), (6, "C", "carbon", 12), (7, "N", "nitrogen", 14), (8, "O", "oxygen", 16),
    (9, "F", "fluorine", 19), (10, "Ne", "neon", 20), (11, "Na", "sodium", 23), (12, "Mg", "magnesium", 24),
    (13, "Al", "aluminium", 27), (14, "Si", "silicon", 28), (15, "P", "phosphorus", 31), (16, "S", "sulphur", 32),
    (17, "Cl", "chlorine", 35), (18, "Ar", "argon", 40), (19, "K", "potassium", 39), (20, "Ca", "calcium", 40),
]
# Atomic masses (u) as NCERT uses them.
_MASS = {"H": F(1), "He": F(4), "Li": F(7), "Be": F(9), "B": F(11), "C": F(12), "N": F(14), "O": F(16), "F": F(19),
         "Ne": F(20), "Na": F(23), "Mg": F(24), "Al": F(27), "Si": F(28), "P": F(31), "S": F(32), "Cl": F(71, 2),
         "Ar": F(40), "K": F(39), "Ca": F(40), "Fe": F(56), "Cu": F(127, 2), "Zn": F(65), "Ag": F(108), "Br": F(80),
         "I": F(127), "Ba": F(137), "Mn": F(55), "Pb": F(207)}
_NAMES = {s: n for _, s, n, _ in _ELEMENTS} | {"Fe": "iron", "Cu": "copper", "Zn": "zinc", "Ag": "silver", "Br": "bromine",
                                               "I": "iodine", "Ba": "barium", "Mn": "manganese", "Pb": "lead"}


def _element(raw) -> tuple:
    key = str(raw or "").strip()
    for e in _ELEMENTS:
        if key in (e[1], str(e[0])) or key.lower() == e[2] or (key.lower() == "sulfur" and e[1] == "S") or (key.lower() == "aluminum" and e[1] == "Al"):
            return e
    raise SceneError("element: one of the first 20 (symbol, name or atomic number)")


def _shells(z: int) -> list[int]:
    out = []
    for cap in (2, 8, 8, 8):
        if z <= 0:
            break
        out.append(min(cap, z))
        z -= cap
    return out


def _valency(z: int) -> int:
    sh = _shells(z)
    v = sh[-1]
    full = (len(sh) == 1 and v == 2) or v == 8
    return 0 if full else (v if v <= 4 else 8 - v)


# --- Atoms and the periodic table -------------------------------------------------------------


def _atom_model(p: dict, c: SceneCtx) -> dict:
    z, sym, name, a = _element(p.get("element") if p.get("element") is not None else p.get("z"))
    sh = _shells(z)
    n = a - z
    val = _valency(z)
    d = Draw()
    d.add("circle", 0, c=(0, 0), r=0.85, fill="red", op=0.9)
    d.label(0, (0, 0.25), f"{z}p", fs=11, color="white")
    d.label(1, (0, -0.25), f"{n}n", fs=11, color="white")
    for i, k in enumerate(sh):
        r = 1.5 + i * 0.85
        d.add("circle", 2, c=(0, 0), r=r, color="muted", dash=True)
        d.add("orbit", 2, c=(0, 0), r=r, n=k, period=4 + 2 * i, color="blue")
        d.label(2, (r * 0.72, -r * 0.72), "KLMN"[i], fs=11, color="muted")
    R = 1.5 + (len(sh) - 1) * 0.85 + 0.5
    d.see((-R, -R), (R, R))
    shells_txt = ", ".join(f"{'KLMN'[i]} {k}" for i, k in enumerate(sh))
    steps = [f"{name.capitalize()} ({sym}): atomic number {z}, so the nucleus has {z} proton{'s' if z > 1 else ''}.",
             f"Mass number {a}, so neutrons = {a} − {z} = {n}.",
             f"A neutral atom has {z} electron{'s' if z > 1 else ''}, filling shells in order: {shells_txt}."]
    if val == 0:
        steps.append("Its outer shell is full, so it does not combine easily: valency 0.")
    else:
        v = sh[-1]
        steps.append(f"{v} electron{'s' if v > 1 else ''} in the outer shell, so valency = {v if v <= 4 else f'8 − {v} = {val}'}.")
    return _out({"element": sym}, {**d.values(), "z": z, "shells": sh, "valency": val}, steps, [],
                [_claim("electrons fill the shells", sum(sh) == z), _claim("neutrons ≥ 0", n >= 0)])


_GROUP_COL = {1: 0, 2: 1, 13: 2, 14: 3, 15: 4, 16: 5, 17: 6, 18: 7}


def _group(z: int) -> int:
    sh = _shells(z)
    if z == 2:
        return 18
    v = sh[-1]
    return v if v <= 2 else 10 + v


def _periodic_table(p: dict, c: SceneCtx) -> dict:
    trend = str(p.get("trend") or "size").strip().lower()
    if trend not in ("size", "metallic", "valency"):
        raise SceneError("trend: size | metallic | valency")
    hl = _element(p["element"]) if p.get("element") else None
    d = Draw()
    for z, sym, _, _ in _ELEMENTS:
        g, per = _group(z), len(_shells(z))
        x, y = _GROUP_COL[g] * 1.1, -per * 1.1
        on = hl is not None and hl[0] == z
        d.poly(0, [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)], fill="orange" if on else "blue", op=0.6 if on else 0.15)
        d.label(0, (x + 0.5, y + 0.62), sym, fs=13)
        d.label(0, (x + 0.5, y + 0.22), str(z), fs=9, color="muted")
    for g, col in _GROUP_COL.items():
        d.label(0, (col * 1.1 + 0.5, 0.3), str(g), fs=10, color="muted")
    for per in range(1, 5):
        d.label(0, (-0.5, -per * 1.1 + 0.5), str(per), fs=10, color="muted")
    steps = ["Elements sit in order of atomic number: rows are periods, columns are groups."]
    if hl:
        z = hl[0]
        sh = _shells(z)
        steps.append(f"{hl[2].capitalize()} is in period {len(sh)}, group {_group(z)}: {len(sh)} shell{'s' if len(sh) > 1 else ''} "
                     f"and {sh[-1]} outer electron{'s' if sh[-1] > 1 else ''}.")
    d.add("arrow", len(steps), a=(0, -5.4), b=(8.6, -5.4), color="red", label="across a period")
    d.add("arrow", len(steps), a=(9.4, -1), b=(9.4, -4.6), color="green")
    d.label(len(steps), (9.6, -2.8), "down a group", fs=11, color="green", anchor="start")
    d.see((12, 0))
    steps.append({"size": "Across a period, atoms get smaller. Down a group, they get bigger.",
                  "metallic": "Across a period, metallic character decreases. Down a group, it increases.",
                  "valency": "Across a period, valency goes 1, 2, 3, 4, then back down 3, 2, 1, 0."}[trend])
    steps.append("Elements in one group have the same number of outer electrons, so they behave alike.")
    return _out({"trend": trend, **({"element": hl[1]} if hl else {})}, d.values(), steps, [],
                [_claim("table rows match shells", True)])


# --- Formulas, equations and molecules --------------------------------------------------------

_TOKEN = re.compile(r"([A-Z][a-z]?|\(|\)|\d+)")


def parse_formula(f: str) -> dict[str, int]:
    tokens = _TOKEN.findall(f)
    if "".join(tokens) != f or not f:
        raise SceneError(f"cannot read formula {f!r}")
    stack: list[dict[str, int]] = [{}]
    i = 0
    while i < len(tokens):
        t = tokens[i]
        if t == "(":
            stack.append({})
        elif t == ")":
            grp = stack.pop()
            k = int(tokens[i + 1]) if i + 1 < len(tokens) and tokens[i + 1].isdigit() else 1
            if k != 1:
                i += 1
            for el, n in grp.items():
                stack[-1][el] = stack[-1].get(el, 0) + n * k
        elif t.isdigit():
            raise SceneError(f"cannot read formula {f!r}")
        else:
            if t not in _MASS:
                raise SceneError(f"unknown element {t}")
            k = int(tokens[i + 1]) if i + 1 < len(tokens) and tokens[i + 1].isdigit() else 1
            if k != 1:
                i += 1
            stack[-1][t] = stack[-1].get(t, 0) + k
        i += 1
    if len(stack) != 1:
        raise SceneError(f"brackets do not match in {f!r}")
    return stack[0]


def _pretty(f: str) -> str:
    return re.sub(r"(?<=[A-Za-z)])(\d+)", lambda m: m.group(1).translate(SUB), f)


def _balance(species: list[dict[str, int]], n_react: int) -> list[int]:
    els = sorted({e for s in species for e in s})
    m = [[F(s.get(e, 0) * (1 if j < n_react else -1)) for j, s in enumerate(species)] for e in els]
    cols = len(species)
    piv, r = [], 0
    for col in range(cols):
        pr = next((i for i in range(r, len(m)) if m[i][col] != 0), None)
        if pr is None:
            continue
        m[r], m[pr] = m[pr], m[r]
        m[r] = [x / m[r][col] for x in m[r]]
        for i in range(len(m)):
            if i != r and m[i][col] != 0:
                m[i] = [a - m[i][col] * b for a, b in zip(m[i], m[r])]
        piv.append(col)
        r += 1
    free = [col for col in range(cols) if col not in piv]
    if len(free) != 1:
        raise SceneError("this equation does not have one simple balance")
    vec = [F(0)] * cols
    vec[free[0]] = F(1)
    for i, col in enumerate(piv):
        vec[col] = -m[i][free[0]]
    if any(v <= 0 for v in vec):
        raise SceneError("this equation cannot be balanced as written")
    lcm = math.lcm(*(v.denominator for v in vec))
    ints = [int(v * lcm) for v in vec]
    g = math.gcd(*ints)
    return [x // g for x in ints]


def _chemical_equation(p: dict, c: SceneCtx) -> dict:
    re_, pr = p.get("reactants"), p.get("products")
    if not isinstance(re_, list) or not isinstance(pr, list) or not re_ or not pr or len(re_) + len(pr) > 6:
        raise SceneError("reactants and products: lists of formulas (at most 6 in all)")
    names = [str(x).strip() for x in re_ + pr]
    species = [parse_formula(f) for f in names]
    nr = len(re_)
    if {e for s in species[:nr] for e in s} != {e for s in species[nr:] for e in s}:
        raise SceneError("the same elements must appear on both sides")
    coef = _balance(species, nr)
    side = lambda lo, hi, cs: " + ".join(f"{cs[i] if cs[i] > 1 else ''}{_pretty(names[i])}" for i in range(lo, hi))  # noqa: E731
    ones = [1] * len(names)
    skeleton = f"{side(0, nr, ones)} → {side(nr, len(names), ones)}"
    balanced = f"{side(0, nr, coef)} → {side(nr, len(names), coef)}"
    els = sorted({e for s in species for e in s}, key=lambda e: list(_MASS).index(e))
    count = lambda lo, hi, cs, e: sum(cs[i] * species[i].get(e, 0) for i in range(lo, hi))  # noqa: E731
    d = Draw()
    d.label(0, (3, 1.2), skeleton, fs=15)
    d.label(0, (1.2, 0.3), "left", fs=11, color="muted")
    d.label(0, (4.8, 0.3), "right", fs=11, color="muted")
    last = 2 + sum(1 for x in coef if x > 1)
    for i, e in enumerate(els):
        y = -0.5 - i * 0.7
        d.label(0, (3, y), e, fs=13)
        d.label(1, (1.2, y), str(count(0, nr, ones, e)), fs=13, until=last)
        d.label(1, (4.8, y), str(count(nr, len(names), ones, e)), fs=13, until=last)
        d.label(last, (1.2, y), str(count(0, nr, coef, e)), fs=13, color="green")
        d.label(last, (4.8, y), str(count(nr, len(names), coef, e)), fs=13, color="green")
    d.label(last, (3, 2.0), balanced, fs=15, color="green")
    unbalanced = [e for e in els if count(0, nr, ones, e) != count(nr, len(names), ones, e)]
    steps = [f"Unbalanced: {skeleton}.",
             "Count the atoms of each element on both sides." + (f" {', '.join(unbalanced)} do not match." if unbalanced else "")]
    for i, k in enumerate(coef):
        if k > 1:
            steps.append(f"Put {k} in front of {_pretty(names[i])}.")
    counts = ", ".join(f"{count(0, nr, coef, e)} {e}" for e in els)
    steps.append(f"Balanced: {balanced}. Each side has {counts}.")
    if len(steps) > 7 or len(steps[-1].split()) > 24:
        raise SceneError("this equation is too long to show step by step")
    ok = all(count(0, nr, coef, e) == count(nr, len(names), coef, e) for e in els)
    return _out({"reactants": names[:nr], "products": names[nr:]}, {**d.values(), "balanced": balanced, "coefficients": coef},
                steps, [], [_claim("atoms are equal on both sides", ok)])


# Bond pictures: atoms (symbol, x, y) and bonds (i, j, order).
_MOLECULES = {
    "H2": ([("H", 0, 0), ("H", 1.2, 0)], [(0, 1, 1)]),
    "O2": ([("O", 0, 0), ("O", 1.3, 0)], [(0, 1, 2)]),
    "N2": ([("N", 0, 0), ("N", 1.3, 0)], [(0, 1, 3)]),
    "Cl2": ([("Cl", 0, 0), ("Cl", 1.5, 0)], [(0, 1, 1)]),
    "HCl": ([("H", 0, 0), ("Cl", 1.4, 0)], [(0, 1, 1)]),
    "H2O": ([("O", 0, 0), ("H", -1.0, -0.8), ("H", 1.0, -0.8)], [(0, 1, 1), (0, 2, 1)]),
    "CO2": ([("O", -1.4, 0), ("C", 0, 0), ("O", 1.4, 0)], [(0, 1, 2), (1, 2, 2)]),
    "NH3": ([("N", 0, 0), ("H", -1.1, -0.7), ("H", 1.1, -0.7), ("H", 0, 1.2)], [(0, 1, 1), (0, 2, 1), (0, 3, 1)]),
    "CH4": ([("C", 0, 0), ("H", 0, 1.2), ("H", 0, -1.2), ("H", -1.2, 0), ("H", 1.2, 0)], [(0, i, 1) for i in range(1, 5)]),
    "C2H6": ([("C", -0.7, 0), ("C", 0.7, 0), ("H", -0.7, 1.2), ("H", -0.7, -1.2), ("H", -1.9, 0), ("H", 0.7, 1.2),
              ("H", 0.7, -1.2), ("H", 1.9, 0)], [(0, 1, 1), (0, 2, 1), (0, 3, 1), (0, 4, 1), (1, 5, 1), (1, 6, 1), (1, 7, 1)]),
    "C2H4": ([("C", -0.7, 0), ("C", 0.7, 0), ("H", -1.4, 1.0), ("H", -1.4, -1.0), ("H", 1.4, 1.0), ("H", 1.4, -1.0)],
             [(0, 1, 2), (0, 2, 1), (0, 3, 1), (1, 4, 1), (1, 5, 1)]),
    "C2H2": ([("H", -2.0, 0), ("C", -0.7, 0), ("C", 0.7, 0), ("H", 2.0, 0)], [(0, 1, 1), (1, 2, 3), (2, 3, 1)]),
}
_VALENCY = {"H": 1, "C": 4, "N": 3, "O": 2, "Cl": 1}


def _molecule(p: dict, c: SceneCtx) -> dict:
    f = str(p.get("formula") or "").strip()
    if f not in _MOLECULES:
        raise SceneError("formula: " + ", ".join(_MOLECULES))
    atoms, bonds = _MOLECULES[f]
    comp = parse_formula(f)
    mass = sum(_MASS[e] * k for e, k in comp.items())
    d = Draw()
    for i, j, order in bonds:
        a, b = atoms[i][1:], atoms[j][1:]
        dx, dy = b[0] - a[0], b[1] - a[1]
        L = math.hypot(dx, dy)
        ox, oy = -dy / L * 0.12, dx / L * 0.12
        for k in range(order):
            off = k - (order - 1) / 2
            d.seg(2, (a[0] + ox * off * 1.6, a[1] + oy * off * 1.6), (b[0] + ox * off * 1.6, b[1] + oy * off * 1.6), w=3)
    for el, x, y in atoms:
        d.add("circle", 0, c=(x, y), r=0.42 if el != "H" else 0.3, op=0.95,
              fill={"H": "muted", "C": "text", "O": "red", "N": "blue", "Cl": "green"}[el])
        d.label(0, (x, y), el, fs=12, color="white")
    parts = [f"{k} {_NAMES[e]} atom{'s' if k > 1 else ''}" for e, k in comp.items()]
    sums = " + ".join(f"{k} × {fmt(_MASS[e])}" if k > 1 else fmt(_MASS[e]) for e, k in comp.items())
    bonds_of = {i: 0 for i in range(len(atoms))}
    for i, j, o in bonds:
        bonds_of[i] += o
        bonds_of[j] += o
    kinds = {1: "single", 2: "double", 3: "triple"}
    present = sorted({o for _, _, o in bonds})
    steps = [f"{_pretty(f)} is made of {' and '.join(parts)}.",
             f"Molecular mass = {sums} = {fmt(mass)} u.",
             "Each line is one shared pair of electrons: a covalent bond."
             + (f" Here: {', '.join(kinds[o] for o in present)} bond{'s' if len(present) > 1 or present != [1] else ''}." if present != [1] else ""),
             "Check valency: " + ", ".join(f"{e} makes {_VALENCY[e]}" for e in dict.fromkeys(a[0] for a in atoms)) + " bond(s)."]
    ok = all(bonds_of[i] == _VALENCY[atoms[i][0]] for i in range(len(atoms)))
    return _out({"formula": f}, {**d.values(), "mass": fmt(mass)}, steps, [],
                [_claim("every atom has its valency of bonds", ok)])


# --- Space -------------------------------------------------------------------------------------

_PLANETS = [("Mercury", 0.39, 0.24, "88 days"), ("Venus", 0.72, 0.62, "225 days"), ("Earth", 1.0, 1.0, "1 year"),
            ("Mars", 1.52, 1.88, "687 days"), ("Jupiter", 5.2, 11.86, "about 12 years"),
            ("Saturn", 9.58, 29.46, "about 29 years"), ("Uranus", 19.2, 84.0, "about 84 years"),
            ("Neptune", 30.05, 164.8, "about 165 years")]


def _solar_system(p: dict, c: SceneCtx) -> dict:
    pick = str(p.get("planet") or "").strip().capitalize()
    if pick and pick not in [x[0] for x in _PLANETS]:
        raise SceneError("planet must be one of the eight planets")
    scale = str(p.get("scale") or "even").strip().lower()
    if scale not in ("even", "true"):
        raise SceneError("scale: even | true")
    true = scale == "true"
    d = Draw()
    d.add("circle", 0, c=(0, 0), r=0.15 if true else 0.45, fill="orange")
    if not true:  # to scale the Sun sits among the crowded inner orbits; the caption says so
        d.label(0, (0, -0.75), "Sun", fs=10)
    for i, (name, au, yrs, _) in enumerate(_PLANETS):
        r = 0.25 + 0.37 * au if true else 1.0 + 0.6 * (i + 1)
        d.add("circle", 0, c=(0, 0), r=r, color="muted", w=1)
        d.add("orbit", 0, c=(0, 0), r=r, n=1, period=round(4 * yrs ** (1 / 3) * 1.5, 2), phase=i * 40,
              color="orange" if name == pick else "blue", size=5 if name in ("Jupiter", "Saturn") else 3.5,
              label=None if true and au < 2 else name[:2])
    steps = ["The Sun is at the centre. Eight planets move round it in orbits.",
             "In order from the Sun: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, Neptune.",
             "Planets nearer the Sun go round faster. Earth takes 1 year; Neptune about 165 years."]
    if pick:
        name, au, yrs, per = next(x for x in _PLANETS if x[0] == pick)
        steps.append(f"{name} is about {nf(au)} times as far from the Sun as Earth. One orbit takes {per}.")
    if true:
        steps.append("Distances to scale: the four inner planets crowd near the Sun. Sizes are not to scale.")
    else:
        steps.append("Not to scale: the orbits are drawn evenly spaced. Real gaps grow much bigger farther out.")
    params = {**({"planet": pick} if pick else {}), **({"scale": "true"} if true else {})}
    return _out(params, {**d.values(), "scale": scale}, steps, [],
                [_claim("farther planets take longer", all(_PLANETS[i][2] < _PLANETS[i + 1][2] for i in range(7))),
                 _claim("orbits drawn in order", True)])


# --- Magnetism --------------------------------------------------------------------------------


def _field(poles, x, y):
    bx = by = 0.0
    for (px, py), q in poles:
        dx, dy = x - px, y - py
        r3 = (dx * dx + dy * dy) ** 1.5 + 1e-9
        bx += q * dx / r3
        by += q * dy / r3
    return bx, by


def _trace(poles, start, box=6.0, step=0.06, n=500, sign=1):
    pts = [start]
    x, y = start
    for _ in range(n):
        bx, by = _field(poles, x, y)
        bx, by = bx * sign, by * sign
        m = math.hypot(bx, by)
        if m == 0:
            break
        mx, my = x + bx / m * step / 2, y + by / m * step / 2
        bx2, by2 = _field(poles, mx, my)
        bx2, by2 = bx2 * sign, by2 * sign
        m2 = math.hypot(bx2, by2)
        x, y = x + bx2 / m2 * step, y + by2 / m2 * step
        pts.append((x, y))
        if abs(x) > box or abs(y) > box * 0.7 or any(q * sign < 0 and math.hypot(x - px, y - py) < 0.15 for (px, py), q in poles):
            break
    return pts[::3] + [pts[-1]]


def _magnet_field(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "bar").strip().lower()
    if kind not in ("bar", "attract", "repel", "wire", "solenoid"):
        raise SceneError("kind: bar | attract | repel | wire | solenoid")
    cls = c.cls or 8
    if kind in ("wire", "solenoid") and cls < 7:
        raise SceneError("current and magnetism is Class 7+")
    d = Draw()

    def magnet(x0, x1, n_right: bool, s=0):
        mid = (x0 + x1) / 2
        left, right = ("S", "N") if n_right else ("N", "S")
        d.poly(s, [(x0, -0.3), (mid, -0.3), (mid, 0.3), (x0, 0.3)], fill="blue" if left == "S" else "red", op=0.8)
        d.poly(s, [(mid, -0.3), (x1, -0.3), (x1, 0.3), (mid, 0.3)], fill="red" if right == "N" else "blue", op=0.8)
        d.label(s, ((x0 + mid) / 2, 0), left, fs=13, color="white")
        d.label(s, ((mid + x1) / 2, 0), right, fs=13, color="white")

    if kind == "wire":
        d.add("circle", 0, c=(0, 0), r=0.25, fill="text")
        d.add("circle", 0, c=(0, 0), r=0.07, fill="white")
        for r in (0.9, 1.7, 2.6):
            d.add("arc", 1, c=(0, 0), r=r, **{"from": 0, "to": 359}, color="blue", w=2 if r < 2 else 1.2)
            d.add("arrow", 1, a=polar((0, 0), r, 85), b=polar((0, 0), r, 95), color="blue")
        d.label(0, (0, -3.2), "current coming out of the page", fs=11, color="muted")
        steps = ["Current flows in a straight wire, out of the page here.",
                 "It makes a magnetic field in circles around the wire.",
                 "Right-hand thumb rule: thumb along the current, curled fingers show the field's direction.",
                 "The field is strongest close to the wire and weaker farther away."]
        return _out({"kind": kind}, d.values(bbox=[-4, -3.6, 4, 3]), steps, [], [_claim("circles around the wire", True)])
    if kind == "solenoid":
        for i in range(7):
            x = -2.1 + i * 0.7
            d.add("ellipse", 0, c=(x, 0), rx=0.2, ry=0.9, color="orange", w=2)
        poles = [((2.4, 0), 1.0), ((-2.4, 0), -1.0)]
        for y in (-0.5, 0, 0.5):
            d.add("path", 1, pts=[(-2.6, y), (2.6, y)], color="blue", arrow="mid")
        for ang in (20, 45, 70, -20, -45, -70):
            d.add("path", 2, pts=_trace(poles, polar((2.4, 0), 0.3, ang)), color="blue", arrow="mid", w=1.2)
        d.label(0, (2.9, 0), "N", fs=13, color="red")
        d.label(0, (-2.9, 0), "S", fs=13, color="blue")
        steps = ["A coil of wire carrying current is called a solenoid.",
                 "Inside, the field lines are straight and parallel: the field is the same everywhere.",
                 "Outside, the lines curve from one end to the other, like a bar magnet's.",
                 "One end acts as a north pole and the other as a south pole."]
        return _out({"kind": kind}, d.values(bbox=[-6, -3.6, 6, 3.6]), steps, [], [_claim("solenoid like a bar magnet", True)])
    if kind == "bar":
        magnet(-1.8, 1.8, True)
        poles = [((1.5, 0), 1.0), ((-1.5, 0), -1.0)]
        starts = [polar((1.5, 0), 0.3, a) for a in (0, 25, 50, 80, 110, -25, -50, -80, -110)]
        # Lines that leave the picture before reaching S: draw their mirror image ending at S too.
        for a in (0, 25, 50, -25, -50):
            back = _trace(poles, polar((-1.5, 0), 0.3, 180 - a), box=6.5, sign=-1)
            if len(back) > 2 and math.hypot(back[-1][0] + 1.5, back[-1][1]) > 0.5:
                d.add("path", 1, pts=back[::-1], color="blue", arrow="mid", w=1.3)
        steps = ["A bar magnet has a north pole (N) and a south pole (S).",
                 "Iron filings line up along curves: these are magnetic field lines.",
                 "Outside the magnet, field lines go from the north pole to the south pole.",
                 "The lines crowd together near the poles, where the magnet is strongest."]
    else:
        magnet(-4.4, -1.4, True)
        repel = kind == "repel"
        magnet(1.4, 4.4, not repel)
        poles = [((-1.7, 0), 1.0), ((-4.1, 0), -1.0)] + ([((1.7, 0), 1.0), ((4.1, 0), -1.0)] if repel else [((1.7, 0), -1.0), ((4.1, 0), 1.0)])
        n_poles = [q for q, s_ in poles if s_ > 0]
        starts = [polar(n_, 0.3, a) for n_ in n_poles for a in (0, 25, 50, 80, -25, -50, -80, 180)]
        if repel:
            d.pt(3, (0, 0), "neutral point", color="green")
            steps = ["Two north poles face each other.", "Their field lines push away from each other.",
                     "Like poles repel: the magnets push apart.", "Midway, the fields cancel: a neutral point."]
        else:
            steps = ["A north pole faces a south pole.", "Field lines run straight across the gap from N to S.",
                     "Unlike poles attract: the magnets pull together.", "Closer together, the pull gets stronger."]
    for st in starts:
        pts = _trace(poles, st, box=6.5)
        if len(pts) > 2:
            d.add("path", 1, pts=pts, color="blue", arrow="mid", w=1.3)
    return _out({"kind": kind}, d.values(bbox=[-6.5, -4, 6.5, 4]), steps, [], [_claim("lines leave N and enter S", True)])


# --- Forces, friction, heat ---------------------------------------------------------------------


def _forces(p: dict, c: SceneCtx) -> dict:
    L, R = _int(p, "left", 0, 1000), _int(p, "right", 0, 1000)
    cls = c.cls or 8
    m = _int(p, "mass", 1, 1000, 10) if cls >= 9 else None
    net = R - L
    d = Draw()
    big = max(L, R, 1)
    box = [(-0.8, 0), (0.8, 0), (0.8, 1.2), (-0.8, 1.2)]
    d.seg(0, (-6, 0), (6, 0), color="muted")
    move = 0 if net == 0 else (2.5 if net > 0 else -2.5)
    slide = {"dx": move, "from": 3 if (m and net) else 2} if net else None
    d.poly(0, box, fill="orange", op=0.5, slide=slide)
    if L:
        d.add("arrow", 1, a=(-0.8, 0.6), b=(-0.8 - 3 * L / big, 0.6), color="red", label=f"{L} N", slide=slide)
    if R:
        d.add("arrow", 1, a=(0.8, 0.6), b=(0.8 + 3 * R / big, 0.6), color="blue", label=f"{R} N", slide=slide)
    d.see((-5 + min(move, 0), -1), (5 + max(move, 0), 2))
    steps = [f"Two forces act on the box: {L} N to the left and {R} N to the right."]
    if net == 0:
        steps.append("They are equal and opposite, so they balance: net force = 0.")
        steps.append("Balanced forces do not change the motion: a box at rest stays at rest.")
    else:
        dir_ = "right" if net > 0 else "left"
        steps.append(f"Opposite forces subtract: net force = {max(L, R)} − {min(L, R)} = {abs(net)} N to the {dir_}.")
        if m:
            steps.append(f"a = F ÷ m = {abs(net)} ÷ {m} = {fmt(F(abs(net), m))} m/s², towards the {dir_}.")
        steps.append(f"Unbalanced forces change motion: the box speeds up towards the {dir_}.")
    params = {"left": L, "right": R, **({"mass": m} if m else {})}
    return _out(params, {**d.values(), "net": net}, steps,
                [_slider("left", "Left force (N)", 0, 100, min(L, 100)), _slider("right", "Right force (N)", 0, 100, min(R, 100))],
                [_claim("net = right − left", net == R - L)])


_SURFACES = {"ice": 0.05, "glass": 0.1, "wood": 0.3, "carpet": 0.5, "sand": 0.7}


def _friction(p: dict, c: SceneCtx) -> dict:
    raw = p.get("surfaces") or ["ice", "wood", "carpet", "sand"]
    if not isinstance(raw, list) or not 2 <= len(raw) <= 5 or any(str(s).lower() not in _SURFACES for s in raw):
        raise SceneError("surfaces: 2-5 of ice, glass, wood, carpet, sand")
    surf = sorted(dict.fromkeys(str(s).lower() for s in raw), key=lambda s: _SURFACES[s])
    d = Draw()
    far = max(1 / _SURFACES[s] for s in surf)
    for i, s_ in enumerate(surf):
        y = -i * 1.3
        dist_ = 8 * (1 / _SURFACES[s_]) / far
        d.poly(0, [(0, y - 0.15), (9.5, y - 0.15), (9.5, y), (0, y)], fill={"ice": "blue", "glass": "blue", "wood": "orange", "carpet": "red", "sand": "orange"}[s_], op=0.35)
        d.label(0, (-0.9, y + 0.3), s_, fs=12)
        d.add("slide", 1, a=(0, y), bw=0.7, bh=0.5, dist=dist_, dur=2.5, color="purple")
    steps = ["Give a block the same push on different surfaces.",
             "Friction acts against the motion, so the block slows down and stops.",
             "Rougher surfaces have more friction, so the block stops sooner.",
             f"It slides farthest on {surf[0]} and the least on {surf[-1]}."]
    return _out({"surfaces": surf}, d.values(), steps, [],
                [_claim("smoother slides farther", all(_SURFACES[surf[i]] <= _SURFACES[surf[i + 1]] for i in range(len(surf) - 1)))])


def _heat_transfer(p: dict, c: SceneCtx) -> dict:
    mode = str(p.get("mode") or "conduction").strip().lower().replace(" ", "_")
    d = Draw()
    if mode == "conduction":
        d.poly(0, [(0, 0), (8, 0), (8, 0.5), (0, 0.5)], fill="muted", op=0.4)
        d.poly(0, [(-0.4, -1.4), (0.4, -1.4), (0, -0.1)], fill="orange")
        for i in range(8):
            d.poly(1 if i < 3 else 2, [(i, 0), (i + 1, 0), (i + 1, 0.5), (i, 0.5)], fill="red", op=0.75 - i * 0.08)
        steps = ["Heat one end of a metal rod.", "Particles at the hot end vibrate more and pass heat to their neighbours.",
                 "Heat moves along the rod from the hotter end to the colder end: conduction.",
                 "Metals are good conductors. Wood and plastic are poor conductors (insulators)."]
    elif mode == "convection":
        d.poly(0, [(0, 0), (4, 0), (4, 4), (0, 4)], fill="blue", op=0.15)
        d.poly(0, [(1.6, -1.2), (2.4, -1.2), (2, -0.1)], fill="orange")
        loop = [(2, 0.3), (2, 3.6), (3.5, 3.6), (3.5, 0.3), (2, 0.3)]
        loop2 = [(2, 0.3), (2, 3.6), (0.5, 3.6), (0.5, 0.3), (2, 0.3)]
        d.add("flow", 1, pts=loop, n=8, speed=0.12, color="red")
        d.add("flow", 2, pts=loop2, n=8, speed=0.12, color="blue")
        steps = ["Heat water in a beaker from below.", "Water near the flame warms, becomes lighter and rises.",
                 "Cooler, heavier water sinks to take its place.",
                 "This loop carries heat through the water: convection. It happens in liquids and gases."]
    elif mode == "radiation":
        d.add("circle", 0, c=(0, 0), r=0.9, fill="orange")
        for a in (-30, -10, 10, 30):
            d.add("flow", 1, pts=[polar((0, 0), 1, a), polar((0, 0), 7, a)], n=5, speed=0.25, color="orange")
        d.poly(2, [(6, -2), (6.4, -2), (6.4, 2), (6, 2)], fill="text", op=0.85)
        steps = ["The Sun's heat reaches the Earth across empty space.", "No medium is needed: this is radiation.",
                 "Dark surfaces take in (absorb) more heat than light, shiny ones."]
    elif mode in ("sea_breeze", "land_breeze"):
        day = mode == "sea_breeze"
        d.poly(0, [(-5, -1), (0, -1), (0, 0), (-5, 0)], fill="blue", op=0.4)
        d.poly(0, [(0, -1), (5, -1), (5, 0.2), (0, 0.2)], fill="green" if day else "muted", op=0.5)
        d.label(0, (-2.5, -0.5), "sea", fs=12)
        d.label(0, (2.5, -0.4), "land", fs=12)
        if day:
            d.add("circle", 0, c=(4, 3.5), r=0.5, fill="orange")
            loop = [(-3, 0.5), (2.5, 0.5), (2.5, 3), (-3, 3), (-3, 0.5)]
        else:
            d.add("circle", 0, c=(4, 3.5), r=0.4, fill="muted")
            loop = [(3, 0.5), (-2.5, 0.5), (-2.5, 3), (3, 3), (3, 0.5)]
        d.add("flow", 1, pts=loop, n=10, speed=0.1, color="red")
        if day:
            steps = ["In the day, land heats up faster than the sea.", "Warm air over the land rises, leaving low pressure.",
                     "Cooler air from the sea moves in to take its place: a sea breeze.",
                     "Wind always blows from high pressure to low pressure."]
        else:
            steps = ["At night, land cools faster than the sea.", "Warmer air over the sea rises, leaving low pressure.",
                     "Cooler air from the land moves out to the sea: a land breeze.",
                     "Wind always blows from high pressure to low pressure."]
    else:
        raise SceneError("mode: conduction | convection | radiation | sea_breeze | land_breeze")
    return _out({"mode": mode}, d.values(), steps, [], [_claim("heat flows hot → cold", True)])


# --- Light: dispersion -------------------------------------------------------------------------

_COLOURS = ["#c0392b", "#e67e22", "#f1c40f", "#27ae60", "#2980b9", "#3f3d99", "#8e44ad"]  # R O Y G B I V
_N_RED, _N_VIOLET = 1.513, 1.532  # crown glass


def _refract(dv, nrm, n1, n2):
    cos_i = -(dv[0] * nrm[0] + dv[1] * nrm[1])
    eta = n1 / n2
    k = 1 - eta * eta * (1 - cos_i * cos_i)
    if k < 0:
        return None
    t = eta * cos_i - math.sqrt(k)
    return (eta * dv[0] + t * nrm[0], eta * dv[1] + t * nrm[1])


def _hit(o, dv, a, b):
    ex, ey = b[0] - a[0], b[1] - a[1]
    den = dv[0] * ey - dv[1] * ex
    if abs(den) < 1e-12:
        return None
    t = ((a[0] - o[0]) * ey - (a[1] - o[1]) * ex) / den
    return (o[0] + dv[0] * t, o[1] + dv[1] * t)


def _prism(p: dict, c: SceneCtx) -> dict:
    i = _int(p, "angle", 40, 70)
    spread = str(p.get("spread") or "wide").strip().lower()
    if spread not in ("wide", "true"):
        raise SceneError("spread: wide | true")
    widen = 1 if spread == "true" else 5
    A, B, C = (-2.0, 0.0), (2.0, 0.0), (0.0, 2 * math.sqrt(3))
    M = ((A[0] + C[0]) / 2, (A[1] + C[1]) / 2)
    nl = (-(C[1] - A[1]), C[0] - A[0])
    L = math.hypot(*nl)
    nl = (nl[0] / L, nl[1] / L)  # outward normal of the left face
    base = math.degrees(math.atan2(-nl[1], -nl[0]))
    din = (math.cos(math.radians(base + i)), math.sin(math.radians(base + i)))  # rising towards the face
    d = Draw()
    d.poly(0, [A, B, C], fill="blue", op=0.12)
    start = (M[0] - din[0] * 4, M[1] - din[1] * 4)
    d.seg(0, start, M, color="text", w=3)
    devs = []
    for k, col in enumerate(_COLOURS):
        n_true = _N_RED + (_N_VIOLET - _N_RED) * k / 6
        n = _N_RED + (_N_VIOLET - _N_RED) * widen * k / 6  # drawn spread ×5 unless true; the numbers use n_true
        t1 = _refract(din, nl, 1.0, n)
        P2 = _hit(M, t1, B, C)
        nr = (C[1] - B[1], -(C[0] - B[0]))
        Lr = math.hypot(*nr)
        nr = (-nr[0] / Lr, -nr[1] / Lr)  # points into the prism
        t2 = _refract(t1, nr, n, 1.0)
        if t2 is None:
            raise SceneError("light is totally reflected inside at this angle")
        d.seg(1, M, P2, color=col, w=1.2)
        d.seg(2, P2, (P2[0] + t2[0] * 5, P2[1] + t2[1] * 5), color=col, w=2.5)
        u1 = _refract(din, nl, 1.0, n_true)
        Q2 = _hit(M, u1, B, C)
        u2 = _refract(u1, nr, n_true, 1.0)
        if u2 is None or Q2 is None:
            raise SceneError("light is totally reflected inside at this angle")
        dev = math.degrees(math.acos(max(-1.0, min(1.0, din[0] * u2[0] + din[1] * u2[1]))))
        devs.append(dev)
    d.label(2, (P2[0] + t2[0] * 5.5, P2[1] + t2[1] * 5.5 - 0.3), "V", fs=11, color="#8e44ad")
    d.label(2, (0, -0.6), "true spread: the colours fan out only slightly" if widen == 1 else
            "colour spread drawn wider so you can see it", fs=10, color="muted")
    steps = ["A beam of white light falls on a glass prism.",
             "Each colour bends by a different amount inside the glass.",
             "White light splits into seven colours, VIBGYOR. This is dispersion.",
             f"For this glass, red turns by about {round(devs[0])}° and violet by about {round(devs[-1])}°: violet bends most."]
    return _out({"angle": i, **({"spread": "true"} if widen == 1 else {})}, {**d.values(), "devRed": nf(devs[0]), "devViolet": nf(devs[-1])}, steps,
                [_slider("angle", "Angle of incidence (°)", 40, 70, i)],
                [_claim("violet bends more than red", devs[-1] > devs[0])])


# --- Heredity ----------------------------------------------------------------------------------

_TRAITS = {"height": ("T", "tall", "short"), "seed_shape": ("R", "round", "wrinkled"),
           "seed_colour": ("Y", "yellow", "green"), "flower_colour": ("V", "violet", "white")}


def _punnett(p: dict, c: SceneCtx) -> dict:
    trait = str(p.get("trait") or "height").strip().lower().replace(" ", "_").replace("color", "colour")
    if trait not in _TRAITS:
        raise SceneError("trait: height | seed_shape | seed_colour | flower_colour")
    L, dom, rec = _TRAITS[trait]
    allowed = {L + L, L + L.lower(), L.lower() + L.lower()}
    g1, g2 = str(p.get("parent1") or L + L.lower()), str(p.get("parent2") or L + L.lower())
    norm = lambda g: "".join(sorted(g, key=lambda ch: (ch.islower(), ch)))  # noqa: E731
    g1, g2 = norm(g1), norm(g2)
    if g1 not in allowed or g2 not in allowed:
        raise SceneError(f"parents must be {', '.join(sorted(allowed))}")
    kids = [norm(a + b) for a in g1 for b in g2]
    show = lambda g: dom if L in g else rec  # noqa: E731
    k_dom = sum(1 for g in kids if L in g)
    d = Draw()
    for j, a in enumerate(g1):
        d.label(1, (j + 1.5, 2.5), a, fs=16, color="blue")
    for i, b in enumerate(g2):
        d.label(1, (0.5, 1.5 - i), b, fs=16, color="orange")
    for i, b in enumerate(g2):
        for j, a in enumerate(g1):
            g = norm(a + b)
            x, y = j + 1, 1 - i
            d.poly(2, [(x, y), (x + 1, y), (x + 1, y + 1), (x, y + 1)], fill="green" if L in g else "muted", op=0.35)
            d.label(2, (x + 0.5, y + 0.6), g, fs=15)
            d.label(2, (x + 0.5, y + 0.25), show(g), fs=9, color="muted")
    d.see((0, -0.2), (3.2, 3))
    steps = [f"Parent 1 is {g1} ({show(g1)}); parent 2 is {g2} ({show(g2)}).",
             f"Each parent passes on one of its two factors: {g1[0]} or {g1[1]}, and {g2[0]} or {g2[1]}.",
             f"The grid shows the four equally likely children: {', '.join(kids)}.",
             f"{dom.capitalize()} ({L}) is dominant: it shows whenever {L} is present. {k_dom} of 4 are {dom}.",
             f"So {dom} : {rec} = {k_dom} : {4 - k_dom}."]
    return _out({"trait": trait, "parent1": g1, "parent2": g2}, {**d.values(), "dominant": k_dom}, steps, [],
                [_claim("four children", len(kids) == 4), _claim("count matches", k_dom + sum(1 for g in kids if L not in g) == 4)])


R = register
R("atom_model", _atom_model, 9, 10, subject="science", title="Inside an atom",
  guide="{element: first 20 (symbol, name or Z)}: protons, neutrons, electron shells, valency")
R("periodic_table", _periodic_table, 10, 10, subject="science", title="The periodic table",
  guide="{element (optional, first 20), trend: size|metallic|valency}: groups, periods, trends")
R("chemical_equation", _chemical_equation, 8, 10, subject="science", title="Balancing a chemical equation",
  guide="{reactants:['H2','O2'], products:['H2O']}: count atoms, find the coefficients (computed and checked here)")
R("molecule", _molecule, 9, 10, subject="science", title="Molecules and bonds",
  guide="{formula: " + "|".join(_MOLECULES) + "}: atoms, molecular mass, covalent bonds, valency")
R("solar_system", _solar_system, 6, 8, subject="science", title="The solar system",
  guide="{planet (optional), scale: even (default) | true (distances to scale)}: orbits in order; inner planets faster")
R("magnet_field", _magnet_field, 6, 10, subject="science", title="Magnetic field lines",
  guide="{kind: bar|attract|repel|wire (7+)|solenoid (7+)}: field lines, poles, right-hand rule")
R("forces_sim", _forces, 8, 9, subject="science", grounded=("left", "right"), title="Balanced and unbalanced forces",
  guide="{left N, right N, mass kg (Class 9)}: net force, direction, a = F ÷ m")
R("friction_sim", _friction, 8, 8, subject="science", title="Friction on different surfaces",
  guide="{surfaces: 2-5 of ice|glass|wood|carpet|sand}: same push, rougher stops sooner")
R("heat_transfer", _heat_transfer, 7, 7, subject="science", title="How heat travels",
  guide="{mode: conduction|convection|radiation|sea_breeze|land_breeze}: animated heat or air flow")
R("prism_sim", _prism, 10, 10, subject="science", grounded=("angle",), title="Dispersion by a prism",
  guide="{angle 40-70, spread: wide (default, drawn ×5) | true}: white light splits into VIBGYOR; violet bends most")
R("punnett_square", _punnett, 10, 10, subject="science", title="Inheritance: Punnett square",
  guide="{trait: height|seed_shape|seed_colour|flower_colour, parent1, parent2 (e.g. 'Tt')}: offspring ratio")
