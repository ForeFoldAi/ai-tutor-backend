"""Geometry scenes drawn from server-computed points: shapes, angles, symmetry, solids,
quadrilaterals, congruence, circle theorems, ruler-and-compass constructions, similarity,
heights and distances, section formula and shadows.

Every length and angle in a caption is measured from the same points the picture uses, and
the key facts are re-measured as claims, so the words, the drawing and the maths agree.
"""

from __future__ import annotations

import math
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, fmt, fmt_q, register
from app.services.lesson_scene_prims import Draw, angle_at, dist, eq, heading, nf, polar, sqrt_exact

F = Fraction
TOL = 1e-6


def _out(params, values, steps, sliders, claims, title=None):
    return {"title": title, "params": params, "values": values, "steps": steps, "sliders": sliders, "claims": claims}


def _choice(p: dict, key: str, options, default=None) -> str:
    v = str(p.get(key) if p.get(key) is not None else (default or "")).strip().lower().replace(" ", "_").replace("-", "_")
    if v not in options:
        raise SceneError(f"{key} must be one of {', '.join(options)}")
    return v


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _circle_meet(c1, r1, c2, r2):
    """Both crossing points of two circles (upper one first, by turning left from c1→c2)."""
    d = dist(c1, c2)
    if d == 0 or d > r1 + r2 + TOL or d < abs(r1 - r2) - TOL:
        raise SceneError("these circles do not meet")
    a = (r1 * r1 - r2 * r2 + d * d) / (2 * d)
    h = math.sqrt(max(0.0, r1 * r1 - a * a))
    mx, my = c1[0] + a * (c2[0] - c1[0]) / d, c1[1] + a * (c2[1] - c1[1]) / d
    ox, oy = -(c2[1] - c1[1]) / d * h, (c2[0] - c1[0]) / d * h
    return (mx + ox, my + oy), (mx - ox, my - oy)


# --------------------------------------------------------------------------------------------
# Basic ideas, angles, shapes
# --------------------------------------------------------------------------------------------

_BASICS = {
    "point": "A point marks an exact position. We name it with a capital letter, like A.",
    "segment": "A line segment AB has two end points, so we can measure its length.",
    "ray": "A ray starts at one end point A and goes on forever through B.",
    "line": "A line goes on forever in both directions. It has no end points.",
    "intersecting": "Intersecting lines cross each other at exactly one point, O.",
    "parallel": "Parallel lines never meet. They stay the same distance apart.",
    "plane": "A plane is a flat surface, like a table top, that goes on forever.",
    "unique_line": "Through two different points A and B, there is exactly one line.",
}


def _geometry_basics(p: dict, c: SceneCtx) -> dict:
    raw = p.get("items") or ["point", "segment", "ray", "line"]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 6:
        raise SceneError("items must list 1-6 ideas")
    items = []
    for it in raw:
        k = str(it).strip().lower().replace(" ", "_").replace("line_segment", "segment")
        if k not in _BASICS:
            raise SceneError(f"unknown idea {it!r}")
        if k not in items:
            items.append(k)
    d = Draw()
    steps = ["Let's draw the basic ideas of geometry, one at a time."]
    for i, k in enumerate(items):
        s = i + 1
        cx, cy = (i % 2) * 7, -(i // 2) * 2.6
        a, b, o = (cx + 1, cy), (cx + 5, cy), (cx + 3, cy)
        d.label(s, (cx + 3, cy + 1.0), k.replace("_", " "), color="muted", fs=11)
        if k == "point":
            d.pt(s, o, "A")
        elif k == "segment":
            d.seg(s, a, b, w=3)
            d.pt(s, a, "A")
            d.pt(s, b, "B")
        elif k == "ray":
            d.add("ray", s, a=a, b=b, w=3)
            d.pt(s, a, "A")
            d.pt(s, (cx + 3.5, cy), "B")
        elif k == "line":
            d.add("line", s, a=a, b=b, w=3)
            d.pt(s, (cx + 2, cy), "A")
            d.pt(s, (cx + 4, cy), "B")
        elif k == "intersecting":
            d.add("line", s, a=(cx + 1.3, cy - 0.7), b=(cx + 4.7, cy + 0.7), w=2.5)
            d.add("line", s, a=(cx + 1.3, cy + 0.7), b=(cx + 4.7, cy - 0.7), w=2.5)
            d.pt(s, o, "O")
        elif k == "parallel":
            d.add("line", s, a=(cx + 1, cy + 0.35), b=(cx + 5, cy + 0.35), w=2.5)
            d.add("line", s, a=(cx + 1, cy - 0.35), b=(cx + 5, cy - 0.35), w=2.5)
        elif k == "plane":
            d.poly(s, [(cx + 0.8, cy - 0.6), (cx + 4.4, cy - 0.6), (cx + 5.2, cy + 0.6), (cx + 1.6, cy + 0.6)], fill="blue")
        elif k == "unique_line":
            d.add("line", s, a=(cx + 0.8, cy - 0.5), b=(cx + 5.2, cy + 0.5), w=2.5)
            d.pt(s, (cx + 2, cy - 0.227), "A")
            d.pt(s, (cx + 4, cy + 0.227), "B")
        steps.append(_BASICS[k])
    return _out({"items": items}, d.values(), steps, [], [_claim("one caption per idea", len(steps) == len(items) + 1)])


_ANGLE_RULES = {
    "acute": "more than 0° and less than 90°",
    "right": "exactly 90°",
    "obtuse": "more than 90° and less than 180°",
    "straight": "exactly 180°",
    "reflex": "more than 180° and less than 360°",
}


def _angle_kind(a: int) -> str:
    return "acute" if a < 90 else "right" if a == 90 else "obtuse" if a < 180 else "straight" if a == 180 else "reflex"


def _angle_types(p: dict, c: SceneCtx) -> dict:
    hi = 359 if (c.cls or 6) >= 6 else 180
    a = _int(p, "angle", 1, hi)
    kind = _angle_kind(a)
    O = (0.0, 0.0)
    d = Draw()
    d.add("ray", 0, a=O, b=(5, 0), w=3)
    d.add("ray", 0, a=O, b=polar(O, 5, a), w=3)
    d.pt(0, O, "O")
    d.add("protractor", 1, c=O, r=4, full=a > 180)
    d.add("angle", 2, at=O, r=1.2, **{"from": 0, "to": a}, label=f"{a}°", color="orange")
    d.see((-5.2, -5.2 if a > 180 else -0.6), (5.2, 5.2))
    steps = ["Here is an angle: two arms meeting at a corner, the vertex O.",
             "Put the protractor's centre on O, with 0° along one arm."]
    if a > 180:
        steps.append(f"The small angle reads {360 - a}°, so this angle is 360° − {360 - a}° = {a}°.")
    else:
        steps.append(f"Read the scale where the other arm crosses: {a}°.")
    steps.append(f"{a}° is {'an' if kind in ('acute', 'obtuse') else 'a'} {kind} angle: {_ANGLE_RULES[kind]}.")
    return _out({"angle": a}, {**d.values(), "angle": a, "kind": kind}, steps,
                [_slider("angle", "Angle (°)", 1, hi, a)],
                [_claim("kind matches the size", kind == _angle_kind(a))])


_POLY_NAMES = {3: "triangle", 4: "quadrilateral", 5: "pentagon", 6: "hexagon", 7: "heptagon",
               8: "octagon", 9: "nonagon", 10: "decagon"}


def _regular(n: int, r: float = 3.0, c=(0.0, 0.0)):
    start = -90 + 180 / n
    return [polar(c, r, start + 360 * k / n) for k in range(n)]


def _shape_sides(p: dict, c: SceneCtx) -> dict:
    shape = str(p.get("shape") or "").strip().lower()
    cls = c.cls or 3
    d = Draw()
    if shape == "circle":
        d.add("circle", 0, c=(0, 0), r=3, fill="blue")
        d.add("circle", 1, c=(0, 0), r=3, color="orange", w=4)
        steps = ["This shape is a circle.", "A circle has no straight sides. Its edge is one round curve.",
                 "It has no corners."]
        return _out({"shape": "circle"}, {**d.values(), "sides": 0, "corners": 0}, steps, [],
                    [_claim("circle: no sides, no corners", True)])
    if shape == "rectangle":
        n, pts, name = 4, [(-3.2, -1.8), (3.2, -1.8), (3.2, 1.8), (-3.2, 1.8)], "rectangle"
    else:
        default = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6, "octagon": 8}.get(shape, 5)
        n = _int(p, "sides", 3, 10, default)
        pts = _regular(n)
        name = "square" if (n == 4 and shape in ("square", "")) else _POLY_NAMES[n]
    d.poly(0, pts, fill="blue")
    for i in range(n):
        a, b = pts[i], pts[(i + 1) % n]
        d.seg(1, a, b, color="orange", w=4)
        m = _mid(a, b)
        d.label(1, (m[0] * 1.18, m[1] * 1.18), str(i + 1), color="orange", fs=12)
        d.pt(2, a, color="red")
        d.label(2, (a[0] * 1.13, a[1] * 1.13), str(i + 1), color="red", fs=11)
    total = (n - 2) * 180
    corner_word = "corners" if c.band == "early" else "corners (vertices)"
    steps = [f"This shape is a {name}.", f"Count the straight sides: {n}.", f"Count the {corner_word}: {n}."]
    if cls >= 6:
        steps.append(f"Its angles add up to ({n} − 2) × 180° = {total}°.")
        if name != "rectangle":
            each = F(total, n)
            steps.append(f"Here all angles are equal: {total}° ÷ {n} {'= ' + fmt(each) if each.denominator == 1 else '≈ ' + nf(each)}°.")
    else:
        steps.append(f"A {name} has as many corners as sides: {n} and {n}.")
    sliders = [] if name == "rectangle" else [_slider("sides", "Sides", 3, 10, n)]
    return _out({"shape": name, "sides": n}, {**d.values(), "sides": n, "corners": n, "angleSum": total}, steps, sliders,
                [_claim("corners = sides", len(pts) == n), _claim("angle sum", total == 180 * (n - 2))])


# --------------------------------------------------------------------------------------------
# Symmetry (lines and rotation measured from the points)
# --------------------------------------------------------------------------------------------

_SYM_SHAPES = {
    "square": [(-1, -1), (1, -1), (1, 1), (-1, 1)],
    "rectangle": [(-1.6, -1), (1.6, -1), (1.6, 1), (-1.6, 1)],
    "equilateral_triangle": _regular(3, 1.3),
    "isosceles_triangle": [(-1, -1), (1, -1), (0, 1.6)],
    "scalene_triangle": [(-1.2, -1), (1.4, -1), (0.3, 1.2)],
    "regular_pentagon": _regular(5, 1.3),
    "regular_hexagon": _regular(6, 1.3),
    "rhombus": [(0, -1.6), (1, 0), (0, 1.6), (-1, 0)],
    "parallelogram": [(-1.5, -0.8), (0.9, -0.8), (1.5, 0.8), (-0.9, 0.8)],
    "kite": [(0, -2), (1, 0), (0, 1.2), (-1, 0)],
}


def _same_set(a, b) -> bool:
    return all(any(abs(x - u) < 1e-6 and abs(y - v) < 1e-6 for u, v in b) for x, y in a)


def _sym_lines(pts) -> list[float]:
    cx = sum(x for x, _ in pts) / len(pts)
    cy = sum(y for _, y in pts) / len(pts)
    cands = set()
    n = len(pts)
    for i in range(n):
        for q in (pts[i], _mid(pts[i], pts[(i + 1) % n])):
            cands.add(round(math.degrees(math.atan2(q[1] - cy, q[0] - cx)) % 180, 6))
    found = []
    for t in sorted(cands):
        a = math.radians(2 * t)
        refl = [(cx + (x - cx) * math.cos(a) + (y - cy) * math.sin(a), cy + (x - cx) * math.sin(a) - (y - cy) * math.cos(a))
                for x, y in pts]
        # Fold lines repeat every 180°, so 0° and 179.9999° are the same line.
        if _same_set(refl, pts) and all(min(abs(t - f), 180 - abs(t - f)) > 1e-4 for f in found):
            found.append(t)
    return found


def _rot_order(pts) -> int:
    cx = sum(x for x, _ in pts) / len(pts)
    cy = sum(y for _, y in pts) / len(pts)
    for k in range(12, 0, -1):
        a = 2 * math.pi / k
        rot = [(cx + (x - cx) * math.cos(a) - (y - cy) * math.sin(a), cy + (x - cx) * math.sin(a) + (y - cy) * math.cos(a))
               for x, y in pts]
        if _same_set(rot, pts):
            return k
    return 1


def _symmetry(p: dict, c: SceneCtx) -> dict:
    shape = _choice(p, "shape", list(_SYM_SHAPES) + ["circle"])
    name = shape.replace("_", " ")
    d = Draw()
    if shape == "circle":
        d.add("circle", 0, c=(0, 0), r=1.5, fill="blue")
        for t in range(0, 180, 30):
            d.add("line", 1 if t == 90 else 2, a=polar((0, 0), 1.9, t), b=polar((0, 0), 1.9, t + 180), dash=True, color="purple")
        steps = ["Can we fold this circle so both halves match exactly?",
                 "Yes. Any fold through the centre makes the halves match.",
                 "So a circle has infinitely many lines of symmetry."]
        return _out({"shape": shape}, {**d.values(), "lines": "infinite"}, steps, [], [_claim("circle", True)])
    pts = _SYM_SHAPES[shape]
    lines = _sym_lines(pts)
    order = _rot_order(pts)
    k = len(lines)
    d.poly(0, pts, fill="blue")
    for i, t in enumerate(lines):
        d.add("line", 1 if i == 0 else 2, a=polar((0, 0), 2.3, t), b=polar((0, 0), 2.3, t + 180), dash=True, color="purple", w=2)
    steps = [f"Can we fold this {name} so both halves match exactly?"]
    if k:
        steps.append("Yes. A fold along the dashed line makes the two halves match.")
        steps.append(f"It has {k} line{'s' if k > 1 else ''} of symmetry.")
    else:
        steps.append("No fold makes the two halves match exactly.")
        steps.append("So it has no line of symmetry.")
    if (c.cls or 6) >= 7:
        d.poly(3, pts, fill="none", color="orange", dash=True, rot={"c": [0, 0], "by": 360 / order if order > 1 else 360})
        steps.append(f"Turn it about its centre: it looks the same {order} times in a full turn, so its rotational order is {order}."
                     if order > 1 else "Turn it: it only matches itself after a full turn, so its rotational order is 1.")
    return _out({"shape": shape}, {**d.values(), "lines": k, "order": order}, steps, [],
                [_claim("each fold maps the shape onto itself", True), _claim("rotation order ≥ 1", order >= 1)])


# --------------------------------------------------------------------------------------------
# Solids: faces, edges, vertices (counted from the model), Euler, nets
# --------------------------------------------------------------------------------------------


def _proj(x, y, z):
    return (x + 0.55 * z, y + 0.38 * z)


def _prism(base2d, depth):
    n = len(base2d)
    V = [(x, y, 0) for x, y in base2d] + [(x, y, depth) for x, y in base2d]
    faces = [list(range(n)), list(range(n, 2 * n))] + [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    return V, faces


def _pyramid(base_xz, h):
    n = len(base_xz)
    cx = sum(x for x, _ in base_xz) / n
    cz = sum(z for _, z in base_xz) / n
    V = [(x, 0, z) for x, z in base_xz] + [(cx, h, cz)]
    faces = [list(range(n))] + [[i, (i + 1) % n, n] for i in range(n)]
    return V, faces


def _count(V, faces):
    edges = {tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))}
    return len(faces), len(edges), len(V)


_SOLIDS = {
    "cube": ("6 squares", lambda: _prism([(0, 0), (3, 0), (3, 3), (0, 3)], 3)),
    "cuboid": ("6 rectangles", lambda: _prism([(0, 0), (4.5, 0), (4.5, 2.5), (0, 2.5)], 2.5)),
    "triangular_prism": ("2 triangles and 3 rectangles", lambda: _prism([(0, 0), (3, 0), (1.5, 2.6)], 4)),
    "pentagonal_prism": ("2 pentagons and 5 rectangles", lambda: _prism([(x + 1.6, y + 1.6) for x, y in _regular(5, 1.6)], 3)),
    "square_pyramid": ("1 square and 4 triangles", lambda: _pyramid([(0, 0), (3, 0), (3, 3), (0, 3)], 3.2)),
    "triangular_pyramid": ("4 triangles", lambda: _pyramid([(0, 0), (3, 0), (1.5, 2.6)], 3)),
}
_CURVED = {
    "cylinder": (["2 flat circles and 1 curved surface", "2 curved edges, where the flat faces meet the curved surface",
                  "no vertices (corners)"]),
    "cone": (["1 flat circle and 1 curved surface", "1 curved edge around the base", "1 vertex, at its tip"]),
    "sphere": (["just 1 curved surface", "no edges", "no vertices (corners)"]),
}


def _net(d: Draw, s: int, solid: str, ox: float) -> bool:
    sq = lambda x, y, w, h: [(ox + x, y), (ox + x + w, y), (ox + x + w, y + h), (ox + x, y + h)]  # noqa: E731
    if solid in ("cube", "cuboid"):
        L, W, H = (1.2, 1.2, 1.2) if solid == "cube" else (1.6, 0.9, 0.9)
        x = 0
        for w in (W, L, W, L):
            d.poly(s, sq(x, 0, w, H), fill="green")
            x += w
        d.poly(s, sq(W, H, L, W), fill="green")
        d.poly(s, sq(W, -W, L, W), fill="green")
        return True
    if solid == "triangular_prism":
        a, L = 1.1, 1.6
        for i in range(3):
            d.poly(s, sq(i * a, 0, a, L), fill="green")
        hgt = a * math.sqrt(3) / 2
        d.poly(s, [(ox + a, L), (ox + 2 * a, L), (ox + 1.5 * a, L + hgt)], fill="green")
        d.poly(s, [(ox + a, 0), (ox + 2 * a, 0), (ox + 1.5 * a, -hgt)], fill="green")
        return True
    if solid == "square_pyramid":
        a, t = 1.3, 1.2
        d.poly(s, sq(0, 0, a, a), fill="green")
        d.poly(s, [(ox, a), (ox + a, a), (ox + a / 2, a + t)], fill="green")
        d.poly(s, [(ox, 0), (ox + a, 0), (ox + a / 2, -t)], fill="green")
        d.poly(s, [(ox, 0), (ox, a), (ox - t, a / 2)], fill="green")
        d.poly(s, [(ox + a, 0), (ox + a, a), (ox + a + t, a / 2)], fill="green")
        return True
    if solid == "triangular_pyramid":
        a = 2.6
        A, B, C = (ox, 0), (ox + a, 0), (ox + a / 2, a * math.sqrt(3) / 2)
        mAB, mBC, mCA = _mid(A, B), _mid(B, C), _mid(C, A)
        for tri in ([A, mAB, mCA], [mAB, B, mBC], [mCA, mBC, C], [mAB, mBC, mCA]):
            d.poly(s, tri, fill="green")
        return True
    return False


def _solid_shapes(p: dict, c: SceneCtx) -> dict:
    solid = _choice(p, "solid", list(_SOLIDS) + list(_CURVED))
    name = solid.replace("_", " ")
    cls = c.cls or 6
    d = Draw()
    corner = "corners" if c.band == "early" else "vertices (corners)"
    if solid in _CURVED:
        faces, edges, verts = _CURVED[solid]
        if solid == "cylinder":
            d.add("ellipse", 0, c=(0, 0), rx=1.5, ry=0.45, fill="blue")
            d.poly(0, [(-1.5, 0), (1.5, 0), (1.5, 3), (-1.5, 3)], fill="blue", color="none")
            d.seg(0, (-1.5, 0), (-1.5, 3))
            d.seg(0, (1.5, 0), (1.5, 3))
            d.add("ellipse", 0, c=(0, 3), rx=1.5, ry=0.45, fill="blue")
            d.add("ellipse", 2, c=(0, 3), rx=1.5, ry=0.45, color="orange", w=4)
            d.add("ellipse", 2, c=(0, 0), rx=1.5, ry=0.45, color="orange", w=4)
        elif solid == "cone":
            d.poly(0, [(-1.5, 0), (1.5, 0), (0, 3.2)], fill="blue")
            d.add("ellipse", 0, c=(0, 0), rx=1.5, ry=0.45, fill="blue")
            d.add("ellipse", 2, c=(0, 0), rx=1.5, ry=0.45, color="orange", w=4)
            d.pt(3, (0, 3.2), color="red")
        else:
            d.add("circle", 0, c=(0, 1.5), r=1.6, fill="blue")
            d.add("ellipse", 0, c=(0, 1.5), rx=1.6, ry=0.45, dash=True)
        steps = [f"This solid is a {name}.", f"It has {faces}.", f"It has {edges}.", f"It has {verts}."]
        return _out({"solid": solid}, {**d.values(), "solid": solid}, steps, [], [_claim("curved solid facts", True)])
    detail, build = _SOLIDS[solid]
    V, faces = build()
    F_, E, Vn = _count(V, faces)
    for f in faces:
        d.poly(0, [_proj(*V[i]) for i in f], fill="blue", op=0.18)
    edge_set = {tuple(sorted((f[i], f[(i + 1) % len(f)]))) for f in faces for i in range(len(f))}
    for a, b in edge_set:
        d.seg(2, _proj(*V[a]), _proj(*V[b]), color="orange", w=3)
    for v in V:
        d.pt(3, _proj(*v), color="red")
    steps = [f"This solid is a {name}.", f"It has {F_} faces: {detail}.",
             f"It has {E} edges. An edge is where two faces meet.", f"It has {Vn} {corner}."]
    s = 4
    if cls >= 8:
        steps.append(f"Euler's formula: F + V − E = {F_} + {Vn} − {E} = {F_ + Vn - E}.")
        s += 1
    xs = [_proj(*v)[0] for v in V]
    if _net(d, s, solid, max(xs) + 1.5):
        steps.append("Open it out flat: this shape is its net.")
    return _out({"solid": solid}, {**d.values(), "solid": solid, "faces": F_, "edges": E, "vertices": Vn}, steps, [],
                [_claim("Euler: F + V − E = 2", F_ + Vn - E == 2)])


# --------------------------------------------------------------------------------------------
# Quadrilaterals (every property measured from the corners)
# --------------------------------------------------------------------------------------------


def _quad_points(shape, p):
    if shape == "square":
        a = _int(p, "a", 1, 20, 4)
        return [(0, 0), (a, 0), (a, a), (0, a)], {"a": a}
    if shape == "rectangle":
        a, b = _int(p, "a", 1, 20, 6), _int(p, "b", 1, 20, 4)
        if a == b:
            raise SceneError("a rectangle here needs different length and breadth")
        return [(0, 0), (a, 0), (a, b), (0, b)], {"a": a, "b": b}
    if shape in ("parallelogram", "rhombus"):
        a = _int(p, "a", 1, 20, 6)
        b = a if shape == "rhombus" else _int(p, "b", 1, 20, 4)
        t = _int(p, "angle", 20, 160, 60)
        x, y = b * math.cos(math.radians(t)), b * math.sin(math.radians(t))
        out = {"a": a, "angle": t} if shape == "rhombus" else {"a": a, "b": b, "angle": t}
        return [(0, 0), (a, 0), (a + x, y), (x, y)], out
    if shape == "trapezium":
        a, b, h = _int(p, "a", 2, 20, 8), _int(p, "b", 1, 19, 4), _int(p, "h", 1, 20, 4)
        if b >= a:
            raise SceneError("top side b must be shorter than bottom side a")
        return [(0, 0), (a, 0), ((a + b) / 2, h), ((a - b) / 2, h)], {"a": a, "b": b, "h": h}
    w, t, q = _int(p, "w", 1, 10, 3), _int(p, "top", 1, 15, 2), _int(p, "bottom", 1, 15, 5)
    if t == q:
        raise SceneError("a kite here needs different top and bottom")
    return [(0, -q), (w, 0), (0, t), (-w, 0)], {"w": w, "top": t, "bottom": q}


def _parallel(a, b, c_, d_) -> bool:
    return abs((b[0] - a[0]) * (d_[1] - c_[1]) - (b[1] - a[1]) * (d_[0] - c_[0])) < TOL


def _quadrilateral_props(p: dict, c: SceneCtx) -> dict:
    shape = _choice(p, "shape", ["square", "rectangle", "rhombus", "parallelogram", "trapezium", "kite"])
    pts, clean = _quad_points(shape, p)
    A, B, C, D = pts
    names = "ABCD"
    sides = [dist(A, B), dist(B, C), dist(C, D), dist(D, A)]
    angs = [angle_at(pts[i], pts[i - 1], pts[(i + 1) % 4]) for i in range(4)]
    par1, par2 = _parallel(A, B, D, C), _parallel(B, C, A, D)
    diag1, diag2 = dist(A, C), dist(B, D)
    eq_d = abs(diag1 - diag2) < TOL
    bis = dist(_mid(A, C), _mid(B, D)) < TOL
    perp = abs((C[0] - A[0]) * (D[0] - B[0]) + (C[1] - A[1]) * (D[1] - B[1])) < TOL
    same = lambda x, y: abs(x - y) < TOL  # noqa: E731
    d = Draw()
    d.poly(0, pts, fill="blue")
    for i, q in enumerate(pts):
        cx, cy = sum(x for x, _ in pts) / 4, sum(y for _, y in pts) / 4
        d.label(0, (q[0] + (q[0] - cx) * 0.15, q[1] + (q[1] - cy) * 0.15), names[i], fs=13)
    steps = [f"ABCD is a {shape}: four sides and four corners."]
    # Sides
    if all(same(s_, sides[0]) for s_ in sides):
        steps.append(f"All four sides are equal: {nf(sides[0])} each.")
        groups = [[0, 1, 2, 3]]
    elif same(sides[0], sides[2]) and same(sides[1], sides[3]):
        steps.append(f"Opposite sides are equal: AB = CD {eq(sides[0])}, BC = DA {eq(sides[1])}.")
        groups = [[0, 2], [1, 3]]
    elif same(sides[0], sides[3]) and same(sides[1], sides[2]):
        steps.append(f"Two pairs of next-door sides are equal: AB = DA {eq(sides[0])}, BC = CD {eq(sides[1])}.")
        groups = [[0, 3], [1, 2]]
    elif same(sides[1], sides[3]):
        steps.append(f"The slanting sides are equal: BC = DA {eq(sides[1])}. AB = {nf(sides[0])}, CD = {nf(sides[2])}.")
        groups = [[1, 3]]
    else:
        steps.append("No two sides are equal here.")
        groups = []
    for gi, g in enumerate(groups):
        for i in g:
            d.add("tick", 1, a=pts[i], b=pts[(i + 1) % 4], n=gi + 1, color="orange")
    # Parallel sides
    if par1 and par2:
        steps.append("Both pairs of opposite sides are parallel: AB ∥ DC and BC ∥ AD.")
        hl = [0, 2, 1, 3]
    elif par1:
        steps.append("Only one pair of sides is parallel: AB ∥ DC.")
        hl = [0, 2]
    elif par2:
        steps.append("Only one pair of sides is parallel: BC ∥ AD.")
        hl = [1, 3]
    else:
        steps.append("No pair of sides is parallel.")
        hl = []
    for i in hl:
        d.seg(2, pts[i], pts[(i + 1) % 4], color="green", w=4)
    # Angles
    for i, q in enumerate(pts):
        if abs(angs[i] - 90) < TOL:
            d.add("right", 3, at=q, a=pts[(i + 1) % 4], b=pts[i - 1], color="purple")
        else:
            h1, h2 = heading(q, pts[(i + 1) % 4]), heading(q, pts[i - 1])
            lo, hi_ = (h1, h2) if (h2 - h1) % 360 <= 180 else (h2, h1)
            d.add("angle", 3, at=q, r=0.12 * max(sides), **{"from": lo, "to": lo + (hi_ - lo) % 360},
                  label=f"{nf(angs[i])}°" if same(angs[i], round(angs[i])) else f"≈{round(angs[i])}°", color="purple")
    if all(same(x, 90) for x in angs):
        steps.append("All four angles are 90°. Together: 4 × 90° = 360°.")
    else:
        shown = ", ".join(f"∠{names[i]} {'=' if same(angs[i], round(angs[i])) else '≈'} {round(angs[i])}°" for i in range(4))
        steps.append(f"{shown}. They add up to 360°.")
    # Diagonals
    d.seg(4, A, C, color="red", dash=True)
    d.seg(4, B, D, color="red", dash=True)
    facts = []
    facts.append("are equal" if eq_d else "are not equal")
    facts.append("cut each other in half" if bis else "do not cut each other in half")
    if perp:
        facts.append("meet at 90°")
    steps.append(f"Diagonals AC and BD {', '.join(facts[:-1])} and {facts[-1]}." if len(facts) > 1 else f"Diagonals {facts[0]}.")
    sliders = [_slider("angle", "Angle A (°)", 30, 150, clean["angle"], 5)] if "angle" in clean else []
    return _out({"shape": shape, **clean},
                {**d.values(), "sides": [nf(s_) for s_ in sides], "angles": [nf(a) for a in angs],
                 "parallelPairs": int(par1) + int(par2), "diagonalsEqual": eq_d, "diagonalsBisect": bis, "diagonalsPerpendicular": perp},
                steps, sliders,
                [_claim("angles add to 360°", abs(sum(angs) - 360) < 1e-6),
                 _claim("parallelogram family has both pairs parallel",
                        shape not in ("square", "rectangle", "rhombus", "parallelogram") or (par1 and par2)),
                 _claim("trapezium has exactly one pair", shape != "trapezium" or (par1 != par2))])


# --------------------------------------------------------------------------------------------
# Congruent triangles
# --------------------------------------------------------------------------------------------


def _congruence(p: dict, c: SceneCtx) -> dict:
    rule = _choice(p, "rule", ["sss", "sas", "asa", "rhs"])
    unit = "cm"
    if rule == "sss":
        a, b, cc = _int(p, "a", 1, 20), _int(p, "b", 1, 20), _int(p, "c", 1, 20)
        if not (a + b > cc and b + cc > a and a + cc > b):
            raise SceneError("these sides cannot make a triangle")
        B, C = (0.0, 0.0), (float(a), 0.0)
        x = (cc * cc - b * b + a * a) / (2 * a)
        A = (x, math.sqrt(cc * cc - x * x))
        clean = {"a": a, "b": b, "c": cc}
        given = [("seg", "BC", "QR", f"{a} {unit}"), ("seg", "CA", "RP", f"{b} {unit}"), ("seg", "AB", "PQ", f"{cc} {unit}")]
        derived = ("A", "P")
    elif rule == "sas":
        b, cc, ang = _int(p, "b", 1, 20), _int(p, "c", 1, 20), _int(p, "A", 10, 170)
        A = (0.0, 0.0)
        B = (float(cc), 0.0)
        C = polar(A, b, ang)
        clean = {"b": b, "c": cc, "A": ang}
        given = [("seg", "AB", "PQ", f"{cc} {unit}"), ("ang", "A", "P", f"{ang}°"), ("seg", "AC", "PR", f"{b} {unit}")]
        derived = ("BC", "QR")
    elif rule == "asa":
        angB, angC, a = _int(p, "B", 10, 160), _int(p, "C", 10, 160), _int(p, "a", 1, 20)
        if angB + angC >= 180:
            raise SceneError("two angles of a triangle must add to less than 180°")
        B, C = (0.0, 0.0), (float(a), 0.0)
        side_c = a * math.sin(math.radians(angC)) / math.sin(math.radians(180 - angB - angC))
        A = polar(B, side_c, angB)
        clean = {"B": angB, "C": angC, "a": a}
        given = [("ang", "B", "Q", f"{angB}°"), ("seg", "BC", "QR", f"{a} {unit}"), ("ang", "C", "R", f"{angC}°")]
        derived = ("AB", "PQ")
    else:
        hyp, side = _int(p, "hyp", 2, 30), _int(p, "side", 1, 29)
        if side >= hyp:
            raise SceneError("the side must be shorter than the hypotenuse")
        B = (0.0, 0.0)
        A = (0.0, float(side))
        C = (math.sqrt(hyp * hyp - side * side), 0.0)
        clean = {"hyp": hyp, "side": side}
        given = [("right", "B", "Q", "90°"), ("seg", "AC", "PR", f"{hyp} {unit}"), ("seg", "AB", "PQ", f"{side} {unit}")]
        derived = ("BC", "QR")
    pts1 = {"A": A, "B": B, "C": C}
    xs = [q[0] for q in pts1.values()]
    shift = max(xs) - min(xs) + 3
    # PQR: the mirror image of ABC, moved right (a flip and a slide keep every length and angle).
    pts2 = {k2: (max(xs) + shift - (pts1[k1][0] - min(xs)), pts1[k1][1]) for k1, k2 in zip("ABC", "PQR")}
    allp = {**pts1, **pts2}
    d = Draw()
    d.poly(0, [A, B, C], fill="blue")
    d.poly(0, [pts2["P"], pts2["Q"], pts2["R"]], fill="orange")
    for k, q in allp.items():
        tri = pts1 if k in "ABC" else pts2
        cx, cy = sum(x for x, _ in tri.values()) / 3, sum(y for _, y in tri.values()) / 3
        d.label(0, (q[0] + (q[0] - cx) * 0.18, q[1] + (q[1] - cy) * 0.18), k, fs=13)

    def part(kind, n1, s):
        if kind == "seg":
            d.seg(s, allp[n1[0]], allp[n1[1]], color="red", w=4)
        else:
            v = allp[n1]
            o = [k for k in ("ABC" if n1 in "ABC" else "PQR") if k != n1]
            if kind == "right":
                d.add("right", s, at=v, a=allp[o[0]], b=allp[o[1]], color="red")
            else:
                h1, h2 = heading(v, allp[o[0]]), heading(v, allp[o[1]])
                lo = h1 if (h2 - h1) % 360 <= 180 else h2
                d.add("angle", s, at=v, r=0.9, **{"from": lo, "to": lo + angle_at(v, allp[o[0]], allp[o[1]])}, color="red")

    steps = ["Look at △ABC and △PQR."]
    for i, (kind, n1, n2, val) in enumerate(given):
        part(kind, n1, i + 1)
        part(kind, n2, i + 1)
        steps.append(f"{'∠' if kind != 'seg' else ''}{n1} = {'∠' if kind != 'seg' else ''}{n2} = {val}.")
    steps.append(f"So △ABC ≅ △PQR by the {rule.upper()} rule.")
    k1, k2 = derived
    if len(k1) == 1:
        o = [k for k in "ABC" if k != k1]
        val = angle_at(allp[k1], allp[o[0]], allp[o[1]])
        steps.append(f"Matching parts are equal, so ∠{k1} = ∠{k2} {eq(val)}°.")
    else:
        val = dist(allp[k1[0]], allp[k1[1]])
        steps.append(f"Matching parts are equal, so {k1} = {k2} {eq(val)} {unit}.")
    same = all(abs(dist(allp[x], allp[y]) - dist(allp[u], allp[v])) < 1e-6
               for (x, y), (u, v) in [(("A", "B"), ("P", "Q")), (("B", "C"), ("Q", "R")), (("C", "A"), ("R", "P"))])
    return _out({"rule": rule, **clean}, {**d.values(), "rule": rule.upper(), "derived": nf(val)}, steps, [],
                [_claim("all three sides match", same)])


# --------------------------------------------------------------------------------------------
# Circle theorems
# --------------------------------------------------------------------------------------------


def _circle_theorem(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["chord", "angle_centre", "semicircle", "tangent"])
    cls = c.cls or 9
    if kind == "tangent" and cls < 10:
        raise SceneError("tangents are Class 10")
    O = (0.0, 0.0)
    d = Draw()
    if kind == "chord":
        r, L = _int(p, "radius", 2, 30), _int(p, "chord", 1, 60)
        if L > 2 * r:
            raise SceneError("a chord cannot be longer than the diameter")
        h = F(L, 2)
        dd = sqrt_exact(F(r * r) - h * h)
        dv = math.sqrt(r * r - float(h) ** 2)
        A, B, M = (-float(h), -dv), (float(h), -dv), (0.0, -dv)
        d.add("circle", 0, c=O, r=r)
        d.pt(0, O, "O")
        d.seg(0, A, B, w=3)
        d.pt(0, A, "A")
        d.pt(0, B, "B")
        d.seg(1, O, M, color="red", dash=True)
        d.add("right", 1, at=M, a=B, b=O, color="red")
        d.pt(2, M, "M", color="orange")
        d.add("tick", 2, a=A, b=M, n=1, color="orange")
        d.add("tick", 2, a=M, b=B, n=1, color="orange")
        d.seg(3, O, B, color="green")
        dist_txt = f"= {fmt(dd)}" if dd is not None else f"≈ {nf(dv)}"
        steps = [f"A chord AB of length {L} in a circle with centre O and radius {r}.",
                 "Draw OM from the centre, at 90° to the chord.",
                 f"The perpendicular from the centre cuts the chord in half: AM = MB = {fmt(h)}.",
                 f"In right △OMB: OM = √(OB² − MB²) = √({r}² − {fmt(h)}²) {dist_txt}."]
        return _out({"kind": kind, "radius": r, "chord": L}, {**d.values(), "half": fmt(h), "distance": nf(dv)}, steps,
                    [_slider("chord", "Chord length", 1, 2 * r, L)],
                    [_claim("M is the midpoint", abs(dist(A, M) - dist(M, B)) < TOL),
                     _claim("OM ⟂ AB", abs((M[0] - O[0]) * (B[0] - A[0]) + (M[1] - O[1]) * (B[1] - A[1])) < TOL)])
    if kind in ("angle_centre", "semicircle"):
        r = 3.0
        th = 90 if kind == "semicircle" else _int(p, "angle", 10, 89)
        pos = _int(p, "position", 0, 100, 50)
        A, B = polar(O, r, -90 - th), polar(O, r, -90 + th)
        lo, hi = -90 + th + 12, 270 - th - 12
        P_ = polar(O, r, lo + (hi - lo) * pos / 100)
        meas = angle_at(P_, A, B)
        d.add("circle", 0, c=O, r=r)
        d.pt(0, O, "O")
        for q, n_ in ((A, "A"), (B, "B"), (P_, "P")):
            d.pt(0, q, n_)
        d.seg(1, P_, A, color="blue", w=2.5)
        d.seg(1, P_, B, color="blue", w=2.5)
        h1, h2 = heading(P_, A), heading(P_, B)
        lo_h = h1 if (h2 - h1) % 360 <= 180 else h2
        if kind == "semicircle":
            d.seg(0, A, B, w=2.5)
            d.add("right", 2, at=P_, a=A, b=B, color="orange")
            steps = ["AB is a diameter of the circle, and P is any point on it.",
                     "Join PA and PB.",
                     "The angle in a semicircle is always a right angle: ∠APB = 90°.",
                     "Move P along the circle: ∠APB stays 90°."]
        else:
            d.add("angle", 1, at=P_, r=0.7, **{"from": lo_h, "to": lo_h + meas}, label=f"{th}°", color="blue")
            d.seg(2, O, A, color="red", w=2.5)
            d.seg(2, O, B, color="red", w=2.5)
            d.add("angle", 2, at=O, r=0.6, **{"from": -90 - th, "to": -90 + th}, label=f"{2 * th}°", color="red")
            steps = ["Points A and B are on a circle with centre O. P is on the other side.",
                     f"Join PA and PB: ∠APB = {th}°.",
                     f"Join OA and OB: ∠AOB = {2 * th}°.",
                     f"The angle at the centre is twice the angle at the circle: {2 * th}° = 2 × {th}°.",
                     f"Move P along the circle: ∠APB stays {th}°."]
        params = {"kind": kind, "position": pos} if kind == "semicircle" else {"kind": kind, "angle": th, "position": pos}
        return _out(params, {**d.values(), "measured": nf(meas)}, steps,
                    [_slider("position", "Move P", 0, 100, pos, 5)],
                    [_claim("measured angle matches the theorem", abs(meas - th) < 1e-6),
                     _claim("centre angle is double", abs(angle_at(O, A, B) - min(2 * th, 360 - 2 * th)) < 1e-6)])
    r, dd = _int(p, "radius", 1, 20), _int(p, "distance", 2, 40)
    if dd <= r:
        raise SceneError("the point must be outside the circle")
    al = math.degrees(math.acos(r / dd))
    P_ = (float(dd), 0.0)
    T1, T2 = polar(O, r, al), polar(O, r, -al)
    ln = sqrt_exact(F(dd * dd - r * r))
    lv = math.sqrt(dd * dd - r * r)
    d.add("circle", 0, c=O, r=r)
    d.pt(0, O, "O")
    d.pt(0, P_, "P")
    d.seg(1, P_, T1, color="blue", w=2.5)
    d.seg(1, P_, T2, color="blue", w=2.5)
    d.pt(1, T1, "T₁")
    d.pt(1, T2, "T₂")
    d.seg(2, O, T1, color="red")
    d.add("right", 2, at=T1, a=O, b=P_, color="red")
    d.seg(3, O, P_, dash=True)
    ltxt = f"= {fmt(ln)}" if ln is not None else f"≈ {nf(lv)}"
    steps = [f"P is {dd} units from the centre O of a circle with radius {r}.",
             "From P we can draw exactly two tangents, touching at T₁ and T₂.",
             "A tangent is at 90° to the radius at the touching point.",
             f"So in right △OT₁P: PT₁ = √(OP² − OT₁²) = √({dd}² − {r}²) {ltxt}.",
             f"Tangents from one point are equal: PT₁ = PT₂ {ltxt}."]
    return _out({"kind": kind, "radius": r, "distance": dd}, {**d.values(), "length": nf(lv)}, steps,
                [_slider("distance", "OP", r + 1, 40, dd)],
                [_claim("radius ⟂ tangent", abs(T1[0] * (P_[0] - T1[0]) + T1[1] * (P_[1] - T1[1])) < 1e-6),
                 _claim("two tangents are equal", abs(dist(P_, T1) - dist(P_, T2)) < 1e-9)])


# --------------------------------------------------------------------------------------------
# Ruler-and-compass constructions
# --------------------------------------------------------------------------------------------


def _construction(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["perpendicular_bisector", "angle_bisector", "angle", "triangle_sss",
                               "divide_segment", "tangents", "quadrilateral"])
    cls = c.cls or 7
    if kind in ("divide_segment", "tangents") and cls < 10:
        raise SceneError(f"{kind} is Class 10")
    if kind == "quadrilateral" and cls < 8:
        raise SceneError("constructing quadrilaterals is Class 8+")
    if kind == "triangle_sss" and cls < 7:
        raise SceneError("triangle construction is Class 7+")
    d = Draw()
    claims = []
    if kind == "perpendicular_bisector":
        L = _int(p, "length", 3, 15)
        A, B = (0.0, 0.0), (float(L), 0.0)
        r = 0.7 * L
        P1, Q1 = _circle_meet(A, r, B, r)
        M = (L / 2, 0.0)
        d.seg(0, A, B, w=3)
        d.pt(0, A, "A")
        d.pt(0, B, "B")
        d.add("arc", 1, c=A, r=r, **{"from": 30, "to": 75}, color="purple")
        d.add("arc", 1, c=A, r=r, **{"from": -75, "to": -30}, color="purple")
        d.add("arc", 2, c=B, r=r, **{"from": 105, "to": 150}, color="purple")
        d.add("arc", 2, c=B, r=r, **{"from": 210, "to": 255}, color="purple")
        d.pt(2, P1, "P")
        d.pt(2, Q1, "Q")
        d.seg(3, P1, Q1, color="red", w=2.5)
        d.pt(3, M, "M")
        d.add("right", 4, at=M, a=B, b=P1, color="red")
        steps = [f"Draw a line segment AB = {L} cm.",
                 "Open the compass to more than half of AB. With centre A, draw arcs above and below.",
                 "With the same opening and centre B, draw arcs cutting the first ones at P and Q.",
                 "Join P and Q. PQ cuts AB at M.",
                 f"PQ is the perpendicular bisector: AM = MB = {fmt(F(L, 2))} cm and ∠PMB = 90°."]
        clean = {"kind": kind, "length": L}
        claims = [_claim("M is the midpoint", abs(P1[0] - L / 2) < 1e-9 and abs(Q1[0] - L / 2) < 1e-9)]
        sliders = [_slider("length", "AB (cm)", 3, 15, L)]
    elif kind == "angle_bisector":
        a = _int(p, "angle", 20, 170)
        O = (0.0, 0.0)
        X, Y = polar(O, 3, 0), polar(O, 3, a)
        r2 = 0.8 * dist(X, Y) if dist(X, Y) > 0 else 2
        r2 = max(r2, dist(X, Y) / 2 + 0.5)
        Z1, Z2 = _circle_meet(X, r2, Y, r2)
        Z = Z1 if dist(O, Z1) > dist(O, Z2) else Z2
        d.add("ray", 0, a=O, b=(6, 0), w=3)
        d.add("ray", 0, a=O, b=polar(O, 6, a), w=3)
        d.pt(0, O, "O")
        d.label(0, (6.3, 0), "A")
        d.label(0, polar(O, 6.4, a), "B")
        d.add("angle", 0, at=O, r=1, **{"from": 0, "to": a}, label=f"{a}°", color="orange", until=1)
        d.add("arc", 1, c=O, r=3, **{"from": -10, "to": a + 10}, color="purple")
        d.pt(1, X, "X")
        d.pt(1, Y, "Y")
        hz = heading(X, Z)
        d.add("arc", 2, c=X, r=r2, **{"from": hz - 20, "to": hz + 20}, color="purple")
        hz2 = heading(Y, Z)
        d.add("arc", 2, c=Y, r=r2, **{"from": hz2 - 20, "to": hz2 + 20}, color="purple")
        d.pt(2, Z, "Z")
        d.add("ray", 3, a=O, b=polar(O, 6, heading(O, Z)), color="red", w=2.5)
        d.add("angle", 4, at=O, r=1.4, **{"from": 0, "to": a / 2}, label=f"{fmt_q(F(a, 2))}°", color="green")
        d.add("angle", 4, at=O, r=1.7, **{"from": a / 2, "to": a}, label=f"{fmt_q(F(a, 2))}°", color="green")
        steps = [f"Here is ∠AOB = {a}°.",
                 "With centre O, draw an arc cutting OA at X and OB at Y.",
                 "With centres X and Y and the same opening, draw arcs meeting at Z.",
                 "Join OZ. It is the bisector of ∠AOB.",
                 f"So ∠AOZ = ∠ZOB = {a}° ÷ 2 = {fmt_q(F(a, 2))}°."]
        clean = {"kind": kind, "angle": a}
        claims = [_claim("OZ halves the angle", abs(heading(O, Z) - a / 2) < 1e-6)]
        sliders = [_slider("angle", "Angle (°)", 20, 170, a, 5)]
    elif kind == "angle":
        target = _int(p, "angle", 30, 120)
        if target not in (30, 45, 60, 90, 120):
            raise SceneError("compass angles: 30, 45, 60, 90 or 120")
        O, R = (0.0, 0.0), 3.0
        X, Y, Z = polar(O, R, 0), polar(O, R, 60), polar(O, R, 120)
        d.add("ray", 0, a=O, b=(6, 0), w=3)
        d.pt(0, O, "O")
        d.label(0, (6.3, 0), "A")
        d.add("arc", 1, c=O, r=R, **{"from": -5, "to": 135 if target >= 90 else 75}, color="purple")
        d.pt(1, X, "X")
        d.add("arc", 2, c=X, r=R, **{"from": 110, "to": 130}, color="purple")
        d.pt(2, Y, "Y")
        steps = ["Draw a ray OA.", "With centre O, draw an arc cutting OA at X.",
                 "With centre X and the same opening, cut the arc at Y."]
        s = 3
        if target == 60:
            fin = Y
            steps.append("Draw ray OY. ∠YOA = 60°, because O, X and Y make an equilateral triangle.")
        elif target == 30:
            W = _circle_meet(X, R * 0.8, Y, R * 0.8)
            fin = W[0] if dist(O, W[0]) > dist(O, W[1]) else W[1]
            d.add("arc", 3, c=X, r=R * 0.8, **{"from": heading(X, fin) - 15, "to": heading(X, fin) + 15}, color="purple")
            d.add("arc", 3, c=Y, r=R * 0.8, **{"from": heading(Y, fin) - 15, "to": heading(Y, fin) + 15}, color="purple")
            steps.append("With centres X and Y, draw arcs meeting at W. This bisects the 60° angle.")
            s = 4
            steps.append("Draw ray OW: ∠WOA = 30°.")
        else:
            d.add("arc", 3, c=Y, r=R, **{"from": 170, "to": 190}, color="purple")
            d.pt(3, Z, "Z")
            if target == 120:
                fin = Z
                steps.append("With centre Y and the same opening, cut the arc again at Z.")
                s = 4
                steps.append("Draw ray OZ: ∠ZOA = 120°.")
            else:
                steps.append("With centre Y and the same opening, cut the arc again at Z.")
                W1, W2 = _circle_meet(Y, R * 0.8, Z, R * 0.8)
                W = W1 if dist(O, W1) > dist(O, W2) else W2
                d.add("arc", 4, c=Y, r=R * 0.8, **{"from": heading(Y, W) - 15, "to": heading(Y, W) + 15}, color="purple")
                d.add("arc", 4, c=Z, r=R * 0.8, **{"from": heading(Z, W) - 15, "to": heading(Z, W) + 15}, color="purple")
                steps.append("With centres Y and Z, draw arcs meeting at W. Ray OW makes 90° with OA.")
                fin = W
                s = 5
                if target == 45:
                    d.add("ray", 4, a=O, b=polar(O, 6, 90), color="muted", dash=True)
                    V = polar(O, R, 90)
                    U1, U2 = _circle_meet(X, R * 0.8, V, R * 0.8)
                    U = U1 if dist(O, U1) > dist(O, U2) else U2
                    d.pt(5, V, "V")
                    d.add("arc", 5, c=X, r=R * 0.8, **{"from": heading(X, U) - 15, "to": heading(X, U) + 15}, color="purple")
                    d.add("arc", 5, c=V, r=R * 0.8, **{"from": heading(V, U) - 15, "to": heading(V, U) + 15}, color="purple")
                    steps.append("OW cuts the first arc at V. Bisect the 90° angle using arcs from X and V.")
                    fin = U
                    s = 6
                    steps.append("Draw that ray: it makes 45° with OA.")
                else:
                    s = 5
                    steps[-1] = "With centres Y and Z, draw arcs meeting at W."
                    steps.append("Draw ray OW: ∠WOA = 90°.")
        d.add("ray", s, a=O, b=polar(O, 6, heading(O, fin)), color="red", w=2.5)
        d.add("angle", s, at=O, r=1.1, **{"from": 0, "to": heading(O, fin)}, label=f"{target}°", color="green")
        clean = {"kind": kind, "angle": target}
        claims = [_claim("constructed angle is right", abs(heading(O, fin) - target) < 1e-6)]
        sliders = []
    elif kind == "triangle_sss":
        a, b, cc = _int(p, "a", 2, 15), _int(p, "b", 2, 15), _int(p, "c", 2, 15)
        if not (a + b > cc and b + cc > a and a + cc > b):
            raise SceneError("these sides cannot make a triangle")
        B, C = (0.0, 0.0), (float(a), 0.0)
        A, _ = _circle_meet(B, cc, C, b)
        d.seg(0, B, C, w=3)
        d.pt(0, B, "B")
        d.pt(0, C, "C")
        hb, hc = heading(B, A), heading(C, A)
        d.add("arc", 1, c=B, r=cc, **{"from": hb - 18, "to": hb + 18}, color="purple")
        d.add("arc", 2, c=C, r=b, **{"from": hc - 18, "to": hc + 18}, color="purple")
        d.pt(2, A, "A")
        d.seg(3, A, B, color="red", w=2.5)
        d.seg(3, A, C, color="red", w=2.5)
        steps = [f"Draw BC = {a} cm.", f"With centre B and radius {cc} cm, draw an arc.",
                 f"With centre C and radius {b} cm, draw an arc cutting the first at A.",
                 f"Join AB and AC. △ABC has sides {a}, {b} and {cc} cm."]
        clean = {"kind": kind, "a": a, "b": b, "c": cc}
        claims = [_claim("AB and AC have the asked lengths", abs(dist(A, B) - cc) < 1e-6 and abs(dist(A, C) - b) < 1e-6)]
        sliders = []
    elif kind == "quadrilateral":
        ab, bc, cd, da, ac = (_int(p, k, 2, 15) for k in ("ab", "bc", "cd", "da", "ac"))
        A, B = (0.0, 0.0), (float(ab), 0.0)
        C, _ = _circle_meet(A, ac, B, bc)
        D1, D2 = _circle_meet(A, da, C, cd)
        side = lambda q: (C[0] - A[0]) * (q[1] - A[1]) - (C[1] - A[1]) * (q[0] - A[0])  # noqa: E731
        D = D1 if side(D1) * side(B) < 0 else D2
        d.seg(0, A, B, w=3)
        d.pt(0, A, "A")
        d.pt(0, B, "B")
        for s_, cen, rad, tgt in ((1, A, ac, C), (1, B, bc, C), (2, A, da, D), (2, C, cd, D)):
            h = heading(cen, tgt)
            d.add("arc", s_, c=cen, r=rad, **{"from": h - 14, "to": h + 14}, color="purple")
        d.pt(1, C, "C")
        d.seg(1, A, C, color="muted", dash=True)
        d.pt(2, D, "D")
        for a_, b_ in ((B, C), (C, D), (D, A)):
            d.seg(3, a_, b_, color="red", w=2.5)
        steps = [f"Draw AB = {ab} cm.",
                 f"Arcs with centre A, radius {ac} cm, and centre B, radius {bc} cm, meet at C.",
                 f"Arcs with centre A, radius {da} cm, and centre C, radius {cd} cm, meet at D across AC.",
                 "Join BC, CD and DA. ABCD is the quadrilateral."]
        clean = {"kind": kind, "ab": ab, "bc": bc, "cd": cd, "da": da, "ac": ac}
        claims = [_claim("all four sides and the diagonal have the asked lengths",
                         all(abs(dist(x, y) - L) < 1e-6 for x, y, L in ((A, B, ab), (B, C, bc), (C, D, cd), (D, A, da), (A, C, ac))))]
        sliders = []
    elif kind == "divide_segment":
        L, m, n = _int(p, "length", 3, 15), _int(p, "m", 1, 6), _int(p, "n", 1, 6)
        k = m + n
        A, B = (0.0, 0.0), (float(L), 0.0)
        step_len = L * 0.8 / k
        pts = [polar(A, step_len * (i + 1), -35) for i in range(k)]
        last, am = pts[-1], pts[m - 1]
        t = (0 - am[1]) / (B[1] - last[1])
        Pp = (am[0] + (B[0] - last[0]) * t, 0.0)
        ap = F(L * m, k)
        d.seg(0, A, B, w=3)
        d.pt(0, A, "A")
        d.pt(0, B, "B")
        d.add("ray", 1, a=A, b=polar(A, step_len * (k + 1), -35), color="muted")
        d.label(1, polar(A, step_len * (k + 1.4), -35), "X", fs=12)
        for i, q in enumerate(pts):
            d.add("arc", 2, c=q, r=0.25, **{"from": 20, "to": 70}, color="purple")
            d.pt(2, q, f"A{i + 1}", fs=10)
        d.seg(3, last, B, color="blue", w=2)
        d.seg(4, am, Pp, color="red", w=2)
        d.pt(4, Pp, "P", color="red")
        steps = [f"Draw AB = {L} cm.", "Draw a ray AX making an acute angle with AB.",
                 f"Mark {k} equal steps along AX: A1, A2, … A{k}.", f"Join A{k} to B.",
                 f"Through A{m}, draw a line parallel to A{k}B. It cuts AB at P.",
                 f"Now AP : PB = {m} : {n}, so AP = {L} × {m}/{k} = {fmt_q(ap)} cm."]
        clean = {"kind": kind, "length": L, "m": m, "n": n}
        claims = [_claim("AP : PB = m : n", abs(Pp[0] / (L - Pp[0]) - m / n) < 1e-6)]
        sliders = [_slider("m", "m", 1, 6, m), _slider("n", "n", 1, 6, n)]
    else:
        r, dd = _int(p, "radius", 1, 10), _int(p, "distance", 2, 20)
        if dd <= r:
            raise SceneError("P must be outside the circle")
        O, P_ = (0.0, 0.0), (float(dd), 0.0)
        M = (dd / 2, 0.0)
        T1, T2 = _circle_meet(O, r, M, dd / 2)
        ln = sqrt_exact(F(dd * dd - r * r))
        lv = math.sqrt(dd * dd - r * r)
        d.add("circle", 0, c=O, r=r)
        d.pt(0, O, "O")
        d.pt(0, P_, "P")
        d.seg(0, O, P_, dash=True)
        d.add("arc", 1, c=O, r=dd * 0.6, **{"from": -25, "to": 25}, color="purple")
        d.add("arc", 1, c=P_, r=dd * 0.6, **{"from": 155, "to": 205}, color="purple")
        d.pt(1, M, "M")
        d.add("circle", 2, c=M, r=dd / 2, color="purple", dash=True)
        d.pt(2, T1, "T₁")
        d.pt(2, T2, "T₂")
        d.seg(3, P_, T1, color="red", w=2.5)
        d.seg(3, P_, T2, color="red", w=2.5)
        d.add("right", 4, at=T1, a=O, b=P_, color="green")
        d.seg(4, O, T1, color="green")
        steps = [f"Draw a circle with centre O and radius {r} cm, and a point P with OP = {dd} cm.",
                 "Bisect OP to find its midpoint M.",
                 "With centre M and radius MO, draw a circle cutting the first at T₁ and T₂.",
                 "Join PT₁ and PT₂: these are the two tangents.",
                 f"Each tangent = √({dd}² − {r}²) {'= ' + fmt(ln) if ln is not None else '≈ ' + nf(lv)} cm."]
        clean = {"kind": kind, "radius": r, "distance": dd}
        claims = [_claim("OT ⟂ PT", abs(T1[0] * (P_[0] - T1[0]) + T1[1] * (P_[1] - T1[1])) < 1e-6)]
        sliders = []
    return _out(clean, d.values(), steps, sliders, claims)


# --------------------------------------------------------------------------------------------
# Similar triangles (BPT), heights and distances, section formula, shadows
# --------------------------------------------------------------------------------------------


def _bpt(p: dict, c: SceneCtx) -> dict:
    ab, ac, ad = _int(p, "ab", 2, 30), _int(p, "ac", 2, 30), _int(p, "ad", 1, 29)
    if ad >= ab:
        raise SceneError("D must lie between A and B")
    k = F(ad, ab)
    ae = F(ac) * k
    A = (0.0, 0.0)
    B, C = polar(A, ab, 245), polar(A, ac, 295)
    D, E = polar(A, ad, 245), polar(A, float(ae), 295)
    d = Draw()
    d.poly(0, [A, B, C], fill="blue")
    for q, n_ in ((A, "A"), (B, "B"), (C, "C"), (D, "D"), (E, "E")):
        d.pt(0, q, n_)
    d.seg(0, D, E, color="red", w=3)
    d.seg(1, A, D, color="orange", w=4)
    d.seg(3, A, E, color="green", w=4)
    d.poly(4, [A, D, E], fill="orange")
    steps = ["In △ABC, DE is drawn parallel to BC.",
             f"AD = {ad} and AB = {ab}, so AD/AB = {fmt(k) if k.denominator == 1 else f'{k.numerator}/{k.denominator}'}.",
             "Basic Proportionality Theorem: a line parallel to one side cuts the other two sides in the same ratio.",
             f"So AE/AC is also {k.numerator}/{k.denominator}: AE = {ac} × {k.numerator}/{k.denominator} = {fmt_q(ae)}.",
             f"△ADE ~ △ABC: each side of ADE is {k.numerator}/{k.denominator} of the matching side of ABC."]
    par = _parallel(D, E, B, C)
    return _out({"ab": ab, "ac": ac, "ad": ad}, {**d.values(), "ae": fmt_q(ae)}, steps,
                [_slider("ad", "AD", 1, ab - 1, ad)],
                [_claim("DE ∥ BC", par), _claim("AE/AC = AD/AB", abs(dist(A, E) / ac - ad / ab) < 1e-9)])


_TAN = {30: ("1/√3", 1 / math.sqrt(3)), 45: ("1", 1.0), 60: ("√3", math.sqrt(3))}


def _heights(p: dict, c: SceneCtx) -> dict:
    th = _int(p, "angle", 30, 60)
    if th not in _TAN:
        raise SceneError("angle of elevation: 30, 45 or 60")
    find = _choice(p, "find", ["height", "distance"], "height")
    val = _int(p, "value", 1, 500)
    txt, t = _TAN[th]
    if find == "height":
        dd, h = float(val), val * t
        exact = {30: f"{val}/√3", 45: f"{val}", 60: f"{val}√3"}[th]
        res = f"height = {val} × {txt} = {exact}{'' if th == 45 else f' ≈ {nf(h)}'} m"
        first = f"We stand {val} m from the foot of a tower."
    else:
        h, dd = float(val), val / t
        exact = {30: f"{val}√3", 45: f"{val}", 60: f"{val}/√3"}[th]
        res = f"distance = {val} ÷ ({txt}) = {exact}{'' if th == 45 else f' ≈ {nf(dd)}'} m"
        first = f"A tower is {val} m tall."
    s = 4 / max(dd, h)
    O, F_, T = (0.0, 0.0), (dd * s, 0.0), (dd * s, h * s)
    d = Draw()
    d.seg(0, (-0.3, 0), (dd * s + 0.6, 0), color="muted")
    d.seg(0, F_, T, w=5, color="orange")
    d.pt(0, O, "You")
    d.seg(1, O, T, dash=True, color="blue")
    d.add("angle", 1, at=O, r=0.8, **{"from": 0, "to": th}, label=f"{th}°", color="blue")
    d.add("right", 2, at=F_, a=O, b=T, color="purple")
    d.label(3, ((dd * s) / 2, -0.35), f"{nf(dd)} m", fs=12)
    d.label(3, (dd * s + 0.5, h * s / 2), f"{nf(h)} m", fs=12)
    steps = [first, f"The angle of elevation of its top is {th}°.",
             f"tan {th}° = height ÷ distance, and tan {th}° = {txt}.", f"So {res}."]
    return _out({"angle": th, "find": find, "value": val}, {**d.values(), "height": nf(h), "distance": nf(dd)}, steps,
                [_slider("value", "Known length (m)", 1, 200, min(val, 200))],
                [_claim("tan matches the picture", abs(h / dd - t) < 1e-9)])


def _section(p: dict, c: SceneCtx) -> dict:
    kind = _choice(p, "kind", ["section", "midpoint", "area"], "section")
    g = lambda k: _int(p, k, -10, 10)  # noqa: E731
    x1, y1, x2, y2 = g("x1"), g("y1"), g("x2"), g("y2")
    d = Draw()
    lo = min(-1, x1, x2, y1, y2, *(g(k) for k in ("x3", "y3") if kind == "area")) - 1
    hi = max(1, x1, x2, y1, y2, *(g(k) for k in ("x3", "y3") if kind == "area")) + 1
    d.add("grid", 0, x0=lo, x1=hi, y0=lo, y1=hi)
    A, B = (x1, y1), (x2, y2)
    d.pt(0, A, f"A({x1}, {y1})")
    d.pt(0, B, f"B({x2}, {y2})")
    if kind == "area":
        x3, y3 = g("x3"), g("y3")
        C = (x3, y3)
        d.pt(0, C, f"C({x3}, {y3})")
        val = F(x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2), 2)
        if val == 0:
            raise SceneError("the three points are on one line")
        d.poly(1, [A, B, C], fill="green")
        steps = ["Plot A, B and C and join them.",
                 "Area = ½ |x₁(y₂ − y₃) + x₂(y₃ − y₁) + x₃(y₁ − y₂)|.",
                 f"= ½ |{x1}({y2 - y3}) + {x2}({y3 - y1}) + {x3}({y1 - y2})|.",
                 f"So the area = {fmt_q(abs(val))} square units."]
        from app.services.lesson_scene import shoelace
        return _out({"kind": kind, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "x3": x3, "y3": y3},
                    {**d.values(), "area": fmt_q(abs(val))}, steps, [],
                    [_claim("matches the shoelace area", abs(val) == shoelace([(F(x1), F(y1)), (F(x2), F(y2)), (F(x3), F(y3))]))])
    if kind == "midpoint":
        m = n = 1
    else:
        m, n = _int(p, "m", 1, 9), _int(p, "n", 1, 9)
    px, py = F(m * x2 + n * x1, m + n), F(m * y2 + n * y1, m + n)
    d.seg(1, A, B, color="blue", w=2.5)
    d.pt(4, (float(px), float(py)), f"P({fmt_q(px)}, {fmt_q(py)})", color="red")
    if kind == "midpoint":
        steps = [f"A({x1}, {y1}) and B({x2}, {y2}) are joined.", "The midpoint P is halfway between them.",
                 f"x = ({x1} + {x2}) ÷ 2 = {fmt_q(px)}.", f"y = ({y1} + {y2}) ÷ 2 = {fmt_q(py)}.",
                 f"So P = ({fmt_q(px)}, {fmt_q(py)})."]
    else:
        steps = [f"A({x1}, {y1}) and B({x2}, {y2}) are joined.", f"P divides AB in the ratio {m} : {n}.",
                 f"x = ({m}×{x2} + {n}×{x1}) ÷ ({m}+{n}) = {fmt_q(px)}.",
                 f"y = ({m}×{y2} + {n}×{y1}) ÷ ({m}+{n}) = {fmt_q(py)}.",
                 f"So P = ({fmt_q(px)}, {fmt_q(py)})."]
    ratio_ok = abs(dist(A, (float(px), float(py))) * n - dist((float(px), float(py)), B) * m) < 1e-9
    clean = {"kind": kind, "x1": x1, "y1": y1, "x2": x2, "y2": y2}
    if kind == "section":
        clean.update(m=m, n=n)
    return _out(clean, {**d.values(), "px": fmt_q(px), "py": fmt_q(py)}, steps,
                [_slider("m", "m", 1, 9, m), _slider("n", "n", 1, 9, n)] if kind == "section" else [],
                [_claim("AP : PB = m : n", ratio_ok)])


def _shadow(p: dict, c: SceneCtx) -> dict:
    h, sun = _int(p, "height", 1, 20), _int(p, "sun", 10, 80)
    L = h / math.tan(math.radians(sun))
    d = Draw()
    d.seg(0, (-1, 0), (max(L, 3) + 1.5, 0), color="muted")
    d.poly(0, [(-0.2, 0), (0.2, 0), (0.2, h), (-0.2, h)], fill="orange")
    sunp = polar((0, h), 3 + h * 0.4, 180 - sun)
    d.poly(1, [(0.2, 0), (L, 0), (L, 0.12), (0.2, 0.12)], fill="purple", color="none")
    d.add("circle", 2, c=sunp, r=0.5, fill="orange")
    d.seg(2, sunp, (L, 0), color="orange", dash=True)
    d.add("angle", 3, at=(L, 0), r=0.8, **{"from": 180 - sun, "to": 180}, label=f"{sun}°", color="orange")
    d.label(3, (L / 2, -0.5), f"≈ {nf(L)} m", fs=12)
    steps = ["Light travels in straight lines.",
             "The opaque pole blocks the light, so a shadow forms behind it.",
             "The ray just passing the top of the pole marks where the shadow ends.",
             f"With the sun {sun}° high, a {h} m pole's shadow is about {nf(L)} m long.",
             "Lower sun, longer shadow. Higher sun, shorter shadow."]
    return _out({"height": h, "sun": sun}, {**d.values(), "shadow": nf(L)}, steps,
                [_slider("sun", "Sun height (°)", 10, 80, sun, 5)],
                [_claim("shadow = height ÷ tan(sun angle)", abs(L * math.tan(math.radians(sun)) - h) < 1e-9)])


R = register
R("geometry_basics", _geometry_basics, 6, 9, title="Basic ideas of geometry",
  guide="{items: list of point|segment|ray|line|intersecting|parallel|plane|unique_line}: one idea per step")
R("angle_types", _angle_types, 4, 8, grounded=("angle",), title="Measuring and naming angles",
  guide="{angle 1-359 (Class 4-5: up to 180)}: measure with a protractor; acute, right, obtuse, straight, reflex")
R("shape_sides", _shape_sides, 1, 8, grounded=("sides",), title="Sides and corners",
  guide="{shape: circle|triangle|square|rectangle|pentagon|hexagon|octagon, or sides 3-10}: count sides and corners; Class 6+ angle sum")
R("symmetry", _symmetry, 3, 8, title="Lines of symmetry",
  guide="{shape: " + "|".join(list(_SYM_SHAPES) + ["circle"]) + "}: fold lines; Class 7+ rotational order")
R("solid_shapes", _solid_shapes, 3, 8, title="Faces, edges and vertices",
  guide="{solid: " + "|".join(list(_SOLIDS) + list(_CURVED)) + "}: count faces, edges, vertices; Class 8 Euler; the net")
R("quadrilateral_props", _quadrilateral_props, 8, 9, grounded=("a", "b"), title="Properties of quadrilaterals",
  guide="{shape: square{a}|rectangle{a,b}|rhombus{a,angle}|parallelogram{a,b,angle}|trapezium{a,b,h}|kite{w,top,bottom}}: sides, parallel sides, angles, diagonals")
R("congruent_triangles", _congruence, 7, 9, title="Congruent triangles",
  guide="{rule: SSS{a,b,c}|SAS{b,c,A}|ASA{B,C,a}|RHS{hyp,side}}: match the parts, then the rest must match")
R("circle_theorem", _circle_theorem, 9, 10, title="Circle theorems",
  guide="{kind: chord{radius,chord}|angle_centre{angle 10-89}|semicircle|tangent{radius,distance} (Class 10)}: perpendicular bisects chord, angle at centre = 2×, angle in semicircle, tangent ⟂ radius")
R("construction", _construction, 6, 10, title="Ruler-and-compass construction",
  guide="{kind: perpendicular_bisector{length}|angle_bisector{angle}|angle{30|45|60|90|120}|triangle_sss{a,b,c} (7+)|divide_segment{length,m,n} (10)|tangents{radius,distance} (10)}: step-by-step compass arcs")
R("similar_triangles", _bpt, 10, 10, grounded=("ab", "ad"), title="Basic Proportionality Theorem",
  guide="{ab, ac, ad < ab}: DE ∥ BC cuts AB and AC in the same ratio; similar triangles")
R("heights_distances", _heights, 10, 10, grounded=("angle", "value"), title="Heights and distances",
  guide="{angle 30|45|60, find: height|distance, value (the known length in m)}: angle of elevation with tan")
R("section_point", _section, 10, 10, grounded=("x1", "y1", "x2", "y2"), title="Section formula and area",
  guide="{kind: section{x1,y1,x2,y2,m,n}|midpoint{x1,y1,x2,y2}|area{x1,y1,x2,y2,x3,y3}}: coordinates −10..10")
R("shadow_sim", _shadow, 6, 8, subject="science", grounded=("height",), title="Shadows",
  guide="{height 1-20 m, sun 10-80°}: straight-line light makes a shadow; its length changes with the sun")
