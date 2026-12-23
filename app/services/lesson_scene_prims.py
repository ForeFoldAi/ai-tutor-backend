"""Drawing primitives for server-built scenes.

The server works out every point, arc and label (so the maths is checked in one place) and
tags each primitive with the step ``s`` where it appears. One frontend renderer ("geo") draws
them in maths coordinates (y up), revealing step by step. Primitives:

  seg a b            line segment           ray a b        from a through b, arrow
  line a b           both ways, arrows      pt at          dot (+ label)
  arc c r from to    compass arc (degrees, counter-clockwise)
  circle c r         ellipse c rx ry        sector c r from to
  angle at from to   angle mark (+ label)   right at from  right-angle mark
  poly pts           filled polygon         path pts       polyline (arrow optional)
  label at text      arrow a b              grid x0 x1 y0 y1  axes with ticks
  cells cols rows on      many squares of one grid, numbered 1.. from the top left (numbers: show them)
  protractor c r     orbit c r n period     flow pts n speed   slide a dist dur
Common options: color, fill, dash, w (stroke px), label, fs (font px), until (hide from that step).
"""

from __future__ import annotations

import math
from fractions import Fraction


def r3(x) -> float:
    return round(float(x), 3)


def P(p) -> list[float]:
    return [r3(p[0]), r3(p[1])]


def polar(c, r, deg) -> tuple[float, float]:
    a = math.radians(deg)
    return (c[0] + r * math.cos(a), c[1] + r * math.sin(a))


def dist(a, b) -> float:
    return math.hypot(b[0] - a[0], b[1] - a[1])


def heading(a, b) -> float:
    """Direction from a to b in degrees (0 = right, counter-clockwise)."""
    return math.degrees(math.atan2(b[1] - a[1], b[0] - a[0])) % 360


def angle_at(v, a, b) -> float:
    """The (non-reflex) angle a-v-b in degrees."""
    d = abs(heading(v, a) - heading(v, b)) % 360
    return 360 - d if d > 180 else d


def nf(x) -> str:
    """A number for a caption: whole numbers plain, others to 2 decimals."""
    x = float(x)
    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))
    return f"{x:.2f}".rstrip("0").rstrip(".")


def eq(x) -> str:
    """'= 5' when exact, '≈ 4.47' when rounded."""
    return f"= {nf(x)}" if abs(float(x) - round(float(x), 2)) < 1e-9 else f"≈ {nf(x)}"


def dec(x) -> str:
    """Exact decimal for a fraction whose denominator is made of 2s and 5s (0.075 stays 0.075)."""
    q = Fraction(x)
    d, k = q.denominator, 0
    while d % 2 == 0 or d % 5 == 0:
        d //= 2 if d % 2 == 0 else 5
    if d != 1:  # never ends: keep it exact
        return f"{q.numerator}/{q.denominator} (≈ {nf(float(q))})"
    while (q * 10 ** k).denominator != 1:
        k += 1
    sign = "-" if q < 0 else ""
    n = abs(q.numerator * 10 ** k // q.denominator)
    if k == 0:
        return f"{sign}{n}"
    s = str(n).rjust(k + 1, "0")
    return f"{sign}{s[:-k]}.{s[-k:]}"


def sqrt_exact(q: Fraction) -> Fraction | None:
    """Exact square root of a non-negative fraction, or None when it is irrational."""
    if q < 0:
        return None
    n, d = q.numerator, q.denominator
    rn, rd = math.isqrt(n), math.isqrt(d)
    return Fraction(rn, rd) if rn * rn == n and rd * rd == d else None


class Draw:
    def __init__(self) -> None:
        self.items: list[dict] = []
        self._extent: list[tuple[float, float]] = []

    def _see(self, p, r: float = 0.0) -> None:
        self._extent += [(p[0] - r, p[1] - r), (p[0] + r, p[1] + r)]

    def add(self, t: str, s: int, **kw) -> "Draw":
        if t == "arc":  # an arc only needs room for the part it sweeps, not its whole circle
            for i in range(9):
                self._see(polar(kw["c"], float(kw["r"]), kw["from"] + (kw["to"] - kw["from"]) * i / 8))
        for k in ("a", "b", "c", "at"):
            if k in kw and kw[k] is not None:
                self._see(kw[k], float(kw.get("r", 0) or 0) if k == "c" and t != "arc" else 0)
                kw[k] = P(kw[k])
        if "pts" in kw:
            for q in kw["pts"]:
                self._see(q)
            kw["pts"] = [P(q) for q in kw["pts"]]
        if t == "ellipse":
            self._see((kw["c"][0] - kw["rx"], kw["c"][1] - kw["ry"]))
            self._see((kw["c"][0] + kw["rx"], kw["c"][1] + kw["ry"]))
        if t == "grid":
            self._see((kw["x0"], kw["y0"]))
            self._see((kw["x1"], kw["y1"]))
        for k in ("r", "rx", "ry", "from", "to", "dist"):
            if k in kw and isinstance(kw[k], (int, float, Fraction)):
                kw[k] = r3(kw[k])
        self.items.append({"t": t, "s": s, **{k: v for k, v in kw.items() if v is not None}})
        return self

    # Short names for the common ones.
    def seg(self, s, a, b, **kw):
        return self.add("seg", s, a=a, b=b, **kw)

    def pt(self, s, at, label=None, **kw):
        return self.add("pt", s, at=at, label=label, **kw)

    def label(self, s, at, text, **kw):
        return self.add("label", s, at=at, text=text, **kw)

    def poly(self, s, pts, **kw):
        return self.add("poly", s, pts=pts, **kw)

    def see(self, *pts) -> None:
        """Make sure these points are inside the picture (for labels placed outside shapes)."""
        for p in pts:
            self._see(p)

    def values(self, pad: float = 0.12, bbox: list[float] | None = None) -> dict:
        if bbox is None:
            xs = [p[0] for p in self._extent] or [0, 1]
            ys = [p[1] for p in self._extent] or [0, 1]
            w, h = max(xs) - min(xs) or 1, max(ys) - min(ys) or 1
            bbox = [min(xs) - w * pad, min(ys) - h * pad, max(xs) + w * pad, max(ys) + h * pad]
        if not all(math.isfinite(v) for v in bbox):
            from app.services.lesson_scene import SceneError  # late import: lesson_scene imports the builders

            raise SceneError("a point of the picture is not finite")
        return {"prims": self.items, "bbox": [r3(v) for v in bbox]}
