"""Checked teaching scenes for lesson steps (Classes 1-10).

The planner may ask for a ``scene`` on a teaching step: a template name plus a few numbers.
This module is the only place those numbers become a visual. It:

1. checks the template is known and fits the student's class,
2. checks every number is a sensible, in-range value,
3. checks the numbers agree with the step's own text (no 12 x 10 picture under a 10 x 8 story),
4. computes every value in code (the LLM never does arithmetic),
5. checks each mathematical claim the scene will show, and
6. returns step captions written for the student's class band.

If any check fails the scene is dropped (``None``) and the step falls back to its
textbook figure or catalog lab. A wrong picture is worse than no picture.

Captions use ``{name}`` placeholders filled from ``values``. The frontend recomputes the
same values when the student moves a slider (``lesson-scene`` renderers), so the words
and the picture always show the same numbers.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from dataclasses import dataclass
from typing import Any, Callable

# ---------------------------------------------------------------------------
# Class bands: the same scene speaks differently to a Class 2 and a Class 9 student.
# ---------------------------------------------------------------------------


def class_number(class_level: str | int | None) -> int | None:
    """``"Class 7"`` / ``"7"`` / ``7`` -> 7. ``None`` when unknown."""
    if isinstance(class_level, int):
        return class_level if 1 <= class_level <= 12 else None
    m = re.search(r"\d{1,2}", str(class_level or ""))
    if not m:
        return None
    n = int(m.group())
    return n if 1 <= n <= 12 else None


def band(class_level: str | int | None) -> str:
    """early = Classes 1-3, middle = 4-7, upper = 8-10 (and unknown)."""
    n = class_number(class_level)
    if n is None:
        return "middle"
    if n <= 3:
        return "early"
    if n <= 7:
        return "middle"
    return "upper"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def fmt(x: Fraction | float | int) -> str:
    """Whole numbers stay whole; others get at most 2 decimals (no float noise)."""
    if isinstance(x, Fraction):
        if x.denominator == 1:
            return str(x.numerator)
        x = float(x)
    if isinstance(x, float):
        if abs(x - round(x)) < 1e-9:
            return str(int(round(x)))
        return f"{x:.2f}".rstrip("0").rstrip(".")
    return str(x)


def fmt_q(x: Fraction | float | int) -> str:
    """Exact when it matters: 4/3 stays "4/3 (≈ 1.33)" instead of a rounded 1.33 that breaks the sum."""
    if isinstance(x, Fraction) and x.denominator != 1:
        d = x.denominator
        while d % 2 == 0:
            d //= 2
        while d % 5 == 0:
            d //= 5
        if d != 1 or len(fmt(x).split(".")[-1]) > 2 and float(x) != float(fmt(x)):
            return f"{x.numerator}/{x.denominator} (≈ {fmt(float(x))})"
    return fmt(x)


def shoelace(points: list[tuple[Fraction, Fraction]]) -> Fraction:
    """Exact polygon area from corner points."""
    total = Fraction(0)
    for i, (x1, y1) in enumerate(points):
        x2, y2 = points[(i + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


class SceneError(ValueError):
    """A check failed: the scene must not be shown."""


def _int(params: dict, key: str, lo: int, hi: int, default: int | None = None) -> int:
    raw = params.get(key, default)
    if raw is None:
        raise SceneError(f"missing {key}")
    if isinstance(raw, bool):
        raise SceneError(f"{key} is not a number")
    try:
        val = Fraction(str(raw))
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError(f"{key} is not a number") from exc
    if val.denominator != 1:
        raise SceneError(f"{key} must be a whole number")
    n = int(val)
    if not lo <= n <= hi:
        raise SceneError(f"{key}={n} outside {lo}..{hi}")
    return n


def _unit(params: dict) -> str:
    unit = str(params.get("unit") or "cm").strip().lower()
    return unit if unit in {"cm", "m", "mm", "km", "units"} else "cm"


def _claim(text: str, ok: bool) -> dict:
    return {"text": text, "ok": bool(ok)}


def _slider(id_: str, label: str, lo: int, hi: int, default: int, step: int = 1) -> dict:
    return {"id": id_, "label": label, "min": lo, "max": hi, "step": step, "default": default}


# ---------------------------------------------------------------------------
# Templates. Each builder returns params (cleaned), values, steps, sliders, claims.
# Captions are plain, short sentences: at most ~15 words, everyday words.
# ---------------------------------------------------------------------------


def _rect_area_grid(p: dict, b: str) -> dict:
    L = _int(p, "length", 1, 12)
    W = _int(p, "width", 1, 10)
    unit = _unit(p)
    A = L * W
    cells = sum(1 for _r in range(W) for _c in range(L))
    sq = "box" if b == "early" else "unit square"
    steps = [
        "This rectangle is {length} " + unit + " long and {width} " + unit + " wide.",
        f"Fill it with small {sq}es. Each one is 1 {unit} on every side."
        if b == "early"
        else f"Fill it with {sq}s. Each one is 1 {unit} by 1 {unit}.",
        "One row has {length} " + sq + ("es." if b == "early" else "s."),
        "There are {width} rows.",
        "Count them all: {area} " + sq + "es. So the area is {area} square " + unit + "."
        if b == "early"
        else "{width} rows of {length} make {length} × {width} = {area}. Area = {area} " + unit + "².",
    ]
    return {
        "params": {"length": L, "width": W, "unit": unit},
        "values": {"length": L, "width": W, "area": A},
        "steps": steps,
        "sliders": [_slider("length", "Length", 1, 12, L), _slider("width", "Width", 1, 10, W)],
        "claims": [
            _claim("area = length × width", A == L * W),
            _claim("squares drawn = area", cells == A),
        ],
    }


def _triangle_half_rect(p: dict, b: str) -> dict:
    base = _int(p, "base", 2, 12)
    h = _int(p, "height", 2, 10)
    apex = _int(p, "apex", 0, base, default=base // 2)
    unit = _unit(p)
    F = Fraction
    tri = shoelace([(F(0), F(0)), (F(base), F(0)), (F(apex), F(h))])
    rect = F(base * h)
    left = shoelace([(F(0), F(0)), (F(apex), F(0)), (F(apex), F(h))])
    right = shoelace([(F(apex), F(0)), (F(base), F(0)), (F(apex), F(h))])
    area = F(base * h, 2)
    steps = [
        "Draw a rectangle around the triangle. It is {base} " + unit + " by {height} " + unit + ".",
        "The rectangle's area is {base} × {height} = {rect} " + unit + "².",
        "Drop a straight line from the top corner down to the base. This is the height.",
        "Each part of the rectangle is cut into two equal halves.",
        "One half of each part is inside the triangle. So the triangle is half the rectangle.",
        "Triangle area = ½ × {base} × {height} = {area} " + unit + "².",
    ]
    if b == "early":
        steps[4] = "Look: the triangle covers exactly half of the rectangle."
    return {
        "params": {"base": base, "height": h, "apex": apex, "unit": unit},
        "values": {"base": base, "height": h, "apex": apex, "rect": fmt(rect), "area": fmt(area)},
        "steps": steps,
        "sliders": [
            _slider("base", "Base", 2, 12, base),
            _slider("height", "Height", 2, 10, h),
            _slider("apex", "Move top corner", 0, 12, apex),
        ],
        "claims": [
            _claim("triangle drawn = ½ × base × height", tri == area),
            _claim("triangle = half of rectangle", tri * 2 == rect),
            _claim("each part split in half", left * 2 == F(apex * h) and right * 2 == F((base - apex) * h)),
        ],
    }


def _parallelogram_to_rect(p: dict, b: str) -> dict:
    base = _int(p, "base", 3, 12)
    h = _int(p, "height", 2, 8)
    slant = _int(p, "slant", 1, 4, default=2)
    if slant >= base:
        raise SceneError("slant must be shorter than base")
    unit = _unit(p)
    F = Fraction
    para = shoelace([(F(0), F(0)), (F(base), F(0)), (F(base + slant), F(h)), (F(slant), F(h))])
    cut = shoelace([(F(0), F(0)), (F(slant), F(0)), (F(slant), F(h))])
    moved = shoelace([(F(base), F(0)), (F(base + slant), F(0)), (F(base + slant), F(h))])
    rect = shoelace([(F(slant), F(0)), (F(base + slant), F(0)), (F(base + slant), F(h)), (F(slant), F(h))])
    steps = [
        "Here is a parallelogram. Its base is {base} " + unit + ".",
        "Its height is {height} " + unit + ". Height is the straight-up distance, not the slanted side.",
        "Cut off the triangle on the left along the height line.",
        "Slide that triangle to the right side. It fits exactly.",
        "Now it is a rectangle: {base} " + unit + " by {height} " + unit + ".",
        "Area = base × height = {base} × {height} = {area} " + unit + "².",
    ]
    return {
        "params": {"base": base, "height": h, "slant": slant, "unit": unit},
        "values": {"base": base, "height": h, "slant": slant, "area": base * h},
        "steps": steps,
        "sliders": [
            _slider("base", "Base", 3, 12, base),
            _slider("height", "Height", 2, 8, h),
            _slider("slant", "Slant", 1, 4, slant),
        ],
        "claims": [
            _claim("parallelogram = base × height", para == base * h),
            _claim("moved triangle is the same size", cut == moved),
            _claim("rectangle = parallelogram", rect == para),
        ],
    }


def _path_area(p: dict, b: str) -> dict:
    OL = _int(p, "outer_length", 2, 40)
    OW = _int(p, "outer_width", 2, 40)
    IL = _int(p, "inner_length", 1, 39)
    IW = _int(p, "inner_width", 1, 39)
    if IL >= OL or IW >= OW:
        raise SceneError("inner rectangle must fit inside outer")
    if (OL - IL) % 2 or (OW - IW) % 2:
        raise SceneError("path must be the same width on both sides")
    unit = _unit(p)
    outer, inner = OL * OW, IL * IW
    path = outer - inner
    w_side, w_end = (OL - IL) // 2, (OW - IW) // 2
    strips = 2 * (OL * w_end) + 2 * (IW * w_side)
    steps = [
        "The whole thing, path and park, is {outer_length} " + unit + " by {outer_width} " + unit + ".",
        "Big rectangle area = {outer_length} × {outer_width} = {outer} " + unit + "².",
        "The park inside is {inner_length} " + unit + " by {inner_width} " + unit + ".",
        "Park area = {inner_length} × {inner_width} = {inner} " + unit + "².",
        "Take the park away. What is left is the path.",
        "Path area = {outer} − {inner} = {path} " + unit + "².",
    ]
    return {
        "params": {"outer_length": OL, "outer_width": OW, "inner_length": IL, "inner_width": IW, "unit": unit},
        "values": {
            "outer_length": OL, "outer_width": OW, "inner_length": IL, "inner_width": IW,
            "outer": outer, "inner": inner, "path": path,
        },
        "steps": steps,
        "sliders": [],
        "claims": [
            _claim("path = outer − inner", path == OL * OW - IL * IW),
            _claim("path strips add up to the same area", strips == path),
            _claim("path area is positive", path > 0),
        ],
    }


def _square_dissection(p: dict, b: str) -> dict:
    side = _int(p, "side", 2, 12)
    ang = _int(p, "angle", 8, 35, default=22)
    unit = _unit(p)
    t = math.radians(ang)
    pieces_each = shoelace(
        [
            (Fraction(0), Fraction(0)),
            (Fraction(side, 2), Fraction(side, 2) * Fraction(math.tan(t))),
            (Fraction(side, 2), Fraction(side, 2)),
            (-Fraction(side, 2) * Fraction(math.tan(t)), Fraction(side, 2)),
        ]
    )
    pieces = float(4 * pieces_each)
    big_exact = (side / math.cos(t)) ** 2
    hole_exact = (side * math.tan(t)) ** 2
    # Shown to 2 decimals: round the big square, then take the hole from it, so the
    # sum the student reads (big − hole = pieces) is exact on screen too.
    big = round(big_exact, 2)
    hole = round(big - side * side, 2)
    steps = [
        "Here is a square with side {side} " + unit + ". Its area is {pieces} " + unit + "².",
        "Make two straight cuts through the middle. They meet at a square corner.",
        "Now there are 4 pieces, all the same. Together they still cover {pieces} " + unit + "².",
        "Slide each piece outward. Do not turn it. Watch the gap in the middle.",
        "The pieces make a bigger square of {big} " + unit + "². It has a hole of {hole} " + unit + "².",
        "Pieces = {big} − {hole} = {pieces} " + unit + "². Moving pieces never changes their area.",
    ]
    if b == "early":
        steps[4] = "The pieces make a bigger square with a hole in the middle."
        steps[5] = "The pieces did not grow or shrink. Only the shape changed."
    return {
        "params": {"side": side, "angle": ang, "unit": unit},
        "values": {"side": side, "angle": ang, "pieces": fmt(pieces), "big": fmt(big), "hole": fmt(hole)},
        "steps": steps,
        "sliders": [_slider("angle", "Cut angle", 8, 35, ang)],
        "claims": [
            _claim("pieces = side × side", abs(pieces - side * side) < 1e-6),
            _claim("big square − hole = pieces", abs(big_exact - hole_exact - pieces) < 1e-6),
            _claim("shown hole is the true hole", abs(hole - hole_exact) < 0.011),
            _claim("shown numbers add up", abs(big - hole - side * side) < 1e-9),
        ],
    }


def _number_line_jumps(p: dict, b: str, cls: int | None) -> dict:
    start = _int(p, "start", -100, 100)
    raw = p.get("jumps")
    if not isinstance(raw, list) or not 1 <= len(raw) <= 6:
        raise SceneError("jumps must be a list of 1-6 numbers")
    jumps = [_int({"j": j}, "j", -50, 50) for j in raw]
    if any(j == 0 for j in jumps):
        raise SceneError("a jump of 0 teaches nothing")
    stops = [start]
    for j in jumps:
        stops.append(stops[-1] + j)
    if cls is not None and cls < 6 and min(stops) < 0:
        raise SceneError("negative numbers before Class 6")
    end = stops[-1]
    steps = ["Start at {start} on the number line."]
    for i, j in enumerate(jumps):
        a, z = stops[i], stops[i + 1]
        if j > 0:
            steps.append(f"Jump {j} forward: {a} + {j} = {z}.")
        else:
            steps.append(f"Jump {-j} back: {a} − {-j} = {z}.")
    expr = str(start) + "".join(f" + {j}" if j > 0 else f" − {-j}" for j in jumps)
    steps.append(f"You land on {{end}}. So {expr} = {{end}}.")
    return {
        "params": {"start": start, "jumps": jumps},
        "values": {"start": start, "end": end, "stops": stops},
        "steps": steps,
        "sliders": [],
        "claims": [
            _claim("end = start + all jumps", end == start + sum(jumps)),
            _claim("each stop = previous stop + jump", all(stops[i + 1] - stops[i] == jumps[i] for i in range(len(jumps)))),
        ],
    }


def _same_perimeter(p: dict, b: str) -> dict:
    P = _int(p, "perimeter", 8, 40)
    if P % 2:
        raise SceneError("perimeter must be even for whole-number sides")
    half = P // 2
    L = _int(p, "length", 1, half - 1, default=max(1, half - 1))
    W = half - L
    unit = _unit(p)
    options = [(l, half - l) for l in range(1, half)]
    best = max(l * w for l, w in options)
    steps = [
        "This string is {perimeter} " + unit + " long. Make a rectangle with it.",
        "Length {length} " + unit + " and width {width} " + unit + ". Perimeter = {perimeter} " + unit + ".",
        "Area = {length} × {width} = {area} " + unit + "².",
        "Move the slider. The perimeter stays {perimeter} " + unit + ", but the area changes.",
        "So the same boundary can hold different amounts of space inside.",
    ]
    return {
        "params": {"perimeter": P, "length": L, "unit": unit},
        "values": {"perimeter": P, "length": L, "width": W, "area": L * W, "best": best},
        "steps": steps,
        "sliders": [_slider("length", "Length", 1, half - 1, L)],
        "claims": [
            _claim("every choice keeps the perimeter", all(2 * (l + w) == P for l, w in options)),
            _claim("areas are not all equal", len({l * w for l, w in options}) > 1 or half <= 3),
            _claim("width = half perimeter − length", W == half - L),
        ],
    }


def _fraction_bar(p: dict, b: str) -> dict:
    d = _int(p, "denominator", 1, 12)
    n = _int(p, "numerator", 0, d)
    whole = "chocolate bar" if b == "early" else "whole"
    steps = [
        f"Here is one {whole}.",
        "Cut it into {denominator} equal parts.",
        "Each part is 1/{denominator} of the " + ("bar." if b == "early" else "whole."),
        "Colour {numerator} parts. That is {numerator}/{denominator}.",
    ]
    if b != "early":
        steps.append("The bottom number counts equal parts. The top number counts the coloured ones.")
    return {
        "params": {"numerator": n, "denominator": d},
        "values": {"numerator": n, "denominator": d, "percent": fmt(Fraction(100 * n, d))},
        "steps": steps,
        "sliders": [_slider("denominator", "Equal parts", 1, 12, d), _slider("numerator", "Coloured parts", 0, 12, n)],
        "claims": [_claim("coloured ≤ total parts", 0 <= n <= d), _claim("parts are equal", d >= 1)],
    }


# ---------------------------------------------------------------------------
# Registry. Other modules (lesson_scene_*.py) add templates with ``register``.
# ---------------------------------------------------------------------------


@dataclass
class SceneCtx:
    """What a builder may look at besides its params."""

    cls: int | None
    band: str
    text: str  # the step's own words: explain + example + check


@dataclass
class Template:
    builder: Callable[[dict, SceneCtx], dict]
    lo: int
    hi: int
    grounded: tuple[str, ...]  # params whose numbers must appear in the step text
    title: str
    subject: str  # "math" | "science" | "both"
    guide: str  # one planner line: params and what it shows
    needs_text: bool = False  # labels come from the step text, so the text is required


TEMPLATES: dict[str, Template] = {}
# Templates whose slider values the frontend recomputes itself (scene-math.ts). All others are "live".
CLIENT_COMPUTED = frozenset({
    "rect_area_grid", "triangle_half_rect", "parallelogram_to_rect", "path_area",
    "square_dissection", "number_line_jumps", "same_perimeter", "fraction_bar",
})


def register(name: str, builder, lo: int, hi: int, *, title: str, guide: str,
             grounded: tuple[str, ...] = (), subject: str = "math", needs_text: bool = False) -> None:
    TEMPLATES[name] = Template(builder, lo, hi, grounded, title, subject, guide, needs_text)


register("rect_area_grid", lambda p, c: _rect_area_grid(p, c.band), 2, 10, grounded=("length", "width"),
         title="Area by counting squares",
         guide="{length 1-12, width 1-10, unit}: area by counting unit squares")
register("triangle_half_rect", lambda p, c: _triangle_half_rect(p, c.band), 5, 10, grounded=("base", "height"),
         title="A triangle is half a rectangle",
         guide="{base 2-12, height 2-10, apex 0..base, unit}: triangle is half its rectangle")
register("parallelogram_to_rect", lambda p, c: _parallelogram_to_rect(p, c.band), 6, 10, grounded=("base", "height"),
         title="Parallelogram becomes a rectangle",
         guide="{base 3-12, height 2-8, slant 1-4, unit}: cut a triangle and slide it to make a rectangle")
register("path_area", lambda p, c: _path_area(p, c.band), 6, 10,
         grounded=("outer_length", "outer_width", "inner_length", "inner_width"), title="Area of a path",
         guide="{outer_length, outer_width, inner_length, inner_width, unit}: path = outer − inner (same width on both sides)")
register("square_dissection", lambda p, c: _square_dissection(p, c.band), 4, 10, grounded=("side",),
         title="Cut and move: area stays the same",
         guide="{side 2-12, angle 8-35, unit}: cut a square into 4 pieces, slide them into a bigger square with a hole")
register("number_line_jumps", lambda p, c: _number_line_jumps(p, c.band, c.cls), 1, 10, grounded=("start",),
         title="Jumps on the number line",
         guide="{start, jumps:[1-6 numbers]}: add and subtract (also integers) as jumps")
register("same_perimeter", lambda p, c: _same_perimeter(p, c.band), 4, 10, grounded=("perimeter",),
         title="Same perimeter, different area",
         guide="{perimeter even 8-40, length, unit}: same perimeter, different area")
register("fraction_bar", lambda p, c: _fraction_bar(p, c.band), 2, 8, grounded=("numerator", "denominator"),
         title="Fractions as equal parts", guide="{numerator, denominator 1-12}: a fraction as equal parts")


def _numbers_in(text: str) -> set[str]:
    # "13,520" is 13520: large numbers were refused as "not in the step" because of their commas.
    plain = re.sub(r"(?<=\d),(?=\d{2,3}(?:,\d{2,3})*(?!\d))", "", text or "")
    return {m.lstrip("+") for t in (text or "", plain) for m in re.findall(r"[-+]?\d+(?:\.\d+)?", t)}


def _grounded(params: dict, keys: tuple[str, ...], step_text: str) -> bool:
    """Numbers the student will see must be the numbers the step talks about.

    A step with no numbers at all (a pure idea step) may use any sensible numbers.
    """
    said = _numbers_in(step_text)
    if not said:
        return True
    for k in keys:
        if k in params and str(params[k]) not in said:
            return False
    return True


def build_scene(raw: Any, class_level: str | int | None = "", step_text: str = "") -> dict | None:
    """Return a checked scene for the frontend, or ``None`` when any check fails."""
    scene, _reason = build_scene_verbose(raw, class_level, step_text)
    return scene


def build_scene_verbose(
    raw: Any, class_level: str | int | None = "", step_text: str = ""
) -> tuple[dict | None, str]:
    """Same as :func:`build_scene`, plus the reason a scene was dropped (for logs and tests)."""
    if not isinstance(raw, dict):
        return None, "not an object"
    name = str(raw.get("template") or "").strip().lower()
    if name not in TEMPLATES:
        return None, f"unknown template {name!r}"
    t = TEMPLATES[name]
    cls = class_number(class_level)
    if cls is not None and not t.lo <= cls <= t.hi:
        return None, f"{name} is for Classes {t.lo}-{t.hi}, not {cls}"
    if t.needs_text and not (step_text or "").strip():
        return None, "needs the step text to check its labels"
    params = raw.get("params") if isinstance(raw.get("params"), dict) else {}
    for a, k in ALIASES.get(name, {}).items():  # the textbook word the planner used for a param
        if a in params and k not in params:
            params = {**{x: y for x, y in params.items() if x != a}, k: params[a]}
    b = band(class_level)
    try:
        built = t.builder(params, SceneCtx(cls=cls, band=b, text=step_text or ""))
    except SceneError as exc:
        return None, str(exc)
    except (TypeError, ValueError, ZeroDivisionError, OverflowError) as exc:
        return None, f"bad params: {exc}"
    failed = [c["text"] for c in built["claims"] if not c["ok"]]
    if failed:
        return None, f"claim failed: {failed}"
    if step_text and not _grounded(built["params"], t.grounded, step_text):
        return None, "numbers do not match the step text"
    if any(len(cap.split()) > 24 for cap in built["steps"]):
        return None, "a caption is too long for a young reader"
    return {
        "template": name,
        "title": built.get("title") or t.title,
        "band": b,
        "classLevel": str(cls) if cls is not None else "",
        "params": built["params"],
        "values": built["values"],
        "steps": built["steps"],
        "sliders": built["sliders"],
        "checks": [c["text"] for c in built["claims"]],
        # Sliders on these re-ask the server, which rebuilds captions and re-runs the checks.
        "live": bool(built["sliders"]) and name not in CLIENT_COMPUTED,
    }, ""


def scene_math_lesson(scene: dict, class_level: str = "") -> dict:
    """Wrap a checked scene as a ``math_lesson`` panel so the existing lab dock shows it."""
    return {
        "conceptName": scene.get("title") or "Lesson visual",
        "classLevel": class_level,
        "visualization": {
            "visualizationType": "lesson-scene",
            "title": scene.get("title") or "",
            "renderMode": "2d",
            "lessonScene": scene,
        },
    }


# Other names the planner uses for a param (it follows the textbook's word).
ALIASES = {"rect_area_grid": {"breadth": "width", "b": "width", "w": "width", "l": "length"},
           "cuboid_cubes": {"width": "breadth", "b": "breadth", "w": "breadth", "l": "length", "h": "height"},
           "parallelogram_to_rect": {"altitude": "height"}, "triangle_half_rect": {"altitude": "height"}}

# Still built (cached lessons use them) but no longer offered to the planner: money covers money_count.
RETIRED = {"money_count"}


def scene_subject(subject_name: str | None) -> str | None:
    """'math', 'science' or None (another subject: only the shared word templates apply)."""
    s = (subject_name or "").lower()
    if any(w in s for w in ("math", "ganit")):
        return "math"
    if any(w in s for w in ("science", "physics", "chemistry", "biology", "curiosity", "environmental", "evs")):
        return "science"
    return None


def planner_scene_guide(class_level: str | int | None = None, subject_name: str | None = None) -> str:
    """Planner instructions listing the templates for this class and subject (all when not given).

    A shorter list keeps the planner prompt small and stops it picking a template the class or
    subject cannot use (those would be dropped anyway)."""
    cls = class_number(class_level) if class_level not in (None, "") else None
    subj = scene_subject(subject_name) if subject_name is not None else "any"
    lines = [
        "- scene: a checked, animated picture drawn by code. Give one to EVERY step a template below "
        "shows (worked examples, rules with numbers, processes, comparisons, shapes, experiments); "
        "prefer it over interactive. Use the step's own numbers and words: every "
        "number must be one the explain, example or check uses, and every label must be words "
        "from this step. Omit it when no template fits. Templates (Classes) and params:"
    ]
    for name, t in TEMPLATES.items():
        if name in RETIRED:
            continue
        if cls is not None and not t.lo <= cls <= t.hi:
            continue
        if subj != "any" and t.subject != "both" and t.subject != subj:
            continue
        lines.append(f"  {name} ({t.subject}, Classes {t.lo}-{t.hi}) {t.guide}")
    lines.append(
        '  Format: "scene":{"template":"path_area","params":{"outer_length":12,"outer_width":10,'
        '"inner_length":8,"inner_width":6,"unit":"cm"}}'
    )
    return "\n".join(lines)


# Templates in other modules register themselves on import.
from app.services import lesson_scene_text as _lesson_scene_text  # noqa: E402,F401
from app.services import lesson_scene_formula as _lesson_scene_formula  # noqa: E402,F401
from app.services import lesson_scene_maths as _lesson_scene_maths  # noqa: E402,F401
from app.services import lesson_scene_sims as _lesson_scene_sims  # noqa: E402,F401
from app.services import lesson_scene_geo as _lesson_scene_geo  # noqa: E402,F401
from app.services import lesson_scene_numbers as _lesson_scene_numbers  # noqa: E402,F401
from app.services import lesson_scene_science as _lesson_scene_science  # noqa: E402,F401
from app.services import lesson_scene_more as _lesson_scene_more  # noqa: E402,F401
from app.services import lesson_scene_science_more as _lesson_scene_science_more  # noqa: E402,F401
from app.services import lesson_scene_figures as _lesson_scene_figures  # noqa: E402,F401
from app.services import lesson_scene_solve as _lesson_scene_solve  # noqa: E402,F401
from app.services import lesson_scene_explore as _lesson_scene_explore  # noqa: E402,F401

# Pictures made only of the step's words. A picture the student can change replaces them.
WORD_TEMPLATES = frozenset({"process_steps", "sort_groups", "compare_two", "parts_walkthrough"})

PLANNER_SCENE_GUIDE = planner_scene_guide()
TITLES = {name: t.title for name, t in TEMPLATES.items()}
