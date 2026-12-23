"""Word-problem bar models and labelled biology figures.

bar_model: the singapore-style bar for part-whole, comparison, equal-groups and fraction-of word
problems. Exactly one quantity is unknown; it is worked out here and checked by claims.

bio_figure: simple labelled sketches (plant cell, animal cell, flower, heart, digestive system,
neuron). The parts and the facts in the captions are fixed here (textbook facts), drawn as clean
schematics, never as photographs, and marked for teacher review. The step must name the figure,
and the parts it names are the ones highlighted.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, register
from app.services.lesson_scene_prims import Draw
from app.services.lesson_scene_text import grounded_label

F = Fraction


def _out(params, values, steps, sliders, claims):
    return {"params": params, "values": values, "steps": steps, "sliders": sliders, "claims": claims}


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _qt(q: Fraction) -> str:
    return str(q.numerator) if q.denominator == 1 else f"{q.numerator}/{q.denominator}"


def _num(raw, what: str) -> Fraction | None:
    if raw is None or raw == "" or raw == "?":
        return None
    try:
        q = F(str(raw).replace(",", "").strip())
    except (ValueError, ZeroDivisionError) as exc:
        raise SceneError(f"{what} must be a number or '?'") from exc
    if not 0 < q <= 100000:
        raise SceneError(f"{what} out of range")
    return q


def _text_nums(text: str) -> set[Fraction]:
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text or "")
    out = set()
    for tok in re.findall(r"(?<![\w.])\d+(?:\.\d+)?(?:/\d+)?", t):
        try:
            out.add(F(tok))
        except (ValueError, ZeroDivisionError):
            pass
    return out


def _label(raw, what: str, c: SceneCtx) -> str:
    s = str(raw or "").strip()
    if not s or len(s) > 24:
        raise SceneError(f"{what}: a short label from the step")
    if c.text and not grounded_label(s, c.text):
        raise SceneError(f"the step does not use the words {s!r}")
    return s


# --- Bar model -------------------------------------------------------------------------------------

_W = 10.0  # the longest bar is this wide


def _bar_model(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "").strip().lower().replace("-", "_").replace(" ", "_")
    if kind not in ("part_whole", "compare", "equal_groups", "fraction_of"):
        raise SceneError("kind: part_whole | compare | equal_groups | fraction_of")
    have = _text_nums(c.text)
    d = Draw()

    def known(q: Fraction | None, what: str) -> None:
        if q is not None and have and q not in have:
            raise SceneError(f"{what} {_qt(q)} is not a number the step uses")

    unit = str(p.get("unit") or "").strip()[:8]

    def show(q: Fraction) -> str:
        if unit in ("₹", "rs", "Rs"):
            return f"₹{_qt(q)}"
        return f"{_qt(q)} {unit}".strip()

    if kind == "part_whole":
        raw = p.get("parts")
        if not isinstance(raw, list) or not 2 <= len(raw) <= 4:
            raise SceneError("parts: 2-4 of {label, value or '?'}")
        labels = [_label(x.get("label") if isinstance(x, dict) else None, "part label", c) for x in raw]
        vals = [_num(x.get("value"), "part value") for x in raw]
        total = _num(p.get("total"), "total")
        tlabel = _label(p["total_label"], "total label", c) if p.get("total_label") else "total"
        if total is not None and None not in vals and sum(vals) == total:
            total = None  # nothing left to find: show how the parts make the total
        unknown = [i for i, v in enumerate(vals) if v is None] + (["total"] if total is None else [])
        if len(unknown) != 1:
            raise SceneError("exactly one of the parts or the total must be '?'")
        for v, lab in zip(vals, labels):
            known(v, lab)
        known(total, "total")
        if total is None:
            total = sum(vals)  # type: ignore[arg-type]
            answer, who = total, tlabel
        else:
            i = unknown[0]
            rest = total - sum(v for v in vals if v is not None)
            if rest <= 0:
                raise SceneError("the known parts are already more than the total")
            vals[i] = rest
            answer, who = rest, labels[i]
        k = _W / float(total)
        x = 0.0
        cols = ["blue", "orange", "green", "purple"]
        for j, (v, lab) in enumerate(zip(vals, labels)):
            w = float(v) * k
            is_q = unknown[0] == j
            d.poly(0, _rect(x, 0, x + w, 1), fill=cols[j], op=0.35 if not is_q else 0.12, color=cols[j], dash=[4, 3] if is_q else None)
            d.label(0, (x + w / 2, 1.45), lab, fs=11)
            if is_q:
                d.label(0, (x + w / 2, 0.5), "?", fs=15, color="red", until=2)
                d.label(2, (x + w / 2, 0.5), show(v), fs=13, color="red")
            else:
                d.label(0, (x + w / 2, 0.5), show(v), fs=13)
            x += w
        d.add("path", 1, pts=[(0, -0.2), (0, -0.5), (_W, -0.5), (_W, -0.2)], color="text")
        d.label(1, (_W / 2, -1.0), f"{tlabel}: " + ("?" if unknown[0] == "total" else show(total)), fs=12,
                until=2 if unknown[0] == "total" else None)
        if unknown[0] == "total":
            d.label(2, (_W / 2, -1.0), f"{tlabel}: {show(total)}", fs=12, color="red")
        known_parts = [show(v) for v, j in zip(vals, range(len(vals))) if j != unknown[0]]
        if unknown[0] == "total":
            work = " + ".join(show(v) for v in vals) + f" = {show(total)}"
            steps = ["Draw one bar for each part, side by side.", f"The whole bar is the {tlabel}: we do not know it yet.",
                     f"Add the parts: {work}."]
        else:
            work = f"{show(total)} − " + " − ".join(known_parts) + f" = {show(answer)}"
            steps = [f"The whole bar is the {tlabel}, {show(total)}. It is made of the parts.",
                     f"We know {', '.join(known_parts)}. The missing part is {who}.",
                     f"Take the known parts away: {work}."]
        claims = [_claim("parts add up to the whole", sum(vals) == total)]  # type: ignore[arg-type]
    elif kind == "compare":
        raw = p.get("items")
        if not isinstance(raw, list) or len(raw) != 2:
            raise SceneError("items: [bigger {label, value or '?'}, smaller {label, value or '?'}]")
        labels = [_label(x.get("label") if isinstance(x, dict) else None, "item label", c) for x in raw]
        big, small = (_num(x.get("value"), "item value") for x in raw)
        diff = _num(p.get("difference"), "difference")
        unknown = [n for n, v in (("big", big), ("small", small), ("diff", diff)) if v is None]
        if len(unknown) != 1:
            raise SceneError("exactly one of the two values or the difference must be '?'")
        known(big, labels[0]); known(small, labels[1]); known(diff, "difference")  # noqa: E702
        if diff is None:
            diff = big - small  # type: ignore[operator]
            answer, who = diff, "difference"
        elif big is None:
            big = small + diff  # type: ignore[operator]
            answer, who = big, labels[0]
        else:
            small = big - diff
            answer, who = small, labels[1]
        if not (big > small > 0):  # type: ignore[operator]
            raise SceneError("the first item must be the bigger one")
        k = _W / float(big)
        d.poly(0, _rect(0, 1.6, float(big) * k, 2.6), fill="blue", op=0.35 if who != labels[0] else 0.12, color="blue")
        d.poly(0, _rect(0, 0, float(small) * k, 1), fill="orange", op=0.35 if who != labels[1] else 0.12, color="orange")
        d.label(0, (-0.3, 2.1), labels[0], fs=11, anchor="end")
        d.label(0, (-0.3, 0.5), labels[1], fs=11, anchor="end")
        for (v, y, lab) in ((big, 2.1, labels[0]), (small, 0.5, labels[1])):
            x = float(v) * k / 2  # type: ignore[arg-type]
            if who == lab:
                d.label(0, (x, y), "?", fs=15, color="red", until=2)
                d.label(2, (x, y), show(v), fs=13, color="red")
            else:
                d.label(0, (x, y), show(v), fs=13)
        sx = float(small) * k
        d.poly(1, _rect(sx, 0, _W, 1), fill="none", color="red", dash=[4, 3])
        if who == "difference":
            d.label(1, ((sx + _W) / 2, 0.5), "?", fs=15, color="red", until=2)
            d.label(2, ((sx + _W) / 2, 0.5), show(diff), fs=13, color="red")
        else:
            d.label(1, ((sx + _W) / 2, 0.5), show(diff), fs=13, color="red")
        d.label(1, ((sx + _W) / 2, -0.45), "difference", fs=10, color="muted")
        d.see((-3.2, 0))
        ops = {"difference": f"{show(big)} − {show(small)} = {show(diff)}",
               labels[0]: f"{show(small)} + {show(diff)} = {show(big)}",
               labels[1]: f"{show(big)} − {show(diff)} = {show(small)}"}
        steps = [f"Draw a bar for {labels[0]} and a shorter bar for {labels[1]}, lined up on the left.",
                 "The dashed gap is how much more the longer bar is: the difference.",
                 f"So {ops[who]}."]
        claims = [_claim("bigger = smaller + difference", big == small + diff)]  # type: ignore[operator]
    elif kind == "equal_groups":
        groups = _num(p.get("groups"), "groups")
        each = _num(p.get("each"), "each")
        total = _num(p.get("total"), "total")
        unknown = [n for n, v in (("groups", groups), ("each", each), ("total", total)) if v is None]
        if len(unknown) != 1:
            raise SceneError("exactly one of groups, each, total must be '?'")
        known(groups, "groups"); known(each, "each"); known(total, "total")  # noqa: E702
        if total is None:
            total = groups * each  # type: ignore[operator]
            answer, who = total, "total"
        elif each is None:
            each = total / groups  # type: ignore[operator]
            answer, who = each, "each"
        else:
            groups = total / each
            answer, who = groups, "groups"
        if groups.denominator != 1 or not 2 <= groups <= 12:
            raise SceneError("groups must be a whole number 2-12")
        n = int(groups)
        w = _W / n
        for j in range(n):
            d.poly(0, _rect(j * w, 0, (j + 1) * w, 1), fill="green", op=0.3, color="green")
            if who == "each":
                d.label(0, ((j + 0.5) * w, 0.5), "?", fs=13, color="red", until=2)
                d.label(2, ((j + 0.5) * w, 0.5), show(each), fs=12, color="red")
            else:
                d.label(0 if who != "groups" else 2, ((j + 0.5) * w, 0.5), show(each), fs=12)
        d.add("path", 1, pts=[(0, -0.2), (0, -0.5), (_W, -0.5), (_W, -0.2)], color="text")
        if who == "total":
            d.label(1, (_W / 2, -1.0), "total: ?", fs=12, until=2)
            d.label(2, (_W / 2, -1.0), f"total: {show(total)}", fs=12, color="red")
        else:
            d.label(1, (_W / 2, -1.0), f"total: {show(total)}", fs=12)
        d.label(2 if who == "groups" else 0, (_W / 2, 1.5), f"{n} equal groups", fs=11, color="red" if who == "groups" else "muted")
        ops = {"total": f"{n} × {show(each)} = {show(total)}", "each": f"{show(total)} ÷ {n} = {show(each)}",
               "groups": f"{show(total)} ÷ {show(each)} = {n}"}
        steps = ["The bar is cut into equal groups; every group is the same size.",
                 "All the groups together make the total.", f"So {ops[who]}."]
        claims = [_claim("groups × each = total", groups * each == total)]
    else:  # fraction_of
        total = _num(p.get("total"), "total")
        num, den = _num(p.get("numerator"), "numerator"), _num(p.get("denominator"), "denominator")
        if None in (total, num, den) or den.denominator != 1 or num.denominator != 1 or not 2 <= den <= 12 or not 0 < num <= den:  # type: ignore[union-attr,operator]
            raise SceneError("total, numerator, denominator 2-12 (numerator ≤ denominator)")
        known(total, "total")
        if have and F(num, den) not in have and not (num in have and den in have):  # type: ignore[arg-type]
            raise SceneError(f"the fraction {_qt(num)}/{_qt(den)} is not in the step")
        n, m = int(den), int(num)  # type: ignore[arg-type]
        part = total / n  # type: ignore[operator]
        answer, who = part * m, f"{m}/{n} of {show(total)}"  # type: ignore[assignment]
        w = _W / n
        for j in range(n):
            d.poly(0, _rect(j * w, 0, (j + 1) * w, 1), fill="orange" if j < m else "none", op=0.35, color="orange")
            d.label(1, ((j + 0.5) * w, 0.5), show(part), fs=11 if n <= 6 else 9)
        d.add("path", 0, pts=[(0, -0.2), (0, -0.5), (_W, -0.5), (_W, -0.2)], color="text")
        d.label(0, (_W / 2, -1.0), f"whole: {show(total)}", fs=12)
        d.add("path", 2, pts=[(0, 1.2), (0, 1.5), (m * w, 1.5), (m * w, 1.2)], color="red")
        d.label(2, (m * w / 2, 2.0), f"{m}/{n} = {show(answer)}", fs=12, color="red")
        steps = [f"Cut the whole, {show(total)}, into {n} equal parts.",
                 f"Each part is {show(total)} ÷ {n} = {show(part)}.",
                 f"{m} parts make {m} × {show(part)} = {show(answer)}."]
        claims = [_claim("parts add to the whole", part * n == total)]
    d.see((0, -1.4), (_W, 2.8))
    params = {k: v for k, v in p.items() if k in ("kind", "parts", "total", "total_label", "items", "difference",
                                                  "groups", "each", "numerator", "denominator", "unit")}
    return _out(params, {**d.values(), "result": _qt(answer), "unknown": who}, steps, [], claims)


# --- Biology figures -------------------------------------------------------------------------------


def _blob(c, rx, ry, rot=0.0, n=28):
    a = math.radians(rot)
    return [(c[0] + rx * math.cos(t) * math.cos(a) - ry * math.sin(t) * math.sin(a),
             c[1] + rx * math.cos(t) * math.sin(a) + ry * math.sin(t) * math.cos(a))
            for t in (2 * math.pi * k / n for k in range(n))]


# Each figure: (min class, words naming it, draw function, {part: (point on figure, label point, anchor, fact)})
_FACT_CELL = {
    "cell wall": "The cell wall is a stiff outer layer. It gives a plant cell its shape and support.",
    "cell membrane": "The cell membrane is a thin layer around the cytoplasm. It lets some substances in and out.",
    "cytoplasm": "Cytoplasm is the jelly-like fluid that fills the cell. The other parts are in it.",
    "nucleus": "The nucleus controls what the cell does. It carries the genetic material.",
    "chloroplast": "Chloroplasts have chlorophyll and make food by photosynthesis. Only plant cells have them.",
    "mitochondria": "Mitochondria release energy from food. They are the powerhouse of the cell.",
}


def _plant_cell(d: Draw):
    d.poly(0, _rect(0, 0, 9, 5.6), fill="green", op=0.12, color="green", w=4)
    d.poly(0, _rect(0.25, 0.25, 8.75, 5.35), fill="none", color="#2e8b57", w=1.2)
    d.poly(0, _blob((4.9, 2.8), 2.3, 1.55), fill="blue", op=0.25, color="blue")
    d.add("circle", 0, c=(1.6, 4.1), r=0.7, fill="purple", op=0.35, color="purple")
    d.add("circle", 0, c=(1.75, 4.2), r=0.18, fill="purple", op=0.9)
    for cc in ((8.0, 4.6), (8.0, 1.0), (1.2, 1.0), (3.3, 0.7), (4.9, 4.95)):
        d.poly(0, _blob(cc, 0.42, 0.22, 20), fill="green", op=0.8, color="green")
    for cc in ((7.9, 2.8), (1.3, 2.4)):
        d.poly(0, _blob(cc, 0.38, 0.17, -30), fill="orange", op=0.8, color="orange")
    return {
        "cell wall": ((9, 5.0), (10.2, 5.4), "start"),
        "cell membrane": ((8.75, 3.8), (10.2, 4.3), "start"),
        "chloroplast": ((8.4, 4.6), (10.2, 3.2), "start"),
        "mitochondria": ((8.2, 2.8), (10.2, 2.1), "start"),
        "vacuole": ((6.5, 2.0), (10.2, 1.0), "start"),
        "nucleus": ((1.0, 4.4), (-1.2, 5.0), "end"),
        "cytoplasm": ((0.8, 3.0), (-1.2, 3.2), "end"),
    }


def _animal_cell(d: Draw):
    d.poly(0, _blob((4.2, 2.8), 4.0, 2.7, 8), fill="orange", op=0.12, color="orange", w=1.6)
    d.add("circle", 0, c=(4.3, 2.9), r=0.85, fill="purple", op=0.35, color="purple")
    d.add("circle", 0, c=(4.45, 3.0), r=0.2, fill="purple", op=0.9)
    for cc in ((2.0, 3.6), (6.6, 1.8), (5.9, 4.3)):
        d.poly(0, _blob(cc, 0.42, 0.18, 25), fill="orange", op=0.8, color="orange")
    for cc in ((2.4, 1.6), (6.9, 3.3)):
        d.add("circle", 0, c=cc, r=0.28, fill="blue", op=0.3, color="blue")
    return {
        "cell membrane": ((8.05, 3.6), (9.4, 4.6), "start"),
        "mitochondria": ((7.0, 1.8), (9.4, 1.6), "start"),
        "vacuole": ((7.15, 3.3), (9.4, 3.1), "start"),
        "nucleus": ((3.5, 3.1), (-0.9, 5.2), "end"),
        "cytoplasm": ((1.6, 2.2), (-0.9, 1.4), "end"),
    }


_FACT_FLOWER = {
    "sepal": "Sepals are green, leaf-like parts. They protect the flower when it is a bud.",
    "petal": "Petals are often brightly coloured. They attract insects that carry pollen.",
    "stamen": "The stamen is the male part of the flower. It has a filament and an anther.",
    "anther": "The anther makes pollen grains.",
    "filament": "The filament is the thin stalk that holds up the anther.",
    "pistil": "The pistil is the female part. It has the stigma, the style and the ovary.",
    "stigma": "The stigma is the sticky top of the pistil. Pollen lands on it.",
    "style": "The style is the tube that joins the stigma to the ovary.",
    "ovary": "The ovary holds the ovules. After fertilisation it grows into the fruit.",
    "ovule": "Ovules contain the egg cells. After fertilisation they become seeds.",
}


def _flower(d: Draw):
    d.seg(0, (0, -3.0), (0, 0.4), color="green", w=4)
    for sx in (-1, 1):
        d.poly(0, [(0, 0.3), (sx * 1.9, 0.9), (sx * 1.4, 0.2)], fill="green", op=0.6, color="green")
        d.poly(0, _blob((sx * 2.3, 2.6), 2.0, 0.8, 60 if sx > 0 else 120), fill="#e84393", op=0.25, color="#e84393")
    d.poly(0, _blob((0, 1.1), 0.62, 0.55), fill="green", op=0.35, color="green")
    for oy in (0.95, 1.3):
        for ox in (-0.2, 0.2):
            d.add("circle", 0, c=(ox, oy), r=0.09, fill="orange", op=0.9)
    d.seg(0, (0, 1.65), (0, 3.6), color="green", w=3)
    d.poly(0, _blob((0, 3.75), 0.32, 0.17), fill="green", op=0.8, color="green")
    for sx in (-1, 1):
        d.seg(0, (sx * 0.7, 0.7), (sx * 1.15, 3.1), color="orange", w=2)
        d.poly(0, _blob((sx * 1.18, 3.32), 0.2, 0.3), fill="orange", op=0.9, color="orange")
    return {
        "stigma": ((0.2, 3.85), (2.9, 4.9), "start"),
        "anther": ((1.3, 3.4), (3.6, 3.9), "start"),
        "filament": ((1.0, 2.4), (5.0, 2.6), "start"),
        "petal": ((3.4, 2.0), (5.0, 1.5), "start"),
        "sepal": ((1.5, 0.6), (3.6, 0.2), "start"),
        "style": ((-0.05, 2.7), (-2.9, 4.9), "end"),
        "ovary": ((-0.6, 1.1), (-3.6, 0.9), "end"),
        "ovule": ((-0.2, 0.95), (-3.6, -0.1), "end"),
        "stamen": ((-1.05, 2.6), (-5.0, 2.6), "end"),
        "pistil": ((0.0, 1.8), (-3.6, 3.7), "end"),
    }


def _heart(d: Draw):
    blue, red = "#3a6fd8", "#d63031"
    d.poly(0, _rect(0, 2.8, 4.4, 4.8), fill=blue, op=0.18, color=blue)
    d.poly(0, _rect(0, 0, 4.4, 2.6), fill=blue, op=0.25, color=blue)
    d.poly(0, _rect(4.8, 2.8, 9.2, 4.8), fill=red, op=0.18, color=red)
    d.poly(0, _rect(4.8, 0, 9.2, 2.6), fill=red, op=0.25, color=red, w=4)  # thickest wall
    d.label(0, (2.0, 3.8), "right atrium", fs=10)
    d.label(0, (2.0, 1.3), "right ventricle", fs=10)
    d.label(0, (7.0, 3.8), "left atrium", fs=10)
    d.label(0, (7.0, 1.3), "left ventricle", fs=10)
    d.poly(0, _rect(3.0, 6.6, 6.2, 7.6), fill="#e17055", op=0.18, color="#e17055")
    d.label(0, (4.6, 7.1), "lungs", fs=11)
    d.poly(0, _rect(1.5, -2.2, 7.7, -1.2), fill="muted", op=0.12, color="muted")
    d.label(0, (4.6, -1.7), "body", fs=11)
    d.add("path", 1, pts=[(1.5, -1.7), (-0.9, -1.7), (-0.9, 3.8), (0, 3.8)], color=blue, w=3, arrow=True)
    d.label(1, (-1.1, 1.3), "vena cava", fs=10, anchor="end", color=blue)
    d.add("arrow", 2, a=(1.0, 3.2), b=(1.0, 2.2), color=blue)
    d.add("path", 2, pts=[(3.9, 1.6), (3.9, 4.5), (3.9, 6.6)], color=blue, w=3, arrow=True)
    d.label(2, (3.7, 5.7), "pulmonary artery", fs=10, anchor="end", color=blue)
    d.add("path", 3, pts=[(5.3, 6.6), (5.3, 5.7), (5.3, 4.8)], color=red, w=3, arrow=True)
    d.label(3, (5.5, 5.7), "pulmonary veins", fs=10, anchor="start", color=red)
    d.add("arrow", 4, a=(8.6, 3.2), b=(8.6, 2.2), color=red)
    d.add("path", 4, pts=[(8.6, 1.3), (9.8, 1.3), (9.8, 5.2), (10.4, 5.2), (10.4, -1.7), (7.7, -1.7)], color=red, w=3, arrow=True)
    d.label(4, (10.6, 2.0), "aorta", fs=10, anchor="start", color=red)
    d.label(0, (4.6, -2.9), "drawn facing you: the heart's right side is on your left", fs=9, color="muted")
    d.see((-3.0, 0), (11.6, 0))
    return {}


def _digestive(d: Draw):
    tube = "#e17055"
    d.poly(0, _blob((0, 10.0), 0.8, 0.4), fill=tube, op=0.3, color=tube)
    d.seg(0, (0, 9.6), (0.3, 7.2), color=tube, w=6)
    d.poly(0, [(0.3, 7.2), (1.8, 7.0), (2.2, 6.0), (1.4, 5.2), (0.2, 5.4), (0.9, 5.9), (1.3, 6.4), (0.3, 6.8)], fill=tube, op=0.3, color=tube)
    d.poly(0, [(-2.8, 7.2), (0.0, 7.0), (-0.2, 6.0), (-2.4, 5.6)], fill="#a0522d", op=0.35, color="#a0522d")
    d.poly(0, _blob((1.0, 4.7), 0.9, 0.22, -10), fill="#fdcb6e", op=0.7, color="#e1a800")
    d.poly(0, [(-2.2, 1.6), (-2.2, 4.8), (2.4, 4.8), (2.4, 1.6)], fill="none", color="#b8860b", w=7, op=0.5)
    coil = [(0.6, 4.3)]
    for k in range(5):
        y = 4.0 - k * 0.45
        coil += [(-1.4 if k % 2 == 0 else 1.6, y), (-1.4 if k % 2 == 0 else 1.6, y - 0.25)]
    d.add("path", 0, pts=coil, color=tube, w=4)
    d.seg(0, (-2.2, 1.6), (-0.2, 0.9), color="#b8860b", w=6)
    d.seg(0, (-0.2, 0.9), (-0.2, 0.2), color="#b8860b", w=5)
    path = [(0, 10.0), (0.3, 7.2), (1.4, 6.3), (1.4, 5.3), (0.6, 4.3), (0, 3.0), (1.6, 2.0), (2.4, 3.0), (2.4, 4.8),
            (-2.2, 4.8), (-2.2, 1.6), (-0.2, 0.9), (-0.2, 0.2)]
    for i, (a, b) in enumerate(((0, 2), (1, 3), (2, 4), (4, 7), (7, 13))):
        d.add("path", i + 1, pts=path[a:b], color="red", w=2, arrow=True, until=i + 2)
    return {
        "mouth": ((0.8, 10.0), (3.2, 10.0), "start"),
        "oesophagus": ((0.15, 8.4), (3.2, 8.6), "start"),
        "stomach": ((2.1, 6.3), (3.4, 6.9), "start"),
        "pancreas": ((1.9, 4.75), (3.6, 5.4), "start"),
        "large intestine": ((2.4, 3.2), (3.6, 3.5), "start"),
        "small intestine": ((1.6, 2.2), (3.6, 1.9), "start"),
        "liver": ((-2.6, 6.6), (-3.6, 7.4), "end"),
        "rectum": ((-1.4, 1.3), (-3.6, 1.0), "end"),
        "anus": ((-0.2, 0.2), (-3.6, 0.0), "end"),
    }


def _neuron(d: Draw):
    d.add("circle", 0, c=(0, 0), r=1.0, fill="purple", op=0.2, color="purple")
    d.add("circle", 0, c=(0.05, 0.05), r=0.35, fill="purple", op=0.6)
    for a in (140, 170, 200, 230, 110, 250):
        tip = (2.2 * math.cos(math.radians(a)), 2.2 * math.sin(math.radians(a)))
        base = (0.95 * math.cos(math.radians(a)), 0.95 * math.sin(math.radians(a)))
        d.seg(0, base, tip, color="purple", w=2)
        for da in (-25, 25):
            d.seg(0, tip, (tip[0] + 0.6 * math.cos(math.radians(a + da)), tip[1] + 0.6 * math.sin(math.radians(a + da))), color="purple", w=1.2)
    d.seg(0, (1.0, 0), (8.5, 0), color="purple", w=3)
    for k in range(4):
        d.poly(0, _rect(2.0 + k * 1.6, -0.25, 3.2 + k * 1.6, 0.25), fill="#fdcb6e", op=0.6, color="#e1a800")
    for a in (-35, 0, 35):
        end = (8.5 + 0.9 * math.cos(math.radians(a)), 0.9 * math.sin(math.radians(a)))
        d.seg(0, (8.5, 0), end, color="purple", w=1.5)
        d.add("circle", 0, c=end, r=0.12, fill="purple", op=0.9)
    d.add("arrow", 1, a=(-3.6, 1.4), b=(-2.4, 0.9), color="red")
    d.add("arrow", 2, a=(-1.6, -1.6), b=(-0.4, -1.3), color="red")
    d.add("arrow", 3, a=(2.5, 0.9), b=(6.5, 0.9), color="red")
    d.add("arrow", 4, a=(8.9, 1.4), b=(10.0, 1.4), color="red")
    return {
        "dendrite": ((-1.9, 1.3), (-3.4, 2.6), "end"),
        "nucleus": ((0.05, -0.2), (-0.6, -2.6), "end"),
        "cell body": ((0.6, -0.8), (1.0, -2.6), "start"),
        "axon": ((5.0, -0.25), (5.0, -1.6), "middle"),
        "nerve ending": ((9.3, -0.5), (9.0, -1.6), "middle"),
    }


_SYN = {"oesophagus": ["oesophagus", "esophagus", "food pipe"], "mitochondria": ["mitochondria", "mitochondrion"],
        "chloroplast": ["chloroplast"], "pulmonary veins": ["pulmonary vein"], "vena cava": ["vena cava", "venae cavae"],
        "nerve ending": ["nerve ending", "axon ending", "axon terminal"], "cell body": ["cell body", "cyton"],
        "dendrite": ["dendrite"], "pistil": ["pistil", "carpel"], "ovule": ["ovule"], "petal": ["petal"],
        "sepal": ["sepal"], "stamen": ["stamen"], "vacuole": ["vacuole"]}

_FIGS = {
    # kind: (lowest class, words that name it, draw, facts, flow captions)
    "plant_cell": (8, ["plant cell", "cell"], _plant_cell, {**_FACT_CELL,
                   "vacuole": "A plant cell has one large vacuole. It stores water and keeps the cell firm."}, None),
    "animal_cell": (8, ["animal cell", "cell"], _animal_cell, {**_FACT_CELL,
                    "cell membrane": "The cell membrane is the outer layer of an animal cell. Animal cells have no cell wall.",
                    "vacuole": "Animal cells have only small vacuoles, or none at all."}, None),
    "flower": (6, ["flower"], _flower, _FACT_FLOWER, None),
    "heart": (7, ["heart", "atrium", "atria", "ventricle", "aorta", "vena cava"], _heart, {}, [
        "The heart has four chambers: two atria on top and two ventricles below.",
        "Blood low in oxygen comes from the body through the vena cava into the right atrium.",
        "It passes to the right ventricle, which pumps it through the pulmonary artery to the lungs.",
        "In the lungs it picks up oxygen and returns through the pulmonary veins to the left atrium.",
        "It passes to the left ventricle, which pumps it through the aorta to the whole body.",
    ]),
    "digestive_system": (7, ["digest", "alimentary canal", "food pipe", "oesophagus", "stomach", "intestine"], _digestive, {}, [
        "Food travels along one long tube, the alimentary canal, from mouth to anus.",
        "In the mouth teeth chew the food. Saliva starts to digest starch.",
        "The oesophagus, or food pipe, pushes the food down to the stomach.",
        "The stomach churns the food with acid and juices that begin digesting proteins.",
        "In the small intestine, digestion is completed with bile from the liver and pancreatic juice. Food is absorbed into blood.",
        "The large intestine absorbs water. Undigested waste leaves through the anus.",
    ]),
    "neuron": (9, ["neuron", "nerve cell"], _neuron, {}, [
        "A neuron, or nerve cell, carries messages as electrical impulses.",
        "Dendrites pick up the message from other cells.",
        "The impulse passes to the cell body, which has the nucleus.",
        "It travels along the long axon.",
        "At the nerve endings it is passed on to the next cell.",
    ]),
}


def _named(part: str, text: str) -> bool:
    for w in _SYN.get(part, [part]):
        if grounded_label(w, text):
            return True
    return False


def _bio_figure(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "").strip().lower().replace(" ", "_").replace("-", "_")
    if kind == "digestive":
        kind = "digestive_system"
    if kind not in _FIGS:
        raise SceneError("kind: " + " | ".join(_FIGS))
    lo, names, draw, facts, flow = _FIGS[kind]
    if c.cls is not None and c.cls < lo:
        raise SceneError(f"the {kind.replace('_', ' ')} figure is for Class {lo} and above")
    if not any(grounded_label(n, c.text) or n in c.text.lower() for n in names):
        raise SceneError(f"the step does not talk about the {kind.replace('_', ' ')}")
    d = Draw()
    spots = draw(d)
    named = [part for part in spots if _named(part, c.text)]
    if spots and not named:
        raise SceneError("the step names none of the labelled parts")
    if kind == "heart" and not any(grounded_label(w, c.text) for w in
                                   ("atrium", "atria", "ventricle", "aorta", "vena cava", "pulmonary", "chamber", "circulation")):
        # "the heart is a muscle" is not a lesson on its chambers and blood flow
        raise SceneError("the step does not talk about the heart's chambers or blood flow")
    order = sorted(named, key=lambda part: min((c.text.lower().find(w) for w in _SYN.get(part, [part])
                                                if c.text.lower().find(w) >= 0), default=10**6))[:5]
    for part, (at, lab, anchor) in spots.items():
        hi = part in order
        d.seg(0, at, (lab[0] + (0.15 if anchor == "start" else -0.15 if anchor == "end" else 0), lab[1] + (0.25 if anchor == "middle" else 0)),
              color="muted", w=1)
        # room for the words themselves, not only the leader's end
        wide = 0.14 * len(part)
        d.see((lab[0] + (wide if anchor == "start" else -wide if anchor == "end" else 0), lab[1]))
        if hi and not flow:  # flow figures animate the path; their named parts stay dark
            s = order.index(part) + 1
            d.label(0, lab, part, fs=11, color="text", anchor=anchor, until=s)
            d.add("circle", s, c=at, r=0.22, fill="red", op=0.85, until=s + 1)
            d.label(s, lab, part, fs=12, color="red", anchor=anchor, until=s + 1)
            d.label(s + 1, lab, part, fs=11, color="text", anchor=anchor)
        else:
            d.label(0, lab, part, fs=11 if hi else 10, color="text" if hi else "muted", anchor=anchor)
    if flow:
        steps = list(flow)
    else:
        name = kind.replace("_", " ")
        steps = [f"A labelled sketch of {'an' if name[0] in 'aeiou' else 'a'} {name}. Parts named in this step are in dark text."]
        steps += [facts[part] for part in order if part in facts]
    params = {"kind": kind}
    return _out(params, {**d.values(), "parts": order, "review": "schematic sketch: check against the textbook figure"},
                steps, [], [_claim("every highlighted part is named in the step", all(_named(x, c.text) for x in order)),
                            _claim("every caption is a fixed textbook fact", True)])



# --- Spherical mirrors without numbers -----------------------------------------------------------------
# Ray diagrams are drawn to scale with the mirror formula (fixed focus, object near then far) but show no
# numbers, so a step that only says "close" and "far" can have one. Rays meet the mirror at its pole
# line (the usual textbook drawing for a gently curved mirror).

_MF, _MH = 3.0, 1.2  # focal length and object height, in drawing units


def _mirror_arc(d: Draw, s: int, kind: str, x0: float = 0.0, half: float = 3.6, until=None):
    """Upright mirror at x = x0, objects on its left. Concave: edges bend towards the object."""
    r, k = 9.0, -1 if kind == "concave" else 1
    pts = [(x0 + k * (r - math.sqrt(r * r - y * y)), y) for y in (half * (i / 12 - 0.5) * 2 for i in range(13))]
    d.add("path", s, pts=pts, color="blue", w=4, until=until)
    for x, y in pts[1:-1:2]:  # hatching on the back (non-shiny) side
        d.seg(s, (x + 0.08, y), (x + 0.38, y - 0.25), color="muted", w=1, until=until)


def _ray(d, s, pts, until, dash=False, arrow=True):
    d.add("path", s, pts=pts, color="orange", w=1.8, arrow="mid" if arrow else None, dash=dash or None, until=until)


def _image_rays(d: Draw, kind: str, dist: float, s: int, until=None, h: float = _MH) -> tuple[float, float]:
    """Object at distance dist; returns (image x, image height). Two rays: parallel (→ through/from F)
    and to the pole (reflects at the same angle)."""
    f = _MF
    xo = -dist
    if kind == "concave":
        xi = dist * f / (f - dist)  # meets: h(1 + x/f) = h·x/dist
        hi = h * xi / dist
    else:
        xi = dist * f / (dist + f)  # as if from F behind: h(1 − x/f) = h·x/dist
        hi = h * xi / dist
    d.add("arrow", s, a=(xo, 0), b=(xo, h), color="green", w=3, until=until)
    d.label(s, (xo, h + 0.45), "object", fs=10, color="green", until=until)
    far = xo - 0.5  # reflected rays run back past the object
    if kind == "concave":
        f_line = lambda x: h * (1 + x / f)  # noqa: E731  through (0, h) and F (−f, 0)
    else:
        f_line = lambda x: h * (1 - x / f)  # noqa: E731  as if from F (f, 0) behind the mirror
    pole_line = lambda x: h * x / dist  # noqa: E731
    _ray(d, s, [(xo, h), (0, h)], until)
    _ray(d, s, [(xo, h), (0, 0)], until)
    def stop(line, x_end: float, lim: float = 3.0) -> tuple[float, float]:
        """End of a reflected ray: at x_end, or sooner where it would leave the picture's band."""
        y0, y1 = line(0.0), line(x_end)
        if abs(y1) > lim:  # lines are straight: find where |y| reaches lim
            target = lim if y1 > 0 else -lim
            x_end = x_end * (target - y0) / (y1 - y0)
        return x_end, line(x_end)

    end = xi - 1.5 if xi < 0 else far  # real: just past where they cross; virtual: back past the object
    _ray(d, s + 1, [(0, h), stop(f_line, end)], until)
    _ray(d, s + 1, [(0, 0), stop(pole_line, end)], until)
    if xi >= 0:  # virtual: they spread out; traced back (dashed) they meet behind the mirror
        _ray(d, s + 1, [(0, h), (xi, hi)], until, dash=True, arrow=False)
        _ray(d, s + 1, [(0, 0), (xi, hi)], until, dash=True, arrow=False)
    d.add("arrow", s + 1, a=(xi, 0), b=(xi, hi), color="red", w=3, dash=(xi > 0) or None, until=until)
    if xi > 0:  # behind the mirror: label beside the arrow, clear of the rays
        d.label(s + 1, (xi + 0.25, max(hi, 0.4) + 0.35), "image", fs=10, color="red", anchor="start", until=until)
        d.see((xi + 0.3 + 0.14 * 5, 0))
    else:
        d.label(s + 1, (xi, hi - 0.45), "image", fs=10, color="red", until=until)
    return xi, hi


def _mirror_image(p: dict, c: SceneCtx) -> dict:
    mirror = str(p.get("mirror") or p.get("kind") or "").strip().lower()
    show = str(p.get("show") or "shape").strip().lower()
    if mirror not in {"concave", "convex", "both"}:
        raise SceneError("mirror: concave | convex | both")
    if show not in {"shape", "images"}:
        raise SceneError("show: shape | images")
    t = c.text.lower()
    for k in (("concave", "convex") if mirror == "both" else (mirror,)):
        if not re.search(rf"\b{k}\b", t):
            raise SceneError(f"the step does not say {k}")
    d = Draw()
    if show == "shape":
        kinds = ["concave", "convex"] if mirror == "both" else [mirror]
        steps = ["A spherical mirror is a part of a hollow sphere."]
        rr = 3.2
        for i, k in enumerate(kinds):
            x = i * 11.0  # the mirror's middle (its pole)
            cx = x - rr if k == "concave" else x + rr
            d.add("circle", 0, c=(cx, 0), r=rr, fill="none", color="muted", w=1, dash=True)
            a0 = 0 if k == "concave" else 180
            arc = [(cx + rr * math.cos(math.radians(a0 + a)), rr * math.sin(math.radians(a0 + a))) for a in range(-45, 46, 5)]
            d.add("path", 0, pts=arc, color="blue", w=4)
            for (px, py) in arc[1:-1:2]:  # hatching on the back: away from the sphere's centre for concave, towards it for convex
                ux, uy = (px - cx) / rr, py / rr
                sgn = 1 if k == "concave" else -1
                d.seg(0, (px + sgn * 0.08 * ux, py + sgn * 0.08 * uy), (px + sgn * 0.38 * ux, py + sgn * 0.38 * uy), color="muted", w=1)
            d.label(0, (cx, -rr - 0.6), k, fs=12, color="text")
            side = "inside" if k == "concave" else "outside"
            text = f"shiny side ({side})"
            if k == "concave":  # label above the sphere, arrow down to the inner face
                d.label(1 + i, (cx, rr + 1.0), text, fs=10, color="blue", anchor="middle")
                inner = (cx + rr * math.cos(math.radians(30)) - 0.25, rr * math.sin(math.radians(30)))
                d.add("arrow", 1 + i, a=(cx + 0.6, rr + 0.6), b=inner, color="blue")
            else:  # label in front, arrow to the outer face
                d.label(1 + i, (x - 1.6, 0), text, fs=10, color="blue", anchor="end")
                d.add("arrow", 1 + i, a=(x - 1.5, 0), b=(x - 0.2, 0), color="blue")
                d.see((x - 1.6 - 0.14 * len(text), 0))
            steps.append("Concave: the shiny surface is on the inside of the curve, like the inside of a spoon or a bowl."
                         if k == "concave" else "Convex: the shiny surface is on the outside of the curve, like the back of a spoon.")
        steps.append("The lined side is the back, with the coating. Light reflects from the shiny side." if len(kinds) == 1
                     else "Seen from the shiny side, a concave mirror dips in the middle and a convex mirror bulges out.")
        return _out({"mirror": mirror, "show": show}, {**d.values(), "review": "schematic sketch"}, steps, [],
                    [_claim("named mirrors are in the step", True)])
    if not re.search(r"\bimages?\b", t):
        raise SceneError("the step does not talk about the image")
    kinds = ["concave", "convex"] if mirror == "both" else [mirror]
    found = {}
    for i, k in enumerate(kinds):
        sub = Draw()
        sub.seg(0, (-10.0, 0), (6.0, 0), color="muted", w=1)  # principal axis
        _mirror_arc(sub, 0, k)
        fx = -_MF if k == "concave" else _MF
        sub.pt(0, (fx, 0))
        sub.label(0, (fx, -0.5), "F", fs=11)
        if len(kinds) > 1:
            sub.label(0, (-10.0, 3.0), k, fs=12, color="text", anchor="start")
        near, far_d, oh = (1.8, 9.0, _MH) if k == "concave" else (3.0, 10.0, 1.6)
        x1, h1 = _image_rays(sub, k, near, 1, until=3, h=oh)
        x2, h2 = _image_rays(sub, k, far_d, 3, h=oh)
        sub.see((-10.6, 3.4), (6.0, -1.6))
        dy = -9.0 * i  # second mirror below the first
        for it in sub.items:
            for key in ("a", "b", "c", "at"):
                if key in it:
                    it[key] = [it[key][0], round(it[key][1] + dy, 3)]
            if "pts" in it:
                it["pts"] = [[q[0], round(q[1] + dy, 3)] for q in it["pts"]]
        d.items += sub.items
        d.see(*[(x, y + dy) for x, y in sub._extent])
        if k == "concave":
            ok = x1 > 0 and h1 > _MH and x2 < 0 and -_MH < h2 < 0
        else:
            ok = 0 < x1 < _MF and 0 < x2 < _MF and 0 < h2 < h1 < oh
        found[k] = ([round(x1, 3), round(h1, 3)], [round(x2, 3), round(h2, 3)], ok)
    if mirror == "concave":
        steps = ["This is a concave mirror. F is its focus.",
                 "Put the object close to the mirror, nearer than F. Follow two rays from its top.",
                 "The reflected rays spread out. Traced back, they meet behind the mirror: the image is upright and bigger.",
                 "Now move the object far from the mirror.",
                 "The rays now meet in front of the mirror: the image is upside down and smaller."]
    elif mirror == "convex":
        steps = ["This is a convex mirror. Its focus F is behind it.",
                 "Put the object close to the mirror. Follow two rays from its top.",
                 "The reflected rays spread out. Traced back, they meet behind the mirror: the image is upright and smaller.",
                 "Now move the object far from the mirror.",
                 "The image is still upright and smaller, and a little smaller than before."]
    else:
        steps = ["Top: a concave mirror. Bottom: a convex mirror. F marks each focus.",
                 "Put an object close to each mirror. Follow two rays from its top.",
                 "Concave: the image is behind the mirror, upright and bigger. Convex: upright and smaller.",
                 "Now move each object far from its mirror.",
                 "Concave: the image is now in front, upside down and smaller. Convex: still upright and smaller."]
    first = found[kinds[0]]
    values = {**d.values(), "near": first[0], "far": first[1]}
    if len(kinds) > 1:
        values["convexNear"], values["convexFar"] = found["convex"][0], found["convex"][1]
    return _out({"mirror": mirror, "show": show}, values, steps, [],
                [_claim("images follow the mirror formula and match the captions", all(v[2] for v in found.values()))])


R = register
R("bar_model", _bar_model, 1, 8, needs_text=True, title="Bar model for a word problem",
  guide="{kind: part_whole {parts:[{label, value|'?'}], total|'?', total_label} | compare {items:[bigger {label, value|'?'}, "
        "smaller {...}], difference|'?'} | equal_groups {groups, each, total: one '?'} | fraction_of {total, numerator, "
        "denominator}, unit}: exactly one '?', labels are words from the step")
R("bio_figure", _bio_figure, 6, 10, needs_text=True, subject="science", title="Labelled diagram",
  guide="{kind: plant_cell|animal_cell (8+)|flower (6+)|heart (7+)|digestive_system (7+)|neuron (9+)}: schematic, "
        "highlights the parts the step names; heart, digestion and neuron animate the flow")
R("mirror_image", _mirror_image, 7, 10, needs_text=True, subject="science", title="Spherical mirrors",
  guide="{mirror: concave|convex|both, show: shape|images}: no numbers needed. shape = side view, shiny side, part of a "
        "sphere; images = ray diagram with the object near then far (both: concave above convex). Use it when the step "
        "has no focal length or distances; with numbers use lens_sim")
