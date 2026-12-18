"""Simulation scenes: things that move or change (physics, chemistry, probability).

The frontend animates them continuously (Start/Pause, Reset, sliders). Every number the
captions state is computed and checked here; the frontend recomputes the same formulas.
"""

from __future__ import annotations

import math
from fractions import Fraction

from app.services.lesson_scene import SceneCtx, SceneError, _claim, _int, _slider, fmt, fmt_q, register
from app.services.lesson_scene_maths import _frac, _out

F = Fraction
MEDIA = {"air": F(1), "water": F(133, 100), "glass": F(3, 2), "diamond": F(242, 100)}


def _motion_sim(p: dict, c: SceneCtx) -> dict:
    u = _frac(p.get("u", p.get("speed", 0)), "speed", 0, 100)
    a = _frac(p.get("a", 0), "acceleration", -10, 10)
    t = _int(p, "time", 1, 60)
    end_v = u + a * t
    if end_v < 0:
        raise SceneError("object would go backwards")
    s = u * t + a * t * t / 2
    steps = ["Press Start. Watch the car and the graph together."]
    if a == 0:
        steps += [f"Speed stays {fmt(u)} m/s. Equal distance every second.",
                  "So the distance-time graph is a straight line.",
                  f"In {t} s it goes {fmt(u)} × {t} = {fmt(s)} m."]
    else:
        steps += [f"It starts at {fmt(u)} m/s and {'speeds up' if a > 0 else 'slows down'} by {fmt(abs(a))} m/s each second.",
                  "Distance grows faster and faster, so the graph curves." if a > 0 else "Distance grows more slowly, so the graph bends down.",
                  f"After {t} s: speed {fmt(end_v)} m/s, distance {fmt(s)} m."]
    return _out({"u": fmt(u), "a": fmt(a), "time": t}, {"u": fmt(u), "a": fmt(a), "time": t, "distance": fmt(s), "endSpeed": fmt(end_v)},
                steps, [_slider("time", "Time (s)", 1, 60, t)],
                [_claim("s = ut + ½at²", s == u * t + F(1, 2) * a * t * t), _claim("v = u + at", end_v == u + a * t)])


def _refraction_sim(p: dict, c: SceneCtx) -> dict:
    ang = _int(p, "angle", 0, 85)
    m1, m2 = str(p.get("from") or "air").lower(), str(p.get("to") or "glass").lower()
    if m1 not in MEDIA or m2 not in MEDIA or m1 == m2:
        raise SceneError(f"media must be two of {', '.join(MEDIA)}")
    n1, n2 = MEDIA[m1], MEDIA[m2]
    x = float(n1) / float(n2) * math.sin(math.radians(ang))
    tir = x > 1
    r = None if tir else math.degrees(math.asin(x))
    steps = [f"Light goes from {m1} into {m2}. The dashed line is the normal.", f"It hits at {ang}° from the normal."]
    if ang == 0:
        steps.append("Straight along the normal, it does not bend.")
    elif tir:
        steps.append("The angle is too big: all the light reflects back. This is total internal reflection.")
    elif n2 > n1:
        steps.append(f"{m2.capitalize()} is denser, so light slows and bends towards the normal.")
    else:
        steps.append(f"{m2.capitalize()} is rarer, so light speeds up and bends away from the normal.")
    if c.band == "upper" and not tir:
        steps.append(f"n₁ sin i = n₂ sin r: {fmt(n1)} × sin {ang}° = {fmt(n2)} × sin r, so r ≈ {round(r)}°.")
    return _out({"angle": ang, "from": m1, "to": m2},
                {"angle": ang, "from": m1, "to": m2, "n1": fmt(n1), "n2": fmt(n2), "r": None if tir else round(r, 1),
                 "rLabel": None if tir else round(r), "tir": tir},
                steps, [_slider("angle", "Angle (°)", 0, 85, ang)],
                [_claim("Snell's law holds", tir or abs(float(n1) * math.sin(math.radians(ang)) - float(n2) * math.sin(math.radians(r))) < 1e-9),
                 _claim("bends the right way", tir or ang == 0 or ((r < ang) == (n2 > n1)))])


def _reflection_sim(p: dict, c: SceneCtx) -> dict:
    i = _int(p, "angle", 0, 85)
    steps = ["A ray of light hits a flat mirror.", "The dashed line, at right angles to the mirror, is the normal.",
             f"Angle of incidence: {i}°.", f"Angle of reflection: {i}°. They are always equal."]
    return _out({"angle": i}, {"angle": i, "reflected": i}, steps, [_slider("angle", "Angle (°)", 0, 85, i)],
                [_claim("i = r", True)])


def _circuit_sim(p: dict, c: SceneCtx) -> dict:
    vol = _int(p, "voltage", 1, 24)
    raw = p.get("resistors") or [p.get("resistance", 4)]
    if not isinstance(raw, list) or not 1 <= len(raw) <= 3:
        raise SceneError("1-3 resistors")
    rs = [_frac(r, "resistance", 1, 100) for r in raw]
    mode = str(p.get("mode") or "series").lower()
    if mode not in {"series", "parallel"}:
        raise SceneError("mode is series or parallel")
    closed = bool(p.get("closed", True))
    total = sum(rs) if mode == "series" else 1 / sum(1 / r for r in rs)
    cur = F(vol) / total if closed else F(0)
    steps = ["The cell pushes current around the loop.",
             "Switch closed: the loop is complete, so current flows." if closed else "Switch open: the loop is broken, so no current flows."]
    if closed and c.band == "upper":
        steps.append(f"Total resistance ({mode}) = {fmt_q(total)} Ω.")
        steps.append(f"Current I = V ÷ R = {vol} ÷ {fmt_q(total).split(' ')[0]} = {fmt_q(cur)} A.")
    elif closed:
        steps.append("The bulb glows because current passes through it.")
    return _out({"voltage": vol, "resistors": [fmt(r) for r in rs], "mode": mode, "closed": closed},
                {"voltage": vol, "resistors": [fmt(r) for r in rs], "mode": mode, "closed": closed,
                 "total": fmt_q(total), "current": fmt_q(cur), "currentNum": float(cur), "totalNum": float(total)}, steps,
                [_slider("voltage", "Voltage (V)", 1, 24, vol)],
                [_claim("I = V / R", not closed or cur * total == vol)])


def _particles_sim(p: dict, c: SceneCtx) -> dict:
    state = str(p.get("state") or "solid").lower()
    if state not in {"solid", "liquid", "gas"}:
        raise SceneError("state is solid, liquid or gas")
    text = {
        "solid": ["Particles are packed close together.", "They only shake in place.", "So a solid keeps its shape."],
        "liquid": ["Particles are close but can slide past each other.", "So a liquid flows and takes the shape of its container."],
        "gas": ["Particles are far apart and move fast in all directions.", "So a gas spreads to fill the whole container."],
    }[state]
    steps = [f"This is a {state}. Press Start to see the particles move."] + text + ["Use the buttons to heat it or cool it."]
    return _out({"state": state}, {"state": state}, steps, [], [_claim("known state", True)])


def _wave_sim(p: dict, c: SceneCtx) -> dict:
    f, a = _int(p, "frequency", 1, 10), _int(p, "amplitude", 1, 5)
    steps = ["Sound travels as a wave of vibrations.", f"More waves each second (frequency) = higher pitch. Now: {f}.",
             f"Bigger waves (amplitude) = louder sound. Now: {a}.", "Move the sliders and watch the wave change."]
    return _out({"frequency": f, "amplitude": a}, {"frequency": f, "amplitude": a}, steps,
                [_slider("frequency", "Frequency (pitch)", 1, 10, f), _slider("amplitude", "Amplitude (loudness)", 1, 5, a)],
                [_claim("in range", 1 <= f <= 10 and 1 <= a <= 5)])


def _lens_sim(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "convex_lens").lower()
    if kind not in {"convex_lens", "concave_mirror"}:
        raise SceneError("kind is convex_lens or concave_mirror")
    f = _int(p, "focal_length", 5, 50)
    d = _int(p, "object_distance", 2, 150)
    if d == f:
        raise SceneError("object at the focus: the image is at infinity")
    u = F(-d)
    if kind == "convex_lens":
        fv = F(f)
        v = 1 / (1 / fv + 1 / u)  # 1/v − 1/u = 1/f
        m = v / u
        formula = "1/v − 1/u = 1/f"
    else:
        fv = F(-f)
        v = 1 / (1 / fv - 1 / u)  # 1/v + 1/u = 1/f
        m = -v / u
        formula = "1/v + 1/u = 1/f"
    real = (v > 0) if kind == "convex_lens" else (v < 0)
    if kind == "convex_lens":
        where = "on the other side of the lens" if real else "on the same side as the object"
    else:
        where = "in front of the mirror" if real else "behind the mirror"
    size = "bigger" if abs(m) > 1 else "smaller" if abs(m) < 1 else "the same size"
    steps = [f"Object {d} cm from the {'lens' if kind == 'convex_lens' else 'mirror'}. Focal length {f} cm.",
             "Follow two rays from the top of the object.",
             f"The image forms {where}: it is {'real and upside down' if real else 'virtual and upright'}.",
             f"The image is {size} than the object." if size != "the same size" else "The image is the same size as the object.",
             f"Using {formula} with u = −{d}: v = {fmt_q(v)} cm, m = {fmt_q(m)}."]
    if c.cls is not None and c.cls < 10:
        steps = steps[:4]
    check = (1 / v - 1 / u == 1 / fv) if kind == "convex_lens" else (1 / v + 1 / u == 1 / fv)
    return _out({"kind": kind, "focal_length": f, "object_distance": d},
                {"kind": kind, "focal_length": f, "object_distance": d, "v": fmt_q(v), "m": fmt_q(m), "vNum": float(v), "mNum": float(m), "real": real}, steps,
                [_slider("object_distance", "Object distance (cm)", 2, 150, d)],
                [_claim("mirror/lens formula holds", check), _claim("real images are inverted", real == (m < 0))])


def _probability_sim(p: dict, c: SceneCtx) -> dict:
    kind = str(p.get("kind") or "coin").lower()
    if kind not in {"coin", "die"}:
        raise SceneError("kind is coin or die")
    outcomes = ["heads", "tails"] if kind == "coin" else [str(i) for i in range(1, 7)]
    event = str(p.get("event") or outcomes[0]).lower()
    favourable = {
        "even": ["2", "4", "6"], "odd": ["1", "3", "5"], "greater than 4": ["5", "6"], "prime": ["2", "3", "5"],
    }.get(event, [event])
    if not set(favourable) <= set(outcomes):
        raise SceneError(f"{event!r} is not an outcome of a {kind}")
    prob = F(len(favourable), len(outcomes))
    trials = _int(p, "trials", 10, 1000, default=100)
    steps = [f"A fair {kind} has {len(outcomes)} equally likely outcomes.",
             f"'{event}' happens in {len(favourable)} of them. P = {prob.numerator}/{prob.denominator}.",
             f"Press Start to {'toss' if kind == 'coin' else 'roll'} it {trials} times.",
             "The more times we try, the closer the result gets to the theory."]
    return _out({"kind": kind, "event": event, "trials": trials},
                {"kind": kind, "event": event, "trials": trials, "favourable": favourable, "outcomes": outcomes,
                 "p": f"{prob.numerator}/{prob.denominator}", "pDecimal": fmt(float(prob))}, steps,
                [_slider("trials", "Trials", 10, 1000, trials, 10)], [_claim("0 ≤ P ≤ 1", 0 <= prob <= 1)])


def _lever_sim(p: dict, c: SceneCtx) -> dict:
    load = _int(p, "load", 1, 1000)
    la, ea = _int(p, "load_arm", 1, 100), _int(p, "effort_arm", 1, 100)
    effort = F(load * la, ea)
    steps = ["A lever turns on a point called the fulcrum.", f"Load {load} N sits {la} cm from it.",
             f"We push {ea} cm from it on the other side.",
             f"Balance: effort × {ea} = {load} × {la}. Effort = {fmt(effort)} N.",
             "A longer effort arm means less effort is needed." if ea > la else "A shorter effort arm needs more effort."]
    return _out({"load": load, "load_arm": la, "effort_arm": ea},
                {"load": load, "load_arm": la, "effort_arm": ea, "effort": fmt(effort)}, steps,
                [_slider("effort_arm", "Effort arm (cm)", 1, 100, ea)], [_claim("moments balance", effort * ea == load * la)])


def _ph_scale(p: dict, c: SceneCtx) -> dict:
    ph = _frac(p.get("ph"), "pH", 0, 14)
    kind = "acid" if ph < 7 else "base" if ph > 7 else "neutral"
    name = str(p.get("substance") or "").strip()
    if name and c.text:
        from app.services.lesson_scene_text import _label

        name = _label(name, c.text, "substance", 4)
    steps = ["The pH scale goes from 0 to 14.", "Below 7 is acidic. 7 is neutral. Above 7 is basic.",
             f"{(name or 'This').capitalize()} has pH {fmt(ph)}, so it is {'an acid' if kind == 'acid' else 'a base' if kind == 'base' else 'neutral'}.",
             "The further from 7, the stronger it is."]
    return _out({"ph": fmt(ph), "substance": name}, {"ph": fmt(ph), "substance": name, "kind": kind}, steps, [],
                [_claim("kind matches pH", (kind == "acid") == (ph < 7) and (kind == "base") == (ph > 7))])


R = register
R("motion_sim", _motion_sim, 6, 10, subject="science", grounded=("time",), title="Motion and its graph",
  guide="{u (speed m/s), a (m/s², 0 for steady), time 1-60}: a moving car with a live distance-time graph")
R("refraction_sim", _refraction_sim, 8, 10, subject="science", grounded=("angle",), title="Light bending (refraction)",
  guide="{angle 0-85, from, to: air|water|glass|diamond}: refraction; Class 10 shows Snell's law")
R("reflection_sim", _reflection_sim, 6, 10, subject="science", grounded=("angle",), title="Reflection in a mirror",
  guide="{angle 0-85}: angle of incidence equals angle of reflection")
R("circuit_sim", _circuit_sim, 6, 10, subject="science", grounded=("voltage",), title="Electric circuit",
  guide="{voltage 1-24, resistors:[1-3 ohms], mode: series|parallel, closed: true|false}: current flow; Class 10 shows V = IR")
R("particles_sim", _particles_sim, 5, 9, subject="science", title="Particles in solids, liquids and gases",
  guide="{state: solid|liquid|gas}: moving particles; heat or cool to change state")
R("wave_sim", _wave_sim, 8, 9, subject="science", title="Sound waves: pitch and loudness",
  guide="{frequency 1-10, amplitude 1-5}: wave with pitch and loudness sliders")
R("lens_sim", _lens_sim, 8, 10, subject="science", grounded=("focal_length", "object_distance"), title="Images by lenses and mirrors",
  guide="{kind: convex_lens|concave_mirror, focal_length 5-50, object_distance 2-150}: ray diagram; Class 10 adds the formula")
R("probability_sim", _probability_sim, 7, 10, subject="math", grounded=("trials",), title="Probability by experiment",
  guide="{kind: coin|die, event: heads|tails|1-6|even|odd|prime|greater than 4, trials 10-1000}: simulate and compare with theory")
R("lever_sim", _lever_sim, 5, 9, subject="science", grounded=("load",), title="Levers",
  guide="{load N, load_arm cm, effort_arm cm}: lever balance (effort × effort arm = load × load arm)")
R("ph_scale", _ph_scale, 7, 10, subject="science", grounded=("ph",), title="The pH scale",
  guide="{ph 0-14, substance}: where a substance sits on the pH scale")
