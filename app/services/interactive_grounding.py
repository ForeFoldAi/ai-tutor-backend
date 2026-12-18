"""Ground interactive panels on the final LLM answer (pass-2 + affinity gate).

ponytail: one module for math+science finalize — no second framework.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any, Literal

logger = logging.getLogger(__name__)

AFFINITY_THRESHOLD = 40

_SECTION_RE = re.compile(
    r"(?:\*\*)?(?:Final Answer|Solution|The Formula|Given Information|Concept Behind It)"
    r"(?:\*\*)?\s*\n([\s\S]*?)(?=\n(?:\*\*)?(?:To Find|Quick Check|Key Takeaway|Practice Question|Final Answer|Solution|\Z))",
    re.I,
)
_NUM_RE = re.compile(
    r"(?<![A-Za-z_])(\d+(?:\.\d+)?)(?:\s*(?:cm(?:\s*[²³23])?|m(?:\s*[²2])?|N(?:/cm[²2])?|Pa|°|degrees?))?",
    re.I,
)
_POWER_RE = re.compile(
    r"\b(to\s+the\s+power|exponent|exponents?|powers?\s+of|multipl(?:y|ied)\s+by\s+itself)\b|"
    r"\b\d+\s*\^\s*\d+\b|\b\d+[²³]\b",
    re.I,
)
_QUADRATIC_RE = re.compile(r"\b(quadratic|parabola|discriminant|ax\s*\^?\s*2|x\s*[²2])\b", re.I)
_OPEN_BOX_RE = re.compile(
    r"\b(open\s+box|cut\s+from\s+(?:its\s+)?(?:four\s+)?corners?|folded?\s+upwards?|"
    r"squares?\s+of\s+side|sheet\s+of\s+paper.*cut)\b",
    re.I,
)
_PRESSURE_RE = re.compile(
    r"\b(pressure|N\s*/\s*cm|force\s+and\s+area|P\s*=\s*F\s*/\s*A|exerted\s+by\s+the\s+block)\b",
    re.I,
)
_DISEASE_RE = re.compile(
    r"\b(transmission|germs?\b|pathogen|"
    r"spread\s+(?:of\s+)?(?:disease|infection|illness|germs?)|"
    r"how\s+(?:do\s+)?(?:germs|diseases?)\s+spread|airborne|vector-borne|contagious)\b",
    re.I,
)
_HEALTH_HABITS_RE = re.compile(
    r"\b(stay\s+healthy|keep\s+\w+\s+healthy|nutritious|nutrition|balanced\s+diet|"
    r"healthy\s+(?:food|habit|lifestyle)|clean\s+water|exercise|"
    r"body\s+need)\b",
    re.I,
)
_SKIP_ANSWER_RE = re.compile(r"^\s*(hi|hello|hey|thanks|ok|okay|yes|no)\b", re.I)

SubjectKind = Literal["math", "science"]

_SCI_SHORT_MAP = {
    "photosynthesis": "plant-anatomy-lab",
    "respiration": "human-body-system-3d",
    "force-motion": "motion-grapher",
    "magnetism": "magnet-field-visualizer",
    "electricity": "circuit-builder",
    "acids-bases": "acid-base-indicator-lab",
    "chemical-reaction": "reaction-simulator",
    "states-of-matter": "states-of-matter-lab",
    "water-cycle": "water-cycle-animator",
    "sound": "sound-wave-lab",
    "solar-system": "solar-system-3d",
    "disease": "disease-transmission-simulator",
    "light-reflection": "light-optics-bench",
    "refraction": "light-optics-bench",
    "heat-transfer": "energy-transformation-lab",
    "digestion": "human-body-system-3d",
    "blood-circulation": "human-body-system-3d",
    "human-organs": "human-body-system-3d",
}


def match_text(answer: str, query: str = "") -> str:
    """Prefer clean answer; append query when answer is thin."""
    a = (answer or "").strip()
    q = (query or "").strip()
    if len(a) >= 80:
        return f"{a}\n{q}".strip() if q and q.lower() not in a.lower() else a
    return f"{a} {q}".strip()


def extract_answer_numbers(answer: str) -> list[float]:
    """Quantities from Solution/Final Answer first, else whole answer.

    Labels are not quantities: "Class 8", "Chapter 3", "Fig. 2.7", "page 34", "step 1",
    list markers and years are skipped.
    """
    text = answer or ""
    chunks: list[str] = []
    for m in _SECTION_RE.finditer(text):
        chunks.append(m.group(1))
    blob = "\n".join(chunks) if chunks else text
    out: list[float] = []
    seen: set[float] = set()
    for q in extract_quantities(blob):
        if q.value in seen:
            continue
        seen.add(q.value)
        out.append(q.value)
    return out


# ---------------------------------------------------------------------------
# Quantities with units — slider seeding
# ---------------------------------------------------------------------------

_LABEL_BEFORE_NUM_RE = re.compile(
    r"(?:\b(?:class|chapter|ch|fig(?:ure)?s?|page|pg|pp?|step|activity|section|unit|exercise|"
    r"ex|question|q|example|table|no|number|part|lesson|grade|std|standard|level|option|"
    r"point|rank|version|appendix)\.?\s*[-:#]?\s*|#\s*)$",
    re.I,
)
_LIST_MARKER_RE = re.compile(r"(?:^|\n)\s*$")
_QTY_RE = re.compile(
    r"(?<![A-Za-z_\d.])(?P<cur>₹\s*)?(?P<num>-?\d+(?:,\d{3})*(?:\.\d+)?)"
    r"(?P<unit>\s*(?:"
    r"N\s*/\s*(?:cm|m)\s*[²2]|Pa\b|pascals?\b|"
    r"(?:cm|mm|km|m)\s*[²³23](?![\d])|sq\.?\s*(?:cm|m)\b|cubic\s+(?:cm|m)\b|"
    r"m\s*/\s*s(?:\s*[²2])?|km\s*/\s*h|"
    r"newtons?\b|N\b|kg\b|grams?\b|g\b|"
    r"km\b|cm\b|mm\b|m\b|metres?\b|meters?\b|"
    r"°\s*C\b|degrees?\s+celsius|°|degrees?\b|"
    r"volts?\b|V\b|ohms?\b|Ω|amperes?\b|amps?\b|A\b|"
    r"seconds?\b|secs?\b|s\b|minutes?\b|min\b|hours?\b|h\b|Hz\b|"
    r"%|percent\b|rupees?\b|rs\.?"
    r"))?",
    re.I,
)

# unit text → (kind, factor to the kind's base unit)
_UNIT_TABLE: list[tuple[re.Pattern[str], str, float]] = [
    (re.compile(r"^N\s*/\s*cm\s*[²2]$", re.I), "pressure_ncm2", 1.0),
    (re.compile(r"^(?:N\s*/\s*m\s*[²2]|Pa|pascals?)$", re.I), "pressure_pa", 1.0),
    (re.compile(r"^(?:cm\s*[²2]|sq\.?\s*cm)$", re.I), "area", 1.0),
    (re.compile(r"^(?:m\s*[²2]|sq\.?\s*m)$", re.I), "area", 10000.0),
    (re.compile(r"^mm\s*[²2]$", re.I), "area", 0.01),
    (re.compile(r"^(?:cm\s*[³3]|cubic\s+cm)$", re.I), "volume", 1.0),
    (re.compile(r"^(?:m\s*[³3]|cubic\s+m)$", re.I), "volume", 1e6),
    (re.compile(r"^m\s*/\s*s\s*[²2]$", re.I), "acceleration", 1.0),
    (re.compile(r"^m\s*/\s*s$", re.I), "speed", 1.0),
    (re.compile(r"^km\s*/\s*h$", re.I), "speed", 1 / 3.6),
    (re.compile(r"^(?:N|newtons?)$", re.I), "force", 1.0),
    (re.compile(r"^kg$", re.I), "mass", 1.0),
    (re.compile(r"^(?:g|grams?)$", re.I), "mass", 0.001),
    (re.compile(r"^cm$", re.I), "length", 1.0),
    (re.compile(r"^mm$", re.I), "length", 0.1),
    (re.compile(r"^(?:m|metres?|meters?)$", re.I), "length", 100.0),
    (re.compile(r"^km$", re.I), "length", 100000.0),
    (re.compile(r"^(?:°\s*C|degrees?\s+celsius)$", re.I), "temperature", 1.0),
    (re.compile(r"^(?:°|degrees?)$", re.I), "angle", 1.0),
    (re.compile(r"^(?:V|volts?)$", re.I), "voltage", 1.0),
    (re.compile(r"^(?:Ω|ohms?)$", re.I), "resistance", 1.0),
    (re.compile(r"^(?:A|amperes?|amps?)$", re.I), "current", 1.0),
    (re.compile(r"^(?:s|secs?|seconds?)$", re.I), "time", 1.0),
    (re.compile(r"^(?:min|minutes?)$", re.I), "time", 60.0),
    (re.compile(r"^(?:h|hours?)$", re.I), "time", 3600.0),
    (re.compile(r"^Hz$", re.I), "frequency", 1.0),
    (re.compile(r"^(?:%|percent)$", re.I), "percent", 1.0),
    (re.compile(r"^(?:₹|rupees?|rs\.?)$", re.I), "money", 1.0),
]

# Slider id/label words → kind (when the slider has no unit field)
_SLIDER_KIND_WORDS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bpressure\b", re.I), "pressure_ncm2"),
    (re.compile(r"\barea\b", re.I), "area"),
    (re.compile(r"\bvolume\b", re.I), "volume"),
    (re.compile(r"\b(?:force|effort|load|weight)\b", re.I), "force"),
    (re.compile(r"\bmass\b", re.I), "mass"),
    (re.compile(r"\btemp(?:erature)?\b", re.I), "temperature"),
    (re.compile(r"\bangle\b", re.I), "angle"),
    (re.compile(r"\bvolt(?:age)?\b", re.I), "voltage"),
    (re.compile(r"\bresistance\b", re.I), "resistance"),
    (re.compile(r"\bspeed|velocity\b", re.I), "speed"),
    (re.compile(r"\bprincipal|₹", re.I), "money"),
    (re.compile(r"\brate\b.*%|%", re.I), "percent"),
]

_LABEL_STOP = frozenset("the of a an and in on to for with from by cm m mm kg n".split())


class Quantity:
    __slots__ = ("value", "kind", "base", "context", "start")

    def __init__(self, value: float, kind: str | None, base: float, context: str, start: int):
        self.value = value  # as written in the answer
        self.kind = kind  # None = unitless
        self.base = base  # converted to the kind's base unit
        self.context = context
        self.start = start

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"Quantity({self.value}, {self.kind})"


def _unit_kind(unit: str) -> tuple[str | None, float]:
    u = re.sub(r"\s+", " ", (unit or "").strip())
    if not u:
        return None, 1.0
    for pat, kind, factor in _UNIT_TABLE:
        if pat.match(u):
            return kind, factor
    return None, 1.0


def extract_quantities(text: str) -> list[Quantity]:
    """Numbers that are quantities, with their unit kind and nearby words."""
    out: list[Quantity] = []
    t = text or ""
    for m in _QTY_RE.finditer(t):
        before = t[max(0, m.start() - 14):m.start()]
        if _LABEL_BEFORE_NUM_RE.search(before):
            continue
        raw = m.group("num").replace(",", "")
        try:
            value = float(raw)
        except ValueError:
            continue
        unit = (m.group("unit") or "").strip()
        if m.group("cur"):
            unit = "₹"
        # "1. Rivers…" list markers
        if not unit and _LIST_MARKER_RE.search(t[:m.start()]) and t[m.end():m.end() + 1] in (".", ")"):
            continue
        # Years ("in 1947") are not slider values
        if not unit and "." not in raw and 1500 <= value <= 2100:
            continue
        kind, factor = _unit_kind(unit)
        ctx = (t[max(0, m.start() - 40):m.start()] + " " + t[m.end():m.end() + 20]).lower()
        out.append(Quantity(value, kind, value * factor, ctx, m.start()))
    return out


def _slider_words(s: dict[str, Any]) -> set[str]:
    sid = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(s.get("id") or ""))
    label = re.sub(r"\(.*?\)", " ", str(s.get("label") or ""))
    words = re.findall(r"[a-z]{2,}", f"{sid} {label}".lower())
    return {w for w in words if w not in _LABEL_STOP}


def _slider_kind(s: dict[str, Any]) -> tuple[str | None, float]:
    """(kind, factor of the slider's own unit) from its unit field, label "(cm)", or name."""
    unit = str(s.get("unit") or "").strip()
    if not unit:
        m = re.search(r"\(([^)]*)\)\s*$", str(s.get("label") or ""))
        if m:
            unit = m.group(1)
    kind, factor = _unit_kind(unit)
    if kind:
        return kind, factor
    text = f"{s.get('id') or ''} {s.get('label') or ''}"
    for pat, k in _SLIDER_KIND_WORDS:
        if pat.search(text):
            return k, 1.0
    if re.search(r"\b(?:length|width|height|side|radius|cut|distance|breadth|depth)\b", text, re.I) or (
        str(s.get("id") or "") in {"s", "r", "h", "l", "w"}
    ):
        return "length", 1.0
    return None, 1.0


_GENERIC_SLIDER_WORDS = frozenset({"angle", "value", "amount", "level", "of", "the", "a"})


def _context_score(q: Quantity, words: set[str]) -> int:
    return sum(1 for w in words if re.search(rf"\b{re.escape(w)}", q.context))


def ground_sliders(panel: dict[str, Any] | None, answer: str) -> dict[str, Any] | None:
    """Set slider defaults from the answer's quantities — only where unit or name match.

    A slider keeps its template default when the answer has no quantity of its kind.
    """
    if not panel:
        return panel
    key = "visualization" if "visualization" in panel else ("experiment" if "experiment" in panel else None)
    if not key:
        return panel
    quantities = extract_quantities(answer)
    if not quantities:
        return panel
    out = dict(panel)
    block = dict(out.get(key) or {})
    raw_sliders = [s for s in (block.get("sliders") or [])]
    unitless_sliders = [
        s for s in raw_sliders if isinstance(s, dict) and _slider_kind(s)[0] is None
    ]
    used: set[int] = set()
    sliders: list[Any] = []
    for s in raw_sliders:
        if not isinstance(s, dict):
            sliders.append(s)
            continue
        s2 = dict(s)
        sid = str(s2.get("id") or "")
        if re.fullmatch(r"[A-Za-z]", sid):
            # A one-letter variable stated in the answer: "$a = 5$", "h = 4 cm".
            mv = re.search(rf"(?<![\w\\]){re.escape(sid)}\s*=\s*(\d+(?:\.\d+)?)(?!\s*[+\-×*/^]|\d)", answer or "")
            if mv:
                value = float(mv.group(1))
                value = int(value) if value.is_integer() else value
                try:
                    smin, smax = float(s2.get("min", 0)), float(s2.get("max", value))
                except (TypeError, ValueError):
                    smin, smax = 0.0, float(value)
                s2["default"] = value
                s2["min"] = min(smin, value)
                s2["max"] = max(smax, value)
                sliders.append(s2)
                continue
        kind, factor = _slider_kind(s2)
        words = _slider_words(s2)
        pool = [
            (i, q) for i, q in enumerate(quantities)
            if i not in used and (q.kind == kind)
        ]
        best: tuple[int, Quantity] | None = None
        if pool:
            scored = sorted(pool, key=lambda iq: (-_context_score(iq[1], words), iq[1].start))
            top = scored[0]
            if kind == "angle":
                # Angles in prose are often incidental ("the normal is at 90° to the mirror"):
                # take one only when the slider's own word is beside it ("angle of incidence 40°").
                own = {w for w in words if w not in _GENERIC_SLIDER_WORDS} or words
                if _context_score(top[1], own) > 0:
                    best = top
            elif kind is not None or _context_score(top[1], words) > 0:
                best = top
            elif len(unitless_sliders) == 1 and len(raw_sliders) == 1:
                best = top  # a lab with one plain knob (e.g. "n" for 36): the first plain number
        if best is not None:
            i, q = best
            value = q.base / factor if kind else q.value
            value = round(value, 6)
            try:
                smin = float(s2.get("min", 0))
                smax = float(s2.get("max", value))
            except (TypeError, ValueError):
                smin, smax = 0.0, value
            s2["default"] = value
            s2["min"] = min(smin, value)
            s2["max"] = max(smax, value)
            used.add(i)
        sliders.append(s2)
    block["sliders"] = sliders
    if block.get("visualizationType") == "linear-graph" or block.get("curveType") == "quadratic":
        coeffs = _quadratic_coefficients(answer)
        if coeffs and not block.get("coefficients"):
            block["coefficients"] = coeffs
    out[key] = block
    return out


_QUAD_RE = re.compile(
    r"(?P<a>[+-]?\s*\d*(?:\.\d+)?)\s*x\s*(?:\^\s*2|²)\s*"
    r"(?:(?P<b>[+-]\s*\d*(?:\.\d+)?)\s*x(?![\^²\w]))?\s*"
    r"(?P<c>[+-]\s*\d+(?:\.\d+)?)?",
    re.I,
)


def _quadratic_coefficients(answer: str) -> list[float] | None:
    """[a, b, c] from a written polynomial like 'x² − 3x + 2' (never from stray numbers)."""
    text = (answer or "").replace("−", "-")
    m = _QUAD_RE.search(text)
    if not m:
        return None

    def _coef(g: str | None, default: float) -> float:
        g = (g or "").replace(" ", "")
        if g in ("", "+"):
            return default
        if g == "-":
            return -default
        return float(g)

    try:
        a = _coef(m.group("a"), 1.0)
        b = _coef(m.group("b"), 1.0) if m.group("b") is not None else 0.0
        c = float((m.group("c") or "0").replace(" ", ""))
    except ValueError:
        return None
    return [a, b, c]


def _panel_sliders(panel: dict[str, Any] | None) -> list[dict[str, Any]]:
    if not panel:
        return []
    viz = panel.get("visualization") or panel.get("experiment") or {}
    if not isinstance(viz, dict):
        return []
    return list(viz.get("sliders") or [])


def panel_type(panel: dict[str, Any] | None, kind: SubjectKind) -> str:
    if not panel:
        return ""
    if kind == "math":
        viz = panel.get("visualization") or {}
        return str(viz.get("visualizationType") or panel.get("visualizationType") or "")
    exp = panel.get("experiment") or panel
    return str(exp.get("experimentType") or panel.get("experimentType") or "")


def type_affinity_score(text: str, viz_type: str, kind: SubjectKind) -> int:
    """Higher = better match between answer text and panel type. 0 = conflict/no signal."""
    t = (text or "").strip()
    vt = (viz_type or "").strip().lower()
    if not t or not vt:
        return 0

    score = 0

    if kind == "math":
        from app.services.math_lesson.visual_matcher import _AFFINITY

        for affinity_re, affinity_type, boost in _AFFINITY:
            if vt == affinity_type and affinity_re.search(t):
                score += boost
        if _OPEN_BOX_RE.search(t) and vt in (
            "area-resizer",
            "mensuration-cube",
            "mensuration-cylinder",
            "concept-explorer",
        ):
            score += 95 if vt == "area-resizer" else 70
        if _POWER_RE.search(t) and not _QUADRATIC_RE.search(t):
            if vt in ("linear-graph", "statistics-lab"):
                return 0
            # Don't boost Power Play when text is √n / construction.
            from app.services.interactive_templates import query_blocks_powers

            if query_blocks_powers(t) and vt == "concept-explorer":
                pass
            elif vt in ("concept-explorer", "number-line", "algebra-stepper"):
                score += 80
        if vt == "sqrt-number-line" and (
            re.search(r"\b(number\s*line|√|sqrt|square\s*root|construct)\b", t, re.I)
        ):
            score += 100
        if _QUADRATIC_RE.search(t) and vt == "linear-graph":
            score += 90
    else:
        from app.services.science_experiment.visual_matcher import _AFFINITY

        for affinity_re, affinity_type, boost in _AFFINITY:
            target = _SCI_SHORT_MAP.get(affinity_type, affinity_type)
            if vt in (affinity_type, target) and affinity_re.search(t):
                score += boost
        if _PRESSURE_RE.search(t) and vt == "force-pressure-lab":
            score += 100
        if _HEALTH_HABITS_RE.search(t) and not _DISEASE_RE.search(t):
            if vt == "disease-transmission-simulator":
                return 0
            if vt == "human-body-system-3d":
                score += 90
        if _DISEASE_RE.search(t) and vt == "disease-transmission-simulator":
            score += 95
        if _PRESSURE_RE.search(t) and vt not in ("force-pressure-lab", "force-motion"):
            if score < AFFINITY_THRESHOLD:
                return min(score, 10)

    return score


def panel_numbers_agree(panel: dict[str, Any] | None, answer_nums: list[float]) -> bool:
    """True if key slider defaults are grounded in the answer (or answer has no numbers)."""
    if not answer_nums:
        return True
    if not panel:
        return False
    defaults: list[float] = []
    for s in _panel_sliders(panel):
        if not isinstance(s, dict):
            continue
        try:
            defaults.append(float(s["default"]))
        except (KeyError, TypeError, ValueError):
            pass
    if not defaults:
        return True

    def in_answer(d: float) -> bool:
        for a in answer_nums:
            if abs(a - d) < 1e-6:
                return True
            if max(abs(a), abs(d), 1) and abs(a - d) / max(abs(a), abs(d), 1) < 0.02:
                return True
        return False

    hits = sum(1 for d in defaults if in_answer(d))
    need = 1 if len(defaults) == 1 else max(1, (len(defaults) + 1) // 2)
    return hits >= need


def should_emit_panel(
    panel: dict[str, Any] | None,
    answer: str,
    *,
    kind: SubjectKind,
    query: str = "",
) -> dict[str, Any] | None:
    """Affinity + number gate. Returns panel (possibly seeded) or None."""
    from app.services.interactive_templates import query_blocks_powers

    if not panel:
        return None
    text = match_text(answer, query)
    vt = panel_type(panel, kind)
    if not vt or vt in ("generic", ""):
        return None
    score = type_affinity_score(text, vt, kind)
    if score < AFFINITY_THRESHOLD and (query or "").strip():
        # Answer may paraphrase without catalog trigger words; re-score the query.
        score = max(score, type_affinity_score(query, vt, kind))
    if score < AFFINITY_THRESHOLD:
        if (
            kind == "math"
            and vt == "concept-explorer"
            and len((answer or "").strip()) > 120
            and (_OPEN_BOX_RE.search(text) or _POWER_RE.search(text))
            and not query_blocks_powers(query)
        ):
            score = AFFINITY_THRESHOLD
        elif kind == "math" and vt in (
            "sqrt-number-line",
            "geometry-construction",
            "number-line",
            "integer-line",
            "factor-tree",
        ):
            # Keep Interactive Exploration when query/catalog chose a specific lab.
            score = AFFINITY_THRESHOLD
        else:
            return None

    # Seed sliders only from quantities whose unit / name fits that slider; otherwise keep
    # the template defaults (a lab with neutral defaults beats one showing wrong numbers).
    grounded = ground_sliders(panel, answer)
    if kind == "math" and vt in ("number-line", "integer-line"):
        grounded = seed_number_line(grounded, answer, query=query)
    elif kind == "math":
        grounded = seed_operands(grounded, answer)
    return grounded


_OPERAND_PAIRS = (("a", "b"), ("value1", "value2"), ("A", "B"), ("x", "y"), ("rows", "cols"))
_OP_WORDS = r"(?:\+|-|−|×|x|\*|÷|/|plus|minus|times|multiplied by|divided by|into)"


def seed_operands(panel: dict[str, Any] | None, answer: str) -> dict[str, Any] | None:
    """Phase 4 #21: any two-number lab (a & b, value1 & value2…) opens on the numbers asked.

    "What is 7 times 8?" opened the multiplication lab on its default 3 × 4. Only sliders the
    answer did not already set are touched, and only when both numbers fit the slider's scale.
    """
    viz = (panel or {}).get("visualization")
    if not isinstance(viz, dict):
        return panel
    sliders = [s for s in (viz.get("sliders") or []) if isinstance(s, dict)]
    ids = {str(s.get("id")): s for s in sliders}
    pair = next((p for p in _OPERAND_PAIRS if p[0] in ids and p[1] in ids), None)
    if not pair:
        return panel
    m = re.search(rf"(?<![\d.])(\d{{1,4}})\s*{_OP_WORDS}\s*(\d{{1,4}})(?!\d|\.\d)", answer or "", re.I)
    if not m:
        return panel
    values = (int(m.group(1)), int(m.group(2)))
    new_sliders = []
    for s in viz.get("sliders") or []:
        if isinstance(s, dict) and str(s.get("id")) in pair:
            v = values[pair.index(str(s.get("id")))]
            try:
                smin, smax = float(s.get("min", 0)), float(s.get("max", v))
            except (TypeError, ValueError):
                new_sliders.append(s)
                continue
            if v < smin or v > max(smax * 2, smax + 10):
                return panel  # numbers this lab can't show sensibly: keep its defaults
            s = {**s, "default": v, "max": s.get("max", v) if v <= smax else v}
        new_sliders.append(s)
    return {**panel, "visualization": {**viz, "sliders": new_sliders}}


# number-line uses start/jump; integer-line (Class 6+) uses pos/move — same picture.
_LINE_SLIDER_IDS = {
    "number-line": ("start", "jump"),
    "integer-line": ("pos", "move"),
}


def seed_number_line(
    panel: dict[str, Any] | None,
    answer: str,
    *,
    query: str = "",
) -> dict[str, Any] | None:
    """Start the number line on the sum being talked about: "4 plus 5 plus 6" → start 4, jump 5.

    The template opens at 3 + 4 (or −2 + 5 on integer-line) whatever was asked, so a student
    asked for 2 + 3 + 4 + 5 watched an unrelated jump. Only the first step is shown: the lab
    draws one jump and stating the full total would give the answer to the check question away.
    """
    from app.services.spoken_arithmetic import first_operation

    viz = (panel or {}).get("visualization")
    if not isinstance(viz, dict):
        return panel
    vt = str(viz.get("visualizationType") or panel.get("visualizationType") or "")
    pair = _LINE_SLIDER_IDS.get(vt)
    if not pair:
        # Infer from slider ids when type is missing/renamed by pass-2.
        ids = {str(s.get("id")) for s in (viz.get("sliders") or []) if isinstance(s, dict)}
        if {"start", "jump"} <= ids:
            pair = ("start", "jump")
        elif {"pos", "move"} <= ids:
            pair = ("pos", "move")
        else:
            return panel
    start_id, jump_id = pair
    op = first_operation(answer) or first_operation(query) or first_operation(
        f"{answer}\n{query}".strip()
    )
    if not op:
        return panel
    start, jump = (int(v) if float(v).is_integer() else v for v in op)
    sliders = []
    for s in viz.get("sliders") or []:
        if not isinstance(s, dict) or s.get("id") not in pair:
            sliders.append(s)
            continue
        value = start if s["id"] == start_id else jump
        s2 = dict(s)
        try:
            lo, hi = float(s2.get("min", value)), float(s2.get("max", value))
        except (TypeError, ValueError):
            lo, hi = float(value), float(value)
        s2["default"] = value
        s2["min"] = min(lo, value)
        s2["max"] = max(hi, value)
        sliders.append(s2)
    if not any(isinstance(s, dict) and s.get("id") == start_id for s in sliders):
        return panel
    return {**panel, "visualization": {**viz, "sliders": sliders}}


def _allow_list_math() -> list[str]:
    from app.services.math_lesson.topic_ontology import KNOWN_VISUALIZATION_TYPES

    return sorted(KNOWN_VISUALIZATION_TYPES)


def _allow_list_science() -> list[str]:
    from app.services.science_experiment.topic_ontology import KNOWN_VISUALIZATION_TYPES

    return sorted(KNOWN_VISUALIZATION_TYPES)


_PASS2_MATH_SYSTEM = """You build ONE interactive math-lesson JSON that illustrates the tutor ANSWER.
Rules:
- Output ONLY a ```math-lesson JSON fence (or {"skip":true} if no suitable type).
- Pick visualizationType from ALLOW_LIST only.
- Copy EVERY important number and formula from the ANSWER into slider defaults and liveCalculations.
- Open box / cut corners / folded sheet → visualizationType "area-resizer" with sliders length, width, height (folded box) and liveCalculations volume = length * width * height. Include sheetLength/sheetWidth/cut when in the answer.
- Powers/exponents → "concept-explorer" or "algebra-stepper", NEVER linear-graph or statistics-lab.
- Construct √n / square root on a number line / geometrical construction of surds → "sqrt-number-line", NEVER concept-explorer Power Play.
- Do not invent numbers that are not in the ANSWER."""

_PASS2_SCIENCE_SYSTEM = """You build ONE interactive science-experiment JSON that illustrates the tutor ANSWER.
Rules:
- Output ONLY a ```science-experiment JSON fence (or {"skip":true} if no suitable type).
- Pick experimentType from ALLOW_LIST only.
- Copy EVERY important number and formula from the ANSWER into slider defaults and liveCalculations / threeViews.scientific.equation.
- Force/pressure / P=F/A / block on table → experimentType "force-pressure-lab" with force and area from the answer; set area max >= largest area in the answer.
- Disease/germs/transmission → "disease-transmission-simulator".
- Stay healthy / nutritious food / exercise (without germs/transmission) → "human-body-system-3d", NOT disease.
- Include threeViews (realWorld, microscopic, scientific).
- Virtual lab only. Do not invent numbers absent from the ANSWER."""


def llm_build_panel_from_answer(
    answer: str,
    *,
    kind: SubjectKind,
    query: str = "",
    class_level: str = "",
    enabled: bool = True,
) -> dict[str, Any] | None:
    """Pass-2 LLM: answer → interactive JSON. Returns None on skip/failure."""
    if not enabled:
        return None
    a = (answer or "").strip()
    if len(a) < 40 or _SKIP_ANSWER_RE.match(a):
        return None
    allow = _allow_list_math() if kind == "math" else _allow_list_science()
    hinted = _hint_types(a, kind)
    allow_show = hinted + [t for t in allow if t not in hinted][:40]
    system = _PASS2_MATH_SYSTEM if kind == "math" else _PASS2_SCIENCE_SYSTEM
    user = (
        f"CLASS_LEVEL: {class_level or 'unknown'}\n"
        f"QUERY: {query[:400]}\n"
        f"ALLOW_LIST: {', '.join(allow_show)}\n\n"
        f"ANSWER:\n{a[:6000]}\n"
    )
    try:
        from app.config import INTERACTIVE_PASS2_TIMEOUT_SEC
        from app.services.llm_client import complete_sync

        raw = complete_sync(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            feature="lesson",
            max_tokens=2200,
            timeout=INTERACTIVE_PASS2_TIMEOUT_SEC,
        )
    except Exception as exc:
        logger.warning("pass-2 interactive LLM failed: %s", exc)
        return None
    return _parse_pass2(raw, kind)


def _hint_types(answer: str, kind: SubjectKind) -> list[str]:
    a = answer or ""
    if kind == "math":
        out: list[str] = []
        if _OPEN_BOX_RE.search(a):
            out += ["area-resizer", "mensuration-cube"]
        if _POWER_RE.search(a):
            out += ["concept-explorer", "algebra-stepper"]
        if re.search(r"\b(perfect\s+square|prime\s+factor)\b", a, re.I):
            out += ["factor-tree"]
        if re.search(r"\bfraction", a, re.I):
            out += ["fractions"]
        return out
    out: list[str] = []
    if _PRESSURE_RE.search(a):
        out.append("force-pressure-lab")
    if _DISEASE_RE.search(a):
        out.append("disease-transmission-simulator")
    if re.search(r"\bphotosynthesis\b", a, re.I):
        out.append("plant-anatomy-lab")
    return out


def _parse_pass2(raw: str, kind: SubjectKind) -> dict[str, Any] | None:
    text = raw or ""
    if re.search(r'"skip"\s*:\s*true', text, re.I):
        return None
    fence = (
        r"```(?:math-lesson|json:math-lesson|math_lesson)\s*\n([\s\S]*?)```"
        if kind == "math"
        else (
            r"```(?:science-experiment|science-lesson|json:science-experiment|"
            r"science_experiment|science_lesson)\s*\n([\s\S]*?)```"
        )
    )
    m = re.search(fence, text, re.I)
    blob = m.group(1).strip() if m else None
    if not blob:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            blob = text[start : end + 1]
    if not blob:
        return None
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or data.get("skip") is True:
        return None
    try:
        if kind == "math":
            from app.services.math_lesson.schemas import MathLesson

            return MathLesson.model_validate(data).model_dump(mode="json")
        from app.services.science_experiment.schemas import ScienceExperiment

        return ScienceExperiment.model_validate(data).model_dump(mode="json")
    except Exception as exc:
        # Unvalidated JSON crashed the student's page; no panel beats a broken one.
        logger.info("pass-2 schema validate failed, dropping panel: %s", exc)
        return None


def resolve_grounded_panel(
    *,
    answer: str,
    query: str,
    kind: SubjectKind,
    class_level: str = "",
    first_panel: dict[str, Any] | None = None,
    catalog_panel: dict[str, Any] | None = None,
    allow_llm_pass2: bool = True,
    prefer_catalog: bool = False,
) -> dict[str, Any] | None:
    """Tiered resolve: typed extract→template first; pass-2 only if incomplete.

    prefer_catalog: the catalog panel came from the student's own question, so the
    answer's wording must not swap it for a different visual.
    """
    from app.services.interactive_templates import (
        PRODUCTION_TYPES,
        build_template_panel,
        extract_typed_params,
        normalize_to_template,
        params_complete,
        query_blocks_fractions,
        query_blocks_powers,
    )

    # Question-named catalog type is locked: answer/pass-2 may fill params, not swap the lab.
    if prefer_catalog and catalog_panel:
        cat_type = panel_type(catalog_panel, kind)
        text = match_text(answer, query)
        preferred, params, pack = extract_typed_params(text, kind)
        use_params = params if (not preferred or preferred == cat_type) else {}
        use_pack = pack if (not preferred or preferred == cat_type) else ""
        filled = (
            normalize_to_template(
                catalog_panel,
                kind=kind,
                class_level=class_level,
                preferred_type=cat_type,
                params=use_params,
                pack=use_pack,
            )
            or catalog_panel
        )
        return should_emit_panel(filled, answer, kind=kind, query=query) or filled

    text = match_text(answer, query)
    if len(text) < 20:
        return None

    preferred, params, pack = extract_typed_params(text, kind)

    # Dual-signal: student question wins on type — never Power Play for roots/construction.
    if kind == "math" and pack == "powers" and query_blocks_powers(query):
        preferred, params, pack = None, {}, ""
        q_vt, q_params, q_pack = extract_typed_params(query or "", kind)
        if q_pack == "sqrt_line":
            preferred, params, pack = q_vt, q_params, q_pack
        else:
            a_vt, a_params, a_pack = extract_typed_params(
                f"{query}\n{answer}", kind
            )
            if a_pack and a_pack != "powers":
                preferred, params, pack = a_vt, a_params, a_pack

    # Dual-signal: algebra/%/probability questions must not become fractions from bare a/b.
    if kind == "math" and pack == "fractions" and query_blocks_fractions(query):
        preferred, params, pack = None, {}, ""

    # Tier A — deterministic template (no extra LLM) when params are complete.
    if preferred and params_complete(preferred, params, pack=pack):
        built = build_template_panel(
            preferred, params, kind=kind, class_level=class_level, pack=pack
        )
        gated = should_emit_panel(built, answer or text, kind=kind, query=query)
        if gated is not None:
            return gated

    need_pass2 = not (preferred and params_complete(preferred, params, pack=pack))
    pass2 = llm_build_panel_from_answer(
        answer if len((answer or "").strip()) >= 40 else text,
        kind=kind,
        query=query,
        class_level=class_level,
        enabled=allow_llm_pass2 and need_pass2,
    )

    def _norm(p: dict[str, Any] | None) -> dict[str, Any] | None:
        return normalize_to_template(
            p,
            kind=kind,
            class_level=class_level,
            preferred_type=preferred,
            params=params,
            pack=pack,
        )

    templated_preferred = None
    if preferred and preferred in PRODUCTION_TYPES:
        templated_preferred = build_template_panel(
            preferred, params, kind=kind, class_level=class_level, pack=pack
        )

    # Prefer catalog / first panel when query intent blocks powers or fractions steals.
    candidates: tuple[dict[str, Any] | None, ...]
    if kind == "math" and (query_blocks_powers(query) or query_blocks_fractions(query)):
        candidates = (
            _norm(catalog_panel),
            catalog_panel,
            _norm(first_panel),
            first_panel,
            templated_preferred,
            _norm(pass2),
        )
    else:
        candidates = (
            _norm(pass2),
            templated_preferred,
            _norm(first_panel),
            _norm(catalog_panel),
            catalog_panel,
        )

    for candidate in candidates:
        gated = should_emit_panel(candidate, answer or text, kind=kind, query=query)
        if gated is not None:
            if params:
                gated = normalize_to_template(
                    gated,
                    kind=kind,
                    class_level=class_level,
                    preferred_type=preferred or panel_type(gated, kind),
                    params=params,
                    pack=pack,
                ) or gated
                gated = should_emit_panel(gated, answer or text, kind=kind, query=query)
                if gated is None:
                    continue
            return gated

    if catalog_panel and not extract_answer_numbers(answer or text):
        vt = panel_type(catalog_panel, kind)
        if type_affinity_score(text, vt, kind) >= AFFINITY_THRESHOLD:
            return should_emit_panel(catalog_panel, answer, kind=kind, query=query) or catalog_panel
    # Keep Interactive Exploration for math: emit catalog/first even if affinity was soft.
    # Still seed number/integer lines so Class 8 "2+3+4+5" does not open on the −2 + 5 default.
    if kind == "math":
        for fallback in (catalog_panel, first_panel):
            if fallback and panel_type(fallback, kind) not in ("", "generic"):
                seeded = should_emit_panel(fallback, answer, kind=kind, query=query)
                if seeded is not None:
                    return seeded
                vt = panel_type(fallback, kind)
                if vt in ("number-line", "integer-line"):
                    return seed_number_line(fallback, answer, query=query) or fallback
                return fallback
    return None
