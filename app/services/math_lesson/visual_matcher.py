"""
Priority-based visualization matcher for Class 1–10 mathematics.

Selects the most specific interactive visualization when multiple topic rules match.
"""

from __future__ import annotations

import re
from typing import Any, Callable

# Lower score = weaker / more generic fallback visualizations.
_WEAK_VIZ_TYPES = frozenset({
    "concept-explorer",
    "generic",
    "shapes-basic",
    "probability",
    "bar-model",
})

_VAGUE_PRONOUN_RE = re.compile(r"\b(it|this|that|they|them)\b", re.I)
_TRIANGLE_ANGLE_RE = re.compile(
    r"\b(triangle|triangles)\b.*\bangles?\b|\bangles?\b.*\b(triangle|triangles)\b|"
    r"\b(three|3)\s+angles?\b|"
    r"\binterior\s+angles?\s+(of\s+)?(a\s+)?(triangle|triangles)\b",
    re.I,
)


def build_visualization_query(
    query: str,
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    """
    Build a query string for visualization matching.
    Merges recent user turns when the current message is vague or omits the shape name.
    """
    q = (query or "").strip()
    if not conversation_history:
        return q

    prior_user: list[str] = []
    for msg in reversed(conversation_history[-8:]):
        if msg.get("role") != "user":
            continue
        content = str(msg.get("content") or "").strip()
        if content and content != q:
            prior_user.append(content)
        if len(prior_user) >= 3:
            break

    if not prior_user:
        return q

    combined = " ".join([q, *prior_user])
    if _VAGUE_PRONOUN_RE.search(q):
        return combined
    if _TRIANGLE_ANGLE_RE.search(q) and "triangle" not in q.lower():
        if re.search(r"\btriangle", combined, re.I):
            return combined
    return q


# Topic + visualization affinity boosts (query substring checks).
_AFFINITY: list[tuple[re.Pattern[str], str, int]] = [
    (re.compile(r"\bcircles?\b", re.I), "circle", 90),
    (re.compile(r"\b(quarter\s+turns?|half\s+turns?|full\s+turns?|turns?\s+equal)\b", re.I), "circle", 95),
    (re.compile(r"\b(sector|circular\s+segment|areas?\s+related\s+to\s+circles?|segment\s+of\s+(?:a\s+)?circle)\b", re.I), "circle", 100),
    (re.compile(r"\b(tangent|point\s*of\s*contact)\b", re.I), "circle-tangent", 90),
    (re.compile(r"\b(chord|angles?\s+subtended)\b", re.I), "circle", 85),
    (re.compile(r"\b(die|dice)\b", re.I), "probability-dice", 90),
    (re.compile(r"\b\d+\.\d+\b", re.I), "decimal-blocks", 60),
    (re.compile(r"\b\d+\s+(?:squared|cubed)\b|\b\d+\s*[²³]", re.I), "concept-explorer", 70),
    (re.compile(r"\(\s*[a-z]\s*[+\-−]\s*(?:[a-z]|\d+)\s*\)\s*(?:²|\^\s*2)|\bexpand\b", re.I), "algebra-tiles", 110),
    (re.compile(r"\b(third\s+angle|add\s+up\s+to\s+180)\b", re.I), "triangle-angle-sum", 90),
    (re.compile(r"\b(coin|toss|flip)\b", re.I), "probability-coin", 85),
    (re.compile(r"\b(even|odd)\s+number\b.*\b(die|dice)\b|\b(die|dice)\b.*\b(even|odd)\b", re.I), "probability-dice", 95),
    (re.compile(r"\b(solve|find\s+(?:the\s+)?(?:value|number)|linear\s+equation|equation)\b", re.I), "algebra-stepper", 80),
    (re.compile(r"\b\d*x\s*[\+\-]\s*\d+\s*=|[a-z]\s*[\+\-]\s*\d+\s*=", re.I), "algebra-stepper", 85),
    (re.compile(r"\b(cost|pens?|rupees?|rs\.?|price)\b.*\b(find|solve)\b", re.I), "algebra-stepper", 70),
    (re.compile(r"\bcompound(?:ed)?\s+(?:interest|annually|half[\s-]yearly|quarterly)\b", re.I), "compound-interest-visual", 90),
    # 2/3 + 1/4 is fraction work, not an equation to solve ("simplify" alone said algebra).
    (re.compile(r"\b\d+\s*/\s*\d+\s*[+\-×x*÷]\s*\d+\s*/\s*\d+", re.I), "fractions", 92),
    # 12% tax on an income is one percentage, not money growing year on year.
    (re.compile(r"\b(discount|GST|tax(?:es)?)\b", re.I), "percent-circle", 85),
    (re.compile(r"\b(angle\s+of\s+elevation|heights?\s+and\s+distances?)\b", re.I), "heights-distances-scene", 95),
    (re.compile(r"\b(quadratic|parabola|discriminant)\b", re.I), "linear-graph", 90),
    (re.compile(r"\b(simplif(?:y|ying)|transpose)\b", re.I), "algebra-stepper", 85),
    (re.compile(r"\by\s*=\s*mx|slope|intercept\b", re.I), "linear-graph", 80),
    (re.compile(r"\bgraph\s+of\s+y\s*=|\by\s*=\s*-?\d*\.?\d*\s*x\b", re.I), "linear-graph", 95),
    # x² - 5x + 6 = 0 is a quadratic, not a one-step linear equation.
    (re.compile(r"x\s*(?:²|\^\s*2|\s+squared)[^=\n]{0,30}=\s*0", re.I), "linear-graph", 130),
    (
        re.compile(
            r"\b(to\s+the\s+power|exponent|exponents?|powers?\s+of|"
            r"multipl(?:y|ied)\s+by\s+itself|\d+\s*\^\s*\d+)\b",
            re.I,
        ),
        "concept-explorer",
        95,
    ),
    (
        re.compile(
            r"\b(open\s+box|cut\s+from\s+(?:its\s+)?(?:four\s+)?corners?|"
            r"folded?\s+upwards?|squares?\s+of\s+side\s+\d+)\b",
            re.I,
        ),
        "area-resizer",
        130,
    ),
    (re.compile(r"\barea\b", re.I), "area-resizer", 75),
    (
        re.compile(
            r"\b(triangle|triangles)\b.*\b(formula|formulas|property|properties|theorem)\b|"
            r"\b(formula|formulas)\b.*\b(triangle|triangles)\b",
            re.I,
        ),
        "triangle-angle-sum",
        92,
    ),
    (re.compile(r"\b(triangle|triangles)\b", re.I), "triangle-angle-sum", 40),
    (re.compile(r"\b(triangle|triangles)\b", re.I), "triangle-explorer", 60),
    (
        re.compile(
            r"\b(triangle|triangles)\b.*\bangles?\b|\bangles?\b.*\b(triangle|triangles)\b|"
            r"\b(three|3)\s+angles?\b|"
            r"\binterior\s+angles?\s+(of\s+)?(a\s+)?(triangle|triangles)\b|"
            r"\bangle\s*sums?\b|\bprove\b.*\b180\b",
            re.I,
        ),
        "triangle-angle-sum",
        90,
    ),
    (re.compile(r"\bprove\b.*\b180\b|\bangle\s*sums?\b", re.I), "triangle-angle-sum", 85),
    (re.compile(r"\b(mean|median|mode|statistics)\b", re.I), "statistics-lab", 80),
    (
        re.compile(r"\b(speed|km\s*/\s*h|kmph|per\s+hour|per\s+second|time\s+taken|distance)\b", re.I),
        "concept-explorer",
        90,
    ),
    (re.compile(r"\b(cylinder)\b", re.I), "mensuration-cylinder", 85),
    (re.compile(r"\bmatchsticks?\b", re.I), "matchstick-squares", 100),
    (re.compile(r"(?<!perfect\s)\bsquares?\b(?!\s*(?:root|numbers?\b|of\s+\d))", re.I), "shape-lab", 95),
    (re.compile(r"\brectangles?\b", re.I), "shape-lab", 90),
    (re.compile(r"\b(pentagon|hexagon|cuboid)\b", re.I), "shape-lab", 90),
    (re.compile(r"\b(2d|2\s*d|plane\s+figures?|polygons?)\b", re.I), "shape-lab", 40),
    (
        re.compile(
            r"\b(perfect\s*(?:cube|square)|smallest\s+number\s+by\s+which|"
            r"multipl(?:y|ied)\s+to\s+(?:obtain|get|make)|divided\s+to\s+(?:obtain|get|make)\b)",
            re.I,
        ),
        "factor-tree",
        110,
    ),
    (
        re.compile(
            r"\b(hcf|lcm|g\.?c\.?d\.?|highest\s*common|lowest\s*common|least\s*common|"
            r"prime\s*factors?|prime\s*factori[sz]ation|common\s*factors?|factor\s*tree|"
            r"division\s*method)\b",
            re.I,
        ),
        "factor-tree",
        100,
    ),
    (re.compile(r"\b(surface\s*area|volume)\b.*\bcube\b|\bcube\b.*\b(side|surface|volume)\b", re.I), "mensuration-cube", 90),
    (re.compile(r"\bcube\b(?!\s*root)", re.I), "mensuration-cube", 35),
    (re.compile(r"\b(transversal|parallel\s+lines?|corresponding)\b", re.I), "parallel-transversal", 85),
    (re.compile(r"\b(factori[sz]e|factori[sz]ation|x\s*[\^²2])\b", re.I), "factor-rectangle", 75),
    # "factorise … using the rectangle model" is algebra, not a rectangle shape.
    (re.compile(r"\bfactori[sz]\w*\b.*\brectangle|\brectangle\s+(?:model|method)\b", re.I), "factor-rectangle", 120),
    (re.compile(r"\b(polynomial|remainder\s+theorem)\b", re.I), "factor-rectangle", 65),
    (re.compile(r"\b((?:a\s*\+\s*b)\s*[\^²2]|algebra\s*tile|2ab)\b", re.I), "algebra-tiles", 85),
    (re.compile(r"\b(irrational|surd|rationali[sz]|sqrt|√|number\s*line)\b", re.I), "number-line", 75),
    (
        re.compile(
            r"(?:√|sqrt|square\s*root|\broot\s+\d+).{0,40}number\s*line|"
            r"number\s*line.{0,40}(?:√|sqrt|square\s*root|construct)|"
            r"geometrical?\s+construction.{0,40}(?:√|sqrt|square\s*root)|"
            r"(?:mark|represent|locate).{0,20}(?:√|sqrt|square\s*root)",
            re.I,
        ),
        "sqrt-number-line",
        120,
    ),
    (re.compile(r"\b(pythagoras|hypotenuse)\b", re.I), "pythagoras", 85),
    (re.compile(r"\b(quadrilaterals?|parallelograms?|rhombus(?:es)?|rhombi|kites?|trapezi(?:um|ums|a)|trapezoids?)\b", re.I), "quadrilateral-morph", 60),
    # A four-sided shape named in the question beats the triangle panels that "three angles"
    # or "angle sum" would pick ("three angles of a quadrilateral are 90, 110, 70…").
    (
        re.compile(
            r"^(?!.*\b(?:triangles?|area|perimeter)\b).*\b(quadrilaterals?|parallelograms?|rhombus(?:es)?|rhombi|kites?|"
            r"trapezi(?:um|ums|a)|trapezoids?)\b",
            re.I,
        ),
        "quadrilateral-morph",
        120,
    ),
    # Properties of squares/rectangles (diagonals, opposite sides/angles) are about the shape,
    # not its area or a 3D box.
    (
        re.compile(
            r"\b(squares?|rectangles?)\b.*\b(diagonals?|opposite\s+(?:sides?|angles?)|propert(?:y|ies)|parallel)\b|"
            r"\b(diagonals?|opposite\s+(?:sides?|angles?)|propert(?:y|ies))\b.*\b(squares?|rectangles?)\b",
            re.I,
        ),
        "quadrilateral-morph",
        130,
    ),
    (re.compile(r"\b(compass|construction|perpendicular\s+bisector)\b", re.I), "geometry-construction", 80),
    (re.compile(r"\b(point|segment|ray)\b.*\b(line|geometry)\b|\belements\s+of\s+geometry\b", re.I), "geometry-basics", 75),
    # Cube solid vs cube root
    (re.compile(r"\bcube\s*root\b", re.I), "factor-tree", 90),
    (re.compile(r"\b(perfect\s+square|square\s*root)\b", re.I), "factor-tree", 50),
]


def _viz_type(spec_fn: Callable[[], dict[str, Any]]) -> str:
    try:
        return str(spec_fn().get("visualizationType") or "")
    except Exception:
        return ""


def score_visualization_rule(
    pattern: re.Pattern[str],
    spec_fn: Callable[[], dict[str, Any]],
    query: str,
) -> int:
    """Higher score = better match. Returns -1 if pattern does not match."""
    q = (query or "").strip()
    if not q or not pattern.search(q):
        return -1

    vtype = _viz_type(spec_fn)
    score = 40 if vtype not in _WEAK_VIZ_TYPES else 8

    for affinity_re, affinity_type, boost in _AFFINITY:
        if vtype == affinity_type and affinity_re.search(q):
            score += boost

    m = pattern.search(q)
    if m:
        score += min(25, len(m.group(0)))

    return score


def pick_best_visualization_rule(
    query: str,
    rules: list[tuple[re.Pattern[str], Callable[[], dict], str, str, str]],
) -> tuple[Callable[[], dict], str, str, str] | None:
    """Return (spec_fn, concept, objective, explanation) for the best-scoring rule."""
    best: tuple[int, Callable[[], dict], str, str, str] | None = None
    for pattern, spec_fn, concept, objective, explanation in rules:
        s = score_visualization_rule(pattern, spec_fn, query)
        if s < 0:
            continue
        if best is None or s > best[0]:
            best = (s, spec_fn, concept, objective, explanation)
    if best is None:
        return None
    _, spec_fn, concept, objective, explanation = best
    return spec_fn, concept, objective, explanation
