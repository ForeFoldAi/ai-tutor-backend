"""
Structured image intent extraction for precision educational image retrieval.

Converts a student question + retrieved RAG chunks into a rich ImageIntent
that drives concept-specific figure ranking.

Key design decisions:
  - NEVER uses the LLM-generated answer (prevents retrieval contamination).
  - Fully deterministic and lightweight (keyword/regex only, no LLM calls).
  - required_terms enforce hard concept relevance in _concept_specificity_score.
  - negative_terms down-score divergent examples.
  - supporting_terms provide partial-match boost.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Shared stopwords
# ---------------------------------------------------------------------------

_STOPWORDS: frozenset[str] = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "should",
    "can", "could", "may", "might", "shall", "must", "with", "and", "or",
    "but", "for", "of", "in", "on", "at", "to", "from", "by", "as", "it",
    "its", "this", "that", "these", "those", "my", "your", "our", "their",
    "what", "which", "who", "how", "when", "where", "why", "explain",
    "describe", "tell", "give", "write", "show", "me", "us", "about",
    "discuss", "define", "list", "mention", "name", "class", "chapter",
    "textbook", "example", "examples", "also", "some", "using", "used",
    "use", "not", "very", "more", "most", "much", "well", "just", "only",
})

# ---------------------------------------------------------------------------
# Image-type preference tables  (aligned with classify_image_type in extraction)
# ---------------------------------------------------------------------------

_TYPE_PREFERENCE_RULES: list[tuple[str, list[str]]] = [
    (r"\b(automated\s+weather\s+station|aws|weather\s+station|met\s+station|meteorological)\b",
     ["weather_station", "instrument"]),
    (r"\b(instrument|sensor|gauge|thermometer|barometer|anemometer|hygrometer|equipment|apparatus)\b",
     ["instrument", "diagram"]),
    (r"\b(satellite|aerial|from\s+above|top.?view|remote\s+sensing)\b",
     ["satellite_image"]),
    (r"\b(map|distribution|region|boundary|border|territory|location\s+of)\b",
     ["map", "satellite_image"]),
    (r"\b(desert|sand\s+dune|dunes|arid|thar|rajasthan|sahara|gobi)\b",
     ["landscape", "map"]),
    (r"\b(mountain|himalaya|peak|glacier|valley|range|everest)\b",
     ["landscape", "satellite_image", "diagram"]),
    (r"\b(river|lake|delta|plain|gangetic|flood|waterfall|falls)\b",
     ["landscape", "map", "satellite_image"]),
    (r"\b(coast|beach|island|sea|ocean|gulf|bay|peninsula)\b",
     ["landscape", "satellite_image", "map"]),
    (r"\b(forest|vegetation|biome|ecosystem|biodiversity|jungle|mangrove)\b",
     ["landscape", "wildlife"]),
    (r"\b(agriculture|crop|farming|irrigation|paddy|wheat)\b",
     ["landscape", "diagram"]),
    (r"\b(animal|wildlife|species|bird|tiger|lion|elephant|gharial|crocodile|peacock|deer|bear|yak|camel)\b",
     ["wildlife"]),
    (r"\b(diagram|process|formation|cycle|structure|cross.?section|flowchart)\b",
     ["diagram", "process"]),
    (r"\b(step|procedure|method|sequence|stage|phase|operation|activity)\b",
     ["process", "activity"]),
    (r"\b(graph|chart|bar|pie|line\s+graph|data|statistics|percentage)\b",
     ["chart"]),
    (r"\b(fort|palace|temple|monument|heritage|ancient|ruins|historical)\b",
     ["historical_photo", "landscape"]),
    (r"\b(climate|weather|rainfall|monsoon|temperature|precipitation|wind)\b",
     ["diagram", "map"]),
    (r"\b(landform|terrain|topography|physical\s+feature)\b",
     ["landscape", "satellite_image", "map"]),
    (r"\b(transport|road|railway|bridge|dam|factory|port|infrastructure)\b",
     ["diagram", "landscape", "map"]),
    (r"\b(rock|mineral|fold|fault|earthquake|volcano|tectonic)\b",
     ["diagram", "landscape"]),
]

_HARD_NEGATIVE_RULES: list[tuple[str, list[str]]] = [
    (r"\b(automated\s+weather\s+station|aws|weather\s+station|met\s+station)\b",
     ["wildlife", "chart", "landscape"]),
    (r"\b(instrument|sensor|gauge|thermometer)\b",
     ["wildlife", "chart", "landscape"]),
    (r"\b(desert|sand\s+dune|thar|arid)\b",
     ["wildlife", "chart", "instrument"]),
    (r"\b(mountain|himalaya)\b",
     ["chart", "wildlife", "instrument"]),
    (r"\b(transport|infrastructure|road|railway)\b",
     ["wildlife", "instrument"]),
    (r"\b(data|statistics|graph)\b",
     ["wildlife", "landscape"]),
    (r"\b(climate|weather|monsoon)\b",
     ["wildlife"]),
    (r"\b(animal|wildlife|species)\b",
     ["chart", "map", "instrument"]),
    (r"\b(agriculture|farming|crop)\b",
     ["chart", "instrument"]),
    (r"\b(river|lake|waterfall)\b",
     ["wildlife", "chart", "instrument"]),
    (r"\b(historical|heritage|fort|temple)\b",
     ["wildlife", "chart", "instrument"]),
]

# Query type classification patterns
_QUERY_TYPE_RULES: list[tuple[str, str]] = [
    (r"\b(show|display|see|refer\s+to)\s+(?:the\s+)?table\b", "table_request"),
    (r"\b(table|tabular|rows?\s+and\s+columns?|data\s+table)\b", "table_request"),
    (r"\b(formula|equation|equations|latex|derive|calculate|solve\s+for)\b", "formula_request"),
    (r"\b(what\s+is|what\s+are|define|definition|meaning)\b", "concept_definition"),
    (r"\b(how\s+does|how\s+do|how\s+is|how\s+are|mechanism|works?|function)\b", "process"),
    (r"\b(diagram|figure|picture|map|show|draw|illustrat)\b", "diagram_request"),
    (r"\b(compare|difference|distinguish|versus|vs\.?|contrast)\b", "comparison"),
    (r"\b(explain|describe|discuss|elaborate|briefly)\b", "concept_explanation"),
    (r"\b(list|name|mention|give|write)\b", "enumeration"),
    (r"\b(example|instance|case)\b", "example_request"),
]

_CONTENT_KIND_RULES: list[tuple[str, list[str]]] = [
    (r"\b(show|display|see|refer\s+to)\s+(?:the\s+)?table\b", ["table"]),
    (r"\b(table|tabular|rows?\s+and\s+columns?)\b", ["table"]),
    (r"\b(formula|equation|equations|latex|derive|calculate)\b", ["formula"]),
    (r"\b(compare|comparison|difference|versus|vs\.?|contrast|statistics|percentage|ratio|values?|data)\b",
     ["table", "figure"]),
]

_TABLE_REF_QUERY_RE = re.compile(r"(?i)\b(?:table|tbl\.?)\s*(\d+(?:\.\d+)*)")
_FORMULA_REF_QUERY_RE = re.compile(r"(?i)\b(?:formula|equation|eq\.?)\s*(\d+(?:\.\d+)*)")
# "Fig. 2.7", "figure no 2.7", "Figure No. 2.7", "Figure-2.7", "fig#2.7",
# "Figs. 2.7 and 2.8", "Figures 2.7, 2.8 and 2.9", "Figs. 2.3, 2.12, and 2.16"
# (Oxford comma before and/& must be consumed or the last number is orphaned in prose).
_FIG_REF_QUERY_RE = re.compile(
    r"(?i)\bfig(?:ure)?s?\.?\s*(?:no\.?|number|#)?\s*[-–:]?\s*"
    r"(\d+(?:\.\d+)*(?:\s*(?:,\s*(?:and\s+|&\s+)?|&|and|to|–)\s*\d+(?:\.\d+)*)*)"
)
_FIG_NUM_RE = re.compile(r"\d+(?:\.\d+)*")
_ACTIVITY_REF_QUERY_RE = re.compile(r"(?i)\bactivity\s*[\.\s:#-]*\s*(\d+(?:\.\d+)*)")

# Patterns to extract divergent examples from RAG text
_EXAMPLE_PATTERNS = re.compile(
    r"\b(?:for\s+example|for\s+instance|such\s+as|e\.g\.|like|consider)\b"
    r"[,\s]+([^.!?]{5,80})",
    re.I,
)

# Question prefix stripping for core concept extraction
_QUESTION_STRIP_RE = re.compile(
    r"^(?:explain|describe|tell\s+me\s+about|discuss|write\s+(?:a\s+note\s+)?(?:on|about)|"
    r"give\s+(?:information\s+|details\s+)?(?:on|about)|"
    r"define|list|name|mention|write\s+about|describe\s+briefly|"
    r"draw\s+a?\s*(?:labelled?\s*)?diagram\s+of|"
    r"with\s+the\s+help\s+of\s+a\s+diagram|"
    r"(?:who|what|where|when|why|which)\s+(?:is|are|was|were|did|does|do)|"
    r"how\s+(?:do|does|did|can|could|should|would|is|are|was|were)"
    r"(?:\s+(?:we|i|you|they|one|people))?)\s+",
    re.I,
)
_LEADING_FILLER_RE = re.compile(
    r"^(?:(?:a|an|the)\s+)?"
    r"(?:(?:different\s+|main\s+|various\s+)?"
    r"(?:types?|kinds?|parts?|examples?|uses?|features?|characteristics|properties|functions?)"
    r"\s+of\s+)?(?:(?:a|an|the)\s+)?",
    re.I,
)
_QUESTION_TAIL_RE = re.compile(
    r"\s+(?:with\s+(?:diagram|images?|figure|pictures?)|"
    r"in\s+detail|briefly|shortly|in\s+short|with\s+example|"
    r"looks?(?:\s+like)?|appears?|works?)$",
    re.I,
)

# Known synonyms / abbreviations table (bidirectional via _synonym_rows_for_concept).
_CONCEPT_SYNONYMS: dict[str, list[str]] = {
    "automated weather station": ["aws", "met station", "meteorological station", "weather station"],
    "weather station": ["aws", "met station", "meteorological instrument"],
    "automated teller machine": ["atm"],
    "light emitting diode": ["led"],
    "central processing unit": ["cpu"],
    "photovoltaic": ["solar panel", "solar cell"],
    "greenhouse gas": ["ghg", "carbon dioxide", "co2"],
    "deoxyribonucleic acid": ["dna"],
    "gross domestic product": ["gdp"],
    "information technology": ["it"],
    "artificial intelligence": ["ai"],
    "solar system": ["planet", "orbit"],
    "water cycle": ["hydrological cycle", "hydrologic cycle", "evaporation", "precipitation", "rainfall"],
    "food chain": ["predator", "prey", "producer", "consumer"],
    "food web": ["predator", "prey", "trophic"],
    # Measurement concepts ↔ teaching visuals (NCERT / CBSE instruments)
    "precipitation": ["rain gauge", "rainfall", "rain"],
    "rainfall": ["rain gauge", "precipitation", "rain"],
    "humidity": ["hygrometer", "moist air", "moisture"],
    "wind": ["anemometer", "wind vane"],
    "pressure": ["barometer"],
    "atmospheric pressure": ["barometer", "air pressure"],
    "air pressure": ["barometer", "atmospheric pressure"],
    "temperature": ["thermometer"],
}

# Concept definitions taught primarily via measuring instruments / diagrams.
_MEASUREMENT_CONCEPTS: frozenset[str] = frozenset({
    "precipitation",
    "rainfall",
    "humidity",
    "wind",
    "pressure",
    "atmospheric pressure",
    "air pressure",
})

_BROAD_DEFINITION_CORES: frozenset[str] = frozenset({
    "weather",
    "climate",
    "monsoon",
    "temperature",
})

# Short tokens allowed as required terms (instrument/tech abbreviations only).
_DISTINCTIVE_ABBREVS: frozenset[str] = frozenset({
    "aws", "atm", "led", "cpu", "ghg", "co2", "dna", "gdp", "ai",
})


def _is_distinctive_required_term(term: str) -> bool:
    """Multi-word phrases, long singles (≥8), or known abbrevs — not bare 'rain'."""
    t = (term or "").strip().lower()
    if not t:
        return False
    if len(t.split()) > 1:
        return True
    if len(t) >= 8:
        return True
    return t in _DISTINCTIVE_ABBREVS


def _forward_key_match(cc: str, key: str) -> bool:
    """True when the student concept maps to this synonym-table key (not reverse)."""
    if not cc or not key:
        return False
    if cc == key:
        return True
    # Full key phrase appears inside the concept ("automated weather station…").
    if len(key) >= 4 and key in cc:
        return True
    # Multi-word concept contained in a longer key — never single-word "weather"
    # matching "weather station" (that undoes broad-definition instrument gates).
    if len(cc.split()) >= 2 and len(cc) >= 4 and cc in key:
        return True
    return False


def _synonym_rows_for_concept(cc: str) -> list[tuple[str, list[str]]]:
    """All synonym table rows that match core concept (forward or reverse)."""
    cc = (cc or "").strip().lower()
    if not cc:
        return []
    hits: list[tuple[str, list[str]]] = []
    for key, synonyms in _CONCEPT_SYNONYMS.items():
        if _forward_key_match(cc, key):
            hits.append((key, synonyms))
            continue
        # Reverse: concept equals a synonym, or a long synonym phrase appears in concept.
        # Never let single-word "weather" match synonym "weather station".
        for syn in synonyms:
            syn_l = syn.lower()
            if cc == syn_l:
                hits.append((key, synonyms))
                break
            if len(syn_l) >= 5 and syn_l in cc:
                hits.append((key, synonyms))
                break
            if len(cc.split()) >= 2 and len(cc) >= 5 and cc in syn_l:
                hits.append((key, synonyms))
                break
    return hits


# Process umbrellas: forward expand only (asking "precipitation" must not
# import sibling terms like "evaporation" from the water-cycle row).
_FORWARD_ONLY_SYNONYM_KEYS: frozenset[str] = frozenset({
    "water cycle",
    "food chain",
    "food web",
    "solar system",
    "greenhouse gas",
})


def _expand_concept_aliases(core_concept: str) -> tuple[list[str], list[str]]:
    """
    Expand core concept into (distinctive required aliases, soft supporting aliases).

    Reverse lookup: \"precipitation\" matches the precipitation row and also picks up
    rain-gauge teaching phrases even when the figure caption never says precipitation.
    """
    required: list[str] = []
    supporting: list[str] = []
    cc = (core_concept or "").strip().lower()
    for key, synonyms in _synonym_rows_for_concept(cc):
        forward = _forward_key_match(cc, key)
        if not forward and key in _FORWARD_ONLY_SYNONYM_KEYS:
            continue
        for syn in [key, *synonyms]:
            syn_l = syn.lower().strip()
            if not syn_l or syn_l == cc:
                continue
            if _is_distinctive_required_term(syn_l):
                if syn_l not in required:
                    required.append(syn_l)
            else:
                if syn_l not in supporting:
                    supporting.append(syn_l)
    return required, supporting


# ---------------------------------------------------------------------------
# Core dataclass
# ---------------------------------------------------------------------------

@dataclass
class ImageIntent:
    """
    Structured educational image retrieval intent.

    Built from student question + RAG chunks only — never from the LLM answer.
    Drives the concept_specificity_score which dominates final image ranking.
    """

    query: str
    core_concept: str                       # stripped question phrase
    required_terms: list[str]               # phrases/words that MUST match for high specificity
    supporting_terms: list[str]             # partial boost if present
    negative_terms: list[str]               # penalise if present
    query_type: str                         # concept_explanation / process / diagram_request / ...
    preferred_types: list[str]              # image_type values preferred for this query
    excluded_types: list[str]               # hard-negative image_type values
    concept_tokens: frozenset[str]          # tokenised core concept
    rag_section_tokens: frozenset[str] = field(default_factory=frozenset)
    entities: list[str] = field(default_factory=list)
    preferred_content_kinds: list[str] = field(default_factory=lambda: ["figure"])
    referenced_asset_number: str | None = None
    referenced_asset_kind: str | None = None  # table | formula | figure
    requested_visuals: bool = False

    @property
    def intent_text(self) -> str:
        """Clean embed-safe text representing the query intent."""
        return self.core_concept if self.core_concept else self.query

    @property
    def has_type_preference(self) -> bool:
        return bool(self.preferred_types)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

_IMAGE_REQUEST_RE = re.compile(
    r"\b(with\s+images?|"
    r"(?:show|bring|get|fetch|display|open)\s+(?:me\s+)?(?:a\s+|the\s+|any\s+|some\s+)?(?:\w+\s+){0,3}"
    r"(?:diagram|figure|picture|map|illustration|photo|image)s?|"
    r"include\s+(?:an?\s+)?images?|using\s+(?:diagrams?|pictures?|illustrations?)|"
    r"(?:list|name)\s+(?:the\s+|all\s+)?(?:figures?|figs?|diagrams?|images?|maps?)|"
    r"(?:images?|figures?|diagrams?)\s+from\s+(?:the\s+)?(?:textbook|chapter|book)|"
    r"textbook\s+(?:diagram|figure|image)s?|draw\s+(?:a\s+)?(?:labelled?\s*)?diagram)\b",
    re.I,
)

_CHAPTER_FIGURE_LIST_ASK_RE = re.compile(
    r"\b("
    r"(?:list|name)\b.{0,48}\b(?:all\s+)?(?:the\s+)?(?:figures?|figs?|diagrams?|images?|maps?|illustrations?)\b"
    r"|\b(?:show|give|get|fetch|bring)\b.{0,48}\b(?:all\s+)(?:the\s+)?(?:figures?|figs?|diagrams?|images?|maps?)\b"
    r"|\bhow\s+many\s+(?:figures?|figs?|diagrams?|images?|maps?)\b"
    r"|\b(?:images?|figures?|diagrams?)\s+from\s+(?:the\s+|this\s+)?(?:textbook|chapter|book|unit)\b"
    r"|\b(?:images?|figures?|figs?|diagrams?|pictures?|maps?|illustrations?)\s+(?:in|of)\s+"
    r"(?:the\s+|this\s+)?(?:textbook|chapter|book|unit|lesson)\b"
    r")",
    re.I,
)


def _tokenize(text: str) -> frozenset[str]:
    tokens = set(re.findall(r"\b[a-z][a-z]+\b", (text or "").lower()))
    return frozenset(tokens - _STOPWORDS)


def _extract_core_concept(question: str) -> str:
    q = re.sub(r"\s+", " ", (question or "").strip())
    q = _QUESTION_STRIP_RE.sub("", q)
    q = _QUESTION_TAIL_RE.sub("", q.rstrip(" ?!.,;:-"))
    # Strip trailing punctuation that leaked from the question form
    q = q.strip(" ?!.,;:-")
    q = _LEADING_FILLER_RE.sub("", q)
    return q.strip() or question.strip(" ?!.,;:-")


def _extract_required_terms(core_concept: str, question: str) -> list[str]:
    """
    Build the set of phrases/words that should appear in a relevant figure's
    caption or snippet.  Ordered from most-specific to least-specific so the
    score function can apply tiered weights.
    """
    terms: list[str] = []
    cc = core_concept.lower().strip()

    # 1. Full core concept phrase (highest priority)
    if cc and cc not in terms:
        terms.append(cc)

    # 2. Synonym / teaching-visual aliases (all matching rows; reverse lookup)
    alias_required, _alias_support = _expand_concept_aliases(cc)
    for syn in alias_required:
        if syn not in terms:
            terms.append(syn)

    # 3. Bigrams from core concept
    words = [w for w in re.findall(r"\b[a-z][a-z]+\b", cc) if w not in _STOPWORDS]
    for i in range(len(words) - 1):
        bg = f"{words[i]} {words[i+1]}"
        if bg not in terms:
            terms.append(bg)

    # 4. Abbreviations in question (all-caps 2-4 chars)
    for abbrev in re.findall(r"\b([A-Z]{2,5})\b", question):
        al = abbrev.lower()
        if al not in terms and al not in _STOPWORDS:
            terms.append(al)

    # 5. Individual content keywords: ONLY 8+ char words to avoid generic terms.
    # Words like "weather" (7 chars) or "station" (7 chars) are too common to be
    # distinctive required terms by themselves.  They live in concept_tokens for
    # the Level-3 (soft) check only.
    for w in words:
        if len(w) >= 8 and w not in terms:
            terms.append(w)

    return terms


def _extract_supporting_terms(
    core_concept: str,
    required_terms: list[str],
    chunks: list[Any],
) -> list[str]:
    """
    Terms that frequently co-occur with the core concept in RAG chunks.
    These boost the score but are not required.
    """
    required_set = {t.lower() for t in required_terms}
    _, alias_support = _expand_concept_aliases(core_concept)
    terms: list[str] = [t for t in alias_support if t not in required_set]
    seen = set(terms)

    core_words = _tokenize(core_concept)
    req_set = set(required_terms)
    freq: dict[str, int] = defaultdict(int)

    for chunk in chunks or []:
        text = (getattr(chunk, "page_content", None) or "").lower()
        if not text:
            continue
        # Only mine from chunks that mention core concept
        if not any(cw in text for cw in core_words):
            continue
        for w in re.findall(r"\b[a-z][a-z]+\b", text):
            if w not in _STOPWORDS and len(w) >= 4 and w not in core_words and w not in req_set:
                freq[w] += 1

    # Top-8 co-occurring terms (min frequency 1), after alias supporting terms
    for t, _ in sorted(freq.items(), key=lambda x: -x[1])[:8]:
        if t not in seen and t not in required_set:
            terms.append(t)
            seen.add(t)
    return terms


def _extract_negative_terms(
    core_concept: str,
    required_terms: list[str],
    chunks: list[Any],
) -> list[str]:
    """
    Terms extracted from divergent examples in RAG chunks.
    These penalise figures that are about tangential topics.
    """
    core_words = _tokenize(core_concept)
    req_set = set(required_terms)
    neg: set[str] = set()

    for chunk in chunks or []:
        text = (getattr(chunk, "page_content", None) or "")
        for m in _EXAMPLE_PATTERNS.finditer(text):
            example = m.group(1).lower()
            ex_tokens = _tokenize(example)
            # Example is "divergent" if it shares no words with core concept
            if not (core_words & ex_tokens):
                for t in ex_tokens:
                    if len(t) >= 4 and t not in req_set:
                        neg.add(t)

    return list(neg)[:6]


def _classify_query_type(question: str) -> str:
    q = question.lower()
    for pattern, qtype in _QUERY_TYPE_RULES:
        if re.search(pattern, q, re.I):
            return qtype
    return "concept_explanation"


def _get_type_preferences(question: str, query_type: str) -> tuple[list[str], list[str]]:
    preferred: list[str] = []
    excluded: list[str] = []

    for pattern, types in _TYPE_PREFERENCE_RULES:
        if re.search(pattern, question, re.I):
            for t in types:
                if t not in preferred:
                    preferred.append(t)

    for pattern, types in _HARD_NEGATIVE_RULES:
        if re.search(pattern, question, re.I):
            for t in types:
                if t not in excluded and t not in preferred:
                    excluded.append(t)

    # diagram_request queries always prefer diagram/process/instrument
    if query_type == "diagram_request":
        for t in ("diagram", "process", "instrument", "weather_station"):
            if t not in preferred:
                preferred.insert(0, t)

    return preferred, excluded


def _get_content_kind_preferences(question: str, query_type: str) -> list[str]:
    if query_type == "table_request":
        return ["table"]
    if query_type == "formula_request":
        return ["formula"]

    kinds: list[str] = []
    for pattern, ckinds in _CONTENT_KIND_RULES:
        if re.search(pattern, question, re.I):
            for k in ckinds:
                if k not in kinds:
                    kinds.append(k)
    if query_type == "comparison" and "table" not in kinds:
        kinds.append("table")
    if not kinds:
        kinds = ["figure"]
    return kinds


def _extract_referenced_asset(question: str) -> tuple[str | None, str | None]:
    m = _TABLE_REF_QUERY_RE.search(question)
    if m:
        return m.group(1), "table"
    m = _FORMULA_REF_QUERY_RE.search(question)
    if m:
        return m.group(1), "formula"
    m = _ACTIVITY_REF_QUERY_RE.search(question)
    if m:
        return m.group(1), "figure"
    m = _FIG_REF_QUERY_RE.search(question)
    if m:
        return _FIG_NUM_RE.match(m.group(1)).group(0), "figure"
    return None, None


_DIGIT_WORDS = {
    "zero": "0", "oh": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11",
    "twelve": "12", "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
_NUM_TOKEN = r"(?:\d+|" + "|".join(_DIGIT_WORDS) + r")"
# Speech-to-text writes "Fig. 2.12" as "figure 2 point 12", "figure two point one two",
# "figure 2, 12" or "figure 2-12"; the textbook (and the DB) only know "2.12".
_SPOKEN_FIG_RE = re.compile(
    rf"(?i)\b(fig(?:ure)?\.?)\s*({_NUM_TOKEN})"
    rf"(?:\s*(?:point|dot)\s+((?:{_NUM_TOKEN})(?:\s+{_NUM_TOKEN})*)|\s*[,\-]\s*(\d+))\b"
)
# Same spoken forms for textbook activities: "activity 9 point 10", "activity nine point one zero".
_SPOKEN_ACTIVITY_RE = re.compile(
    rf"(?i)\b(activity)\s*[\.\s:#-]*\s*({_NUM_TOKEN})"
    rf"(?:\s*(?:point|dot)\s+((?:{_NUM_TOKEN})(?:\s+{_NUM_TOKEN})*)|\s*[,\-]\s*(\d+))\b"
)


def _spoken_number(tokens: str) -> str:
    return "".join(_DIGIT_WORDS.get(t.lower(), t) for t in tokens.split())


def normalize_spoken_figure_refs(text: str) -> str:
    """'figure two point one two' → 'figure 2.12' so Fig N lookups work on voice transcripts."""
    return _SPOKEN_FIG_RE.sub(
        lambda m: f"{m.group(1)} {_spoken_number(m.group(2))}.{_spoken_number(m.group(3) or m.group(4))}",
        text or "",
    )


def normalize_spoken_activity_refs(text: str) -> str:
    """'activity nine point one zero' → 'activity 9.10' so Activity N lookups work on voice."""
    return _SPOKEN_ACTIVITY_RE.sub(
        lambda m: f"{m.group(1)} {_spoken_number(m.group(2))}.{_spoken_number(m.group(3) or m.group(4))}",
        text or "",
    )


def figure_numbers_cited_in_text(text: str) -> list[str]:
    """Ordered unique Fig./Figure N citations from question or answer prose."""
    nums: list[str] = []
    for group in _FIG_REF_QUERY_RE.findall(normalize_spoken_figure_refs(text)):
        nums.extend(_FIG_NUM_RE.findall(group))
    return list(dict.fromkeys(nums))


def activity_numbers_cited_in_text(text: str) -> list[str]:
    """Ordered unique Activity N citations from question or answer prose."""
    return list(
        dict.fromkeys(_ACTIVITY_REF_QUERY_RE.findall(normalize_spoken_activity_refs(text)))
    )


def is_chapter_figure_list_ask(question: str) -> bool:
    """Student wants an inventory of textbook figures for the current chapter."""
    q = question or ""
    # Exact Fig./Figure N or Activity N asks are not inventory requests.
    if figure_numbers_cited_in_text(q) or activity_numbers_cited_in_text(q):
        return False
    return bool(_CHAPTER_FIGURE_LIST_ASK_RE.search(q))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_image_intent(
    question: str,
    retrieved_chunks: list[Any] | None = None,
    *,
    conversation_context: Any | None = None,
) -> ImageIntent:
    """
    Build an ImageIntent from the student question and optional RAG chunks.

    NEVER uses the LLM-generated answer.
    Fully deterministic: keyword extraction + regex patterns only.

    Args:
        question: Raw student question.
        retrieved_chunks: LangChain Document list from RAG (page_content + metadata).

    Returns:
        ImageIntent with all scoring signals pre-computed.
    """
    chunks = retrieved_chunks or []
    effective_question = question
    if conversation_context is not None:
        rq = getattr(conversation_context, "retrieval_query", None) or ""
        if rq.strip():
            effective_question = rq.strip()

    core_concept = _extract_core_concept(effective_question)
    required_terms = _extract_required_terms(core_concept, effective_question)
    supporting_terms = _extract_supporting_terms(core_concept, required_terms, chunks)
    negative_terms = _extract_negative_terms(core_concept, required_terms, chunks)
    query_type = _classify_query_type(effective_question)
    preferred_types, excluded_types = _get_type_preferences(effective_question, query_type)
    preferred_content_kinds = _get_content_kind_preferences(effective_question, query_type)
    referenced_asset_number, referenced_asset_kind = _extract_referenced_asset(effective_question)

    if query_type == "table_request" and "table" not in preferred_types:
        preferred_types.insert(0, "table")
    if query_type == "formula_request" and "formula" not in preferred_types:
        preferred_types.insert(0, "formula")
    if query_type == "comparison":
        for t in ("table", "chart"):
            if t not in preferred_types:
                preferred_types.append(t)

    # Broad atmospheric definition queries ("what is weather?") should not pull
    # instruments/AWS — those are taught in later measurement sections.
    # Exception: measurement-centric concepts like "precipitation" and "rainfall"
    # ARE taught via their measuring instruments (rain gauge, barometer), so
    # "instrument" must NOT be excluded for those concepts.
    cc_lower = core_concept.lower()
    if (
        query_type == "concept_definition"
        and cc_lower in _BROAD_DEFINITION_CORES
        and cc_lower not in _MEASUREMENT_CONCEPTS
    ):
        if not re.search(
            r"\b(station|aws|instrument|sensor|gauge|anemometer|meteorological)\b",
            effective_question,
            re.I,
        ):
            for t in ("weather_station", "instrument"):
                if t not in excluded_types:
                    excluded_types.append(t)

    # Measurement definitions prefer instrument / diagram teaching figures.
    if cc_lower in _MEASUREMENT_CONCEPTS or any(
        m in cc_lower for m in _MEASUREMENT_CONCEPTS if " " in m
    ):
        for t in ("instrument", "diagram"):
            if t not in preferred_types:
                preferred_types.append(t)

    # Section tokens from RAG metadata
    section_parts: list[str] = []
    for d in chunks:
        meta = getattr(d, "metadata", None) or {}
        hint = meta.get("section_hint") or meta.get("content_label") or ""
        if hint:
            section_parts.append(str(hint))
    rag_section_tokens = _tokenize(" ".join(section_parts)) if section_parts else frozenset()

    from app.services.image_service.symbolic_image_filters import extract_educational_entities

    entities = extract_educational_entities(effective_question, core_concept)
    if conversation_context is not None:
        for ent in getattr(conversation_context, "inherited_entities", []) or []:
            if ent and ent not in entities:
                entities.append(ent)

    # Include distinctive alias tokens so Level-3 / tag overlap can fire on
    # "rain gauge" captions when the student asked about precipitation.
    concept_tokens = _tokenize(core_concept) | _tokenize(" ".join(required_terms))

    return ImageIntent(
        query=effective_question,
        core_concept=core_concept,
        required_terms=required_terms,
        supporting_terms=supporting_terms,
        negative_terms=negative_terms,
        query_type=query_type,
        preferred_types=preferred_types,
        excluded_types=excluded_types,
        preferred_content_kinds=preferred_content_kinds,
        referenced_asset_number=referenced_asset_number,
        referenced_asset_kind=referenced_asset_kind,
        concept_tokens=concept_tokens,
        entities=entities,
        rag_section_tokens=rag_section_tokens,
        requested_visuals=(
            bool(_IMAGE_REQUEST_RE.search(effective_question))
            or bool(referenced_asset_number)
            or is_chapter_figure_list_ask(effective_question)
            or _context_requires_visuals(conversation_context)
        ),
    )


def _context_requires_visuals(conversation_context: Any | None) -> bool:
    if conversation_context is None:
        return False
    try:
        from app.services.conversation_context import VisualIntent

        return conversation_context.visual_intent == VisualIntent.REQUIRED_VISUALS
    except Exception:
        return False
