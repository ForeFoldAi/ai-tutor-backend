"""Interactive science experiment prompt, detection, and JSON extraction."""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Any

from app.services.science_experiment.fallbacks import (
    _GENERIC_TYPES,
    build_fallback_science_experiment,
    merge_catalog_experiment,
)
from app.services.science_experiment.schemas import ScienceExperiment

logger = logging.getLogger(__name__)

_SCIENCE_EXPERIMENT_FENCE_RE = re.compile(
    r"```(?:science-experiment|science-lesson|json:science-experiment|science_experiment|science_lesson)\s*\n([\s\S]*?)```",
    re.IGNORECASE,
)

_INCOMPLETE_SCIENCE_EXPERIMENT_RE = re.compile(
    r"\n?```(?:science-experiment|science-lesson|json:science-experiment|science_experiment|science_lesson)\s*\n[\s\S]*$",
    re.IGNORECASE,
)

# Real-world handling verbs without simulation framing → strip procedure to safe catalog copy.
_UNSAFE_PROCEDURE_RE = re.compile(
    r"\b(pour|light\s+the|heat\s+over|mix\s+acid|taste|swallow|inhale)\b",
    re.I,
)
_SIM_FRAME_RE = re.compile(r"\b(simulation|virtual|on[\s-]?screen|in\s+this\s+lab\s+view)\b", re.I)

_MARKDOWN_FENCE_RE = re.compile(r"```markdown\s*\n([\s\S]*?)```", re.IGNORECASE)

_SKIP_TYPES = frozenset({
    "greeting", "affirmation", "personal-response", "one-word", "brief",
    # "factual" intentionally NOT skipped — Health/Science teaching Qs often
    # classify as factual; appendix + finalize still need to run.
})

_EXPLICIT_EXPERIMENT_RE = re.compile(
    r"\b("
    r"experiment|hands[\s-]?on|virtual\s+lab|lab\s+activity|"
    r"simulate|interactive|demonstrat|observe\s+in\s+(?:a\s+)?lab|"
    r"try\s+this\s+at\s+home|build\s+a\s+circuit|set\s+up\s+(?:an?\s+)?(?:experiment|circuit)"
    r")\b",
    re.I,
)

_SCIENCE_EXPERIMENT_APPENDIX = """\
INTERACTIVE SCIENCE LAB (MANDATORY for science answers — append after prose):

Choose subject: physics | chemistry | biology | evs
Choose kind: concept (understand) | experiment (virtual guided lab). Prefer experiment when the student says show/test/demonstrate/experiment.

THREE SYNCHRONIZED VIEWS (always):
1. realWorld — "What you see"
2. microscopic — "What's inside" (particles/cells/charges)
3. scientific — "Why it happens" (+ equation when useful)

SAFETY (non-negotiable):
- Every lab is a VIRTUAL on-screen simulation. Procedure steps must say "In this simulation…"
- Never give real hazardous handling, dosages, or "do this at home with chemicals/flames".
- Adolescence / reproduction topics: factual NCERT tone only; use life-cycle-animator or human-body-basics — never graphic.
- Disease / natural disasters: factual, non-dramatized.

RULES:
- Full tutor answer FIRST, then ONE ```science-experiment``` JSON block (valid + closed).
- Do NOT wrap the answer in ```markdown fences.
- Use catalog experimentType exactly when a catalog hint is provided.
- Prefer ontology types: plant-anatomy-lab, circuit-builder, acid-base-indicator-lab,
  states-of-matter-lab, motion-grapher, light-optics-bench, cell-structure-3d,
  molecule-builder-3d, atom-structure-3d, sound-wave-lab, force-pressure-lab,
  water-cycle-animator, food-chain-simple, human-body-system-3d, reaction-simulator,
  magnet-field-visualizer, solar-system-3d, periodic-table-explorer, heredity-punnett-lab,
  ecosystem-lab, microscope-lab, energy-transformation-lab, concept-explorer, …

Worked concept (2D food chain):
```science-experiment
{"conceptName":"Food chain","classLevel":"Class 5","subject":"biology","kind":"concept","learningObjective":"Trace energy flow","conceptExplanation":"Energy moves from producers to consumers.","experiment":{"experimentType":"food-chain-simple","title":"Food chain steps","description":"Step through sun→plant→deer→tiger","gradeTier":"primary","subject":"biology","kind":"concept","threeViews":{"realWorld":{"title":"Chain","description":"Living things linked by who eats whom"},"microscopic":{"title":"Energy","description":"Energy packets move along arrows"},"scientific":{"title":"Idea","description":"Producers make food; consumers eat","equation":""}},"sliders":[{"id":"level","label":"Chain step","min":0,"max":3,"step":1,"default":0}],"buttons":[{"id":"animate","label":"Play","action":"animate"},{"id":"reset","label":"Reset","action":"reset"}],"safetyNotes":[],"procedure":[],"hypothesisPrompt":"What happens if plants disappear?"},"guidedExploration":["Move the chain step","Explain each arrow"]}
```


Always include sliders AND threeViews. Use ▶ Play via animate button."""


# "explicit" (default): a lab panel only when the student asks to see / try / simulate
# something. Live testing showed the same lab on almost every science answer (and ~8k
# characters of lab spec in every prompt, crowding out the textbook). "auto" = old behaviour.
_LAB_MODE = os.environ.get("SCIENCE_LAB_MODE", "explicit").strip().lower()

_WANTS_LAB_RE = re.compile(
    r"\b("
    r"show\s+me|let\s+me\s+see|can\s+i\s+see|visuali[sz]e|animation|animate|simulat\w*|"
    r"try\s+it|play\s+with|lab|activity|experiment|demonstrat\w*|hands[\s-]?on|interactive|"
    r"model\s+of|diagram|how\s+does\s+(?:it|this|that|a|an|the)?\s*\w+\s+work"
    r")\b",
    re.I,
)


def wants_science_lab(query: str) -> bool:
    """The student asked to see, try or simulate something — or is working a numeric problem,
    where sliders over the same quantities genuinely help."""
    q = query or ""
    if _WANTS_LAB_RE.search(q):
        return True
    if re.search(r"\b(calculate|compute|work\s+out|find\s+the)\b", q, re.I) and re.search(r"\d", q):
        return True
    # A numeric problem ("block 40 N, areas 200 and 100") — sliders over those quantities help.
    return len(re.findall(r"\d+(?:\.\d+)?", q)) >= 2


def should_use_interactive_science_experiment(
    *,
    subject_name: str,
    answer_type: str,
    query: str,
    heading_scope: Any | None = None,
    class_level: str = "",
) -> bool:
    if not _is_science_subject(subject_name):
        return False
    if not (query or "").strip():
        return False
    if answer_type in _SKIP_TYPES:
        return False
    # Chapter meta asks (topic list / whole-chapter overview) are inventories — not labs.
    from app.modules.student_learning.topic_progress import is_chapter_topics_list_query
    from app.services.chapter_scope import is_gap_check_query
    from app.services.conversation_intent_classifier import FollowupType, classify_followup_regex
    from app.services.voice_chapter_vocab import is_chapter_overview_request

    if (
        is_chapter_topics_list_query(query)
        or is_chapter_overview_request(query)
        or is_gap_check_query(query)
    ):
        return False
    # Confused / "explain simply" turns need plain prose — no lab JSON.
    act = classify_followup_regex(query)
    if act in (FollowupType.SIMPLIFY, FollowupType.CLARIFICATION):
        return False
    if re.search(
        r"\b(confus(?:ed|ing)|i\s+don'?t\s+get|still\s+stuck|explain\s+like|"
        r"keep\s+forgetting|what\s+is\s+that)\b",
        query or "",
        re.I,
    ):
        return False
    from app.services.section_heading import HeadingScope

    if isinstance(heading_scope, HeadingScope) and heading_scope.is_main_section:
        return False

    if _EXPLICIT_EXPERIMENT_RE.search(query):
        return True
    if _LAB_MODE != "auto":
        return wants_science_lab(query)

    from app.services.science_experiment.experiment_catalog import match_science_experiment
    from app.services.science_experiment.topic_ontology import pick_ontology_topic

    if pick_ontology_topic(query, class_level) is not None:
        return True

    catalog = match_science_experiment(query, class_level)
    exp_type = str((catalog.get("experiment") or {}).get("experimentType") or "")
    if exp_type not in _GENERIC_TYPES and exp_type != "concept-explorer":
        return True
    # Soft teach: any real science question (≥4 tokens) still gets the appendix;
    # finalize suppresses pure concept-explorer when affinity is empty.
    return len((query or "").split()) >= 4


def _is_science_subject(subject_name: str) -> bool:
    s = (subject_name or "").lower()
    keywords = ("science", "physics", "chemistry", "biology", "evs", "environmental")
    return any(kw in s for kw in keywords)


def get_experiment_appendix_prompt() -> str:
    return _SCIENCE_EXPERIMENT_APPENDIX


def _lint_procedure_safety(experiment: dict[str, Any]) -> dict[str, Any]:
    """Ensure procedure steps are framed as virtual simulation."""
    exp = experiment.get("experiment")
    if not isinstance(exp, dict):
        return experiment
    out = dict(experiment)
    exp2 = dict(exp)
    cleaned_proc = []
    for step in exp2.get("procedure") or []:
        text = str(step)
        if _UNSAFE_PROCEDURE_RE.search(text) and not _SIM_FRAME_RE.search(text):
            cleaned_proc.append(f"In this simulation: {text}")
        else:
            cleaned_proc.append(text)
    exp2["procedure"] = cleaned_proc
    steps_obj = []
    for step in exp2.get("procedureSteps") or []:
        if not isinstance(step, dict):
            continue
        s = dict(step)
        instr = str(s.get("instruction") or "")
        if _UNSAFE_PROCEDURE_RE.search(instr) and not _SIM_FRAME_RE.search(instr):
            s["instruction"] = f"In this simulation: {instr}"
        steps_obj.append(s)
    if steps_obj:
        exp2["procedureSteps"] = steps_obj
    if exp2.get("kind") == "experiment" and not exp2.get("safetyNotes"):
        exp2["safetyNotes"] = ["This is a virtual simulation — do not try hazardous steps at home."]
    out["experiment"] = exp2
    return out


def clean_tutor_answer_text(answer: str) -> str:
    text = answer or ""
    text = _MARKDOWN_FENCE_RE.sub(r"\1", text)
    text = _INCOMPLETE_SCIENCE_EXPERIMENT_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def finalize_science_answer(
    answer: str,
    query: str,
    *,
    class_level: str = "",
    subject_name: str = "",
    existing_experiment: dict[str, Any] | None = None,
    allow_fallback: bool = True,
    allow_llm_pass2: bool = True,
) -> tuple[str, dict[str, Any] | None]:
    """Extract/build science experiment grounded on the answer; suppress on mismatch."""
    from app.services.interactive_grounding import match_text, resolve_grounded_panel

    clean, experiment = extract_science_experiment_from_answer(answer)
    if experiment is None:
        experiment = existing_experiment
    if not _is_science_subject(subject_name):
        return clean, experiment
    if experiment is None and _LAB_MODE != "auto" and not wants_science_lab(query):
        # Not asked for: no catalog panel and no extra (rate-limited) LLM pass to build one.
        return clean, None
    if not allow_fallback and experiment is None:
        return clean, None
    from app.services.science_experiment.experiment_catalog import query_lab_rule

    rule_matched, rule_type = query_lab_rule(query)
    if rule_matched and rule_type is None:
        # e.g. solubility: no lab shows it, and a states-of-matter lab would mislead.
        return _drop_missing_slider_cues(clean, None), None

    text = match_text(clean, query)
    catalog = build_fallback_science_experiment(text, class_level) if allow_fallback else None
    # The question names its own topic ("particles in solids, liquids and gases"): that lab
    # wins over the model's pick, which followed a side word in its answer ("forces of attraction").
    query_led = False
    if allow_fallback:
        asked = build_fallback_science_experiment(query, class_level)
        asked_type = str((asked.get("experiment") or {}).get("experimentType") or "")
        if asked_type and asked_type not in _GENERIC_TYPES and asked_type != "concept-explorer":
            query_led = True
            if experiment is not None and (experiment.get("experiment") or {}).get("experimentType") != asked_type:
                experiment = None
            catalog = asked
    if experiment is not None and catalog is not None:
        experiment = merge_catalog_experiment(experiment, catalog)

    grounded = resolve_grounded_panel(
        answer=clean,
        query=query,
        kind="science",
        class_level=class_level,
        first_panel=experiment,
        catalog_panel=catalog,
        allow_llm_pass2=allow_llm_pass2 and allow_fallback and not query_led,
        prefer_catalog=query_led,
    )
    if grounded is None and catalog is not None and allow_fallback:
        # Only fail-open when the QUERY itself maps to a real lab type (not when
        # answer prose alone dragged a catalog hit — keeps "What is science?" empty).
        query_catalog = build_fallback_science_experiment(query, class_level)
        exp_type = str((query_catalog.get("experiment") or {}).get("experimentType") or "")
        if exp_type not in _GENERIC_TYPES and exp_type != "concept-explorer":
            grounded = query_catalog
    if rule_matched and rule_type and (grounded or {}).get("experiment", {}).get("experimentType") != rule_type:
        from app.services.interactive_grounding import ground_sliders
        from app.services.science_experiment.visual_catalog import build_for_type

        grounded = ground_sliders(build_for_type(rule_type, class_level), clean)
    if grounded is None:
        return _drop_missing_slider_cues(clean, None), None
    final = _lint_procedure_safety(_tune_defaults(grounded, query))
    return _drop_missing_slider_cues(clean, final), final


# "Try adjusting the "turns" slider in the simulation below…" — fine only when that slider exists.
_SLIDER_CUE_RE = re.compile(
    r"[^.!?\n]*(?:\bsliders?\b|\b(?:simulation|interactive|lab)\s+(?:below|above)\b|\bin\s+the\s+(?:simulation|interactive))[^.!?\n]*[.!?]?",
    re.I,
)
_CUE_VERB_RE = re.compile(r"\b(?:try|use|adjust|change|move|drag|slide|switch|play|watch|see|explore|increase|decrease)\b", re.I)


def _drop_missing_slider_cues(text: str, lesson: dict[str, Any] | None) -> str:
    """Remove sentences that send the student to a lab or slider the panel does not have."""
    exp = (lesson or {}).get("experiment") if isinstance(lesson, dict) else None
    labels: list[str] = []
    if isinstance(exp, dict):
        for sl in exp.get("sliders") or []:
            if isinstance(sl, dict):
                labels.append(f"{sl.get('id') or ''} {sl.get('label') or ''}".lower())

    def keep(m: re.Match[str]) -> str:
        sent = m.group(0)
        if not _CUE_VERB_RE.search(sent):
            return sent
        if not isinstance(exp, dict):
            return ""  # no lab at all: drop "try the simulation below"
        named = re.findall(r"[\"“'‘]([^\"”'’]{2,30})[\"”'’]\s+slider|\b(\w+)\s+slider\b", sent, re.I)
        words = [w.lower() for pair in named for w in pair if w]
        words = [w for w in words if w not in {"the", "a", "this", "each", "every"}]
        if words and not any(any(w in lab for lab in labels) or any(lw in w for lab in labels for lw in lab.split() if len(lw) > 3) for w in words):
            return ""
        return sent

    out = _SLIDER_CUE_RE.sub(keep, text or "")
    out = re.sub(r"[ \t]{2,}", " ", out)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def _tune_defaults(lesson: dict[str, Any], query: str) -> dict[str, Any]:
    """Open the lab on the setup the student asked about (a lens question starts on the lens)."""
    exp = lesson.get("experiment") if isinstance(lesson, dict) else None
    if not isinstance(exp, dict) or exp.get("experimentType") != "light-optics-bench":
        return lesson
    q = (query or "").lower()
    if re.search(r"\blens(es)?\b|convex|focal|magnif", q):
        setup = 2
    elif re.search(r"refract|bend|glass|water|spoon|prism", q):
        setup = 1
    else:
        setup = 0
    for s in exp.get("sliders") or []:
        if isinstance(s, dict) and s.get("id") == "setup":
            s["default"] = setup
    return lesson


def extract_science_experiment_from_answer(answer: str) -> tuple[str, dict[str, Any] | None]:
    clean, experiment = strip_science_experiment_block(answer)
    clean = clean_tutor_answer_text(clean)
    if experiment is None:
        return clean_tutor_answer_text(answer), None
    try:
        validated = ScienceExperiment.model_validate(experiment)
        return clean, validated.model_dump(mode="json")
    except Exception as exc:
        logger.warning("Science experiment validation failed: %s", exc)
        return clean, experiment


def strip_science_experiment_block(answer: str) -> tuple[str, dict[str, Any] | None]:
    text = answer or ""
    match = _SCIENCE_EXPERIMENT_FENCE_RE.search(text)
    if not match:
        # Incomplete / unfenced dump — never leave JSON in student-visible prose.
        text = _INCOMPLETE_SCIENCE_EXPERIMENT_RE.sub("", text)
        text = re.sub(
            r"\n?```(?:science-experiment|science-lesson|json:science-experiment|"
            r"science_experiment|science_lesson)[\s\S]*$",
            "",
            text,
            flags=re.I,
        )
        # Bare JSON object that starts mid-answer after a lab cue.
        text = re.sub(
            r"\n\s*\{\s*\"(?:conceptName|experiment|experimentType)\"[\s\S]*$",
            "",
            text,
        )
        return clean_tutor_answer_text(text), None
    try:
        raw = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        clean = (text[: match.start()] + text[match.end() :]).strip()
        clean = _INCOMPLETE_SCIENCE_EXPERIMENT_RE.sub("", clean)
        return clean_tutor_answer_text(clean), None
    clean = (text[: match.start()] + text[match.end() :]).strip()
    clean = clean_tutor_answer_text(clean)
    return clean, raw if isinstance(raw, dict) else None
