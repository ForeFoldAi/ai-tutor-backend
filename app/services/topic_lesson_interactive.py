"""Resolve science labs and math visuals for a topic-lesson teaching step.

Used by text AI Tutor and Voice when a planned step includes ``interactive``.
Reuses the same catalogs as free Q&A so lesson panels stay consistent.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


def resolve_lesson_interactive(
    *,
    kind: str,
    query: str,
    class_level: str = "",
    subject_name: str = "",
    experiment_type: str | None = None,
    topic_key: str | None = None,
) -> dict[str, Any]:
    """Return ``{math_lesson|science_experiment: panel|null}`` for a lesson step."""
    q = (query or "").strip()
    k = (kind or "").strip().lower()
    if not q or k not in ("science_experiment", "math_lesson"):
        return {"math_lesson": None, "science_experiment": None}

    if k == "science_experiment":
        return {"math_lesson": None, "science_experiment": _science_panel(q, class_level, experiment_type)}
    return {"science_experiment": None, "math_lesson": _math_panel(q, class_level, subject_name, topic_key)}


# Weak / generic labs mislead students in a topic lesson (e.g. "Science idea" factor sliders).
_WEAK_SCIENCE_TYPES = frozenset({"", "generic", "concept-explorer"})


def _science_exp_type(panel: dict | None) -> str:
    if not isinstance(panel, dict):
        return ""
    exp = panel.get("experiment") if isinstance(panel.get("experiment"), dict) else {}
    return str((exp or {}).get("experimentType") or "").strip().lower()


def _science_panel(query: str, class_level: str, experiment_type: str | None) -> dict | None:
    try:
        from app.services.science_experiment.experiment_catalog import match_science_experiment
        from app.services.science_experiment.visual_catalog import build_for_type

        # Prefer an explicit catalog type from the planner when it is a real lab.
        wanted = (experiment_type or "").strip().lower()
        if wanted and wanted not in _WEAK_SCIENCE_TYPES:
            try:
                panel = build_for_type(wanted, class_level)
                if panel and _science_exp_type(panel) not in _WEAK_SCIENCE_TYPES:
                    return panel
            except Exception:
                pass

        catalog = match_science_experiment(query, class_level)
        if experiment_type and isinstance(catalog, dict):
            exp = catalog.get("experiment") if isinstance(catalog.get("experiment"), dict) else {}
            if exp and not exp.get("experimentType"):
                exp = {**exp, "experimentType": experiment_type}
                catalog = {**catalog, "experiment": exp}
        if catalog and catalog.get("experiment") and _science_exp_type(catalog) not in _WEAK_SCIENCE_TYPES:
            return catalog
        # Better no panel than a misleading generic "Science idea" lab.
        return None
    except Exception as exc:
        logger.warning("[LESSON] science interactive failed: %s", exc)
        return None


def _math_panel(query: str, class_level: str, subject_name: str, topic_key: str | None) -> dict | None:
    try:
        from app.services.math_lesson.service import _seed_sliders_from_question
        from app.services.math_lesson.visual_catalog import match_query_topic_visualization

        # Only a visual the words really name. The class default (a line-graph explorer for
        # Class 8) on a step about consecutive numbers confuses more than no visual at all.
        _ = subject_name
        # The tutor sends "query — step title — topic title". Match on what the step asked for:
        # a title like "Breaking Even: Algebraic Expressions" alone opened (a + b)² tiles.
        asked = query.split(" — ")[0]
        hit = match_query_topic_visualization(asked, class_level=class_level)
        if not hit and topic_key:
            hit = match_query_topic_visualization(topic_key, class_level=class_level)
        if not hit:
            return None
        # Same as free Q&A: open rhombus/square/… (and seed numbers) from the step text,
        # not the catalog default (Trapezium).
        seed = " ".join(part for part in (query, topic_key) if (part or "").strip())
        return _seed_sliders_from_question(hit, seed) or hit
    except Exception as exc:
        logger.warning("[LESSON] math interactive failed: %s", exc)
        return None


def drop_unmatched_interactives(plan: dict, topic_title: str, class_level: str, subject_name: str) -> dict:
    """Remove a step's lab or visual when nothing in the catalog fits it.

    The tutor says "use the math visual on your screen" for any step that has one, so it must
    go from the step itself, not only fail to open. The saved plan is left as it is: a visual
    added to the catalog later shows up by itself.
    """
    steps = []
    for st in plan.get("steps") or []:
        want = st.get("interactive")
        if want:
            # The words the tutor sends when it opens the panel (currentInteractive in topic-lesson.ts).
            parts = [str(p or "").strip() for p in (want.get("query"), st.get("title"), topic_title)]
            found = resolve_lesson_interactive(
                kind=want.get("kind") or "",
                query=" — ".join(dict.fromkeys(p for p in parts if p)),
                class_level=class_level,
                subject_name=subject_name,
                experiment_type=want.get("experimentType"),
                topic_key=want.get("topicKey"),
            )
            if not any(found.values()):
                st = {k: v for k, v in st.items() if k != "interactive"}
        steps.append(st)
    return {**plan, "steps": steps}
