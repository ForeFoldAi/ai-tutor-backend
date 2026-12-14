"""Related textbook image fetch helpers for chat turns."""
from __future__ import annotations

import logging
import re
from typing import Any

from app.config import (
    ENABLE_LLM_IMAGE_SELECT,
    LLM_IMAGE_SELECT_CANDIDATES,
    TOP_RELATED_IMAGES,
)

logger = logging.getLogger(__name__)

# ponytail: relevance floor for fail-open when LLM select returns []; raise if noise returns
_STRONG_RELEVANCE = 80.0
_MAX_CITED_FIGURES = 8


def _log_image_stage(stage: str, images: list[dict]) -> None:
    """Structured per-stage image trace for debugging pipeline leaks."""
    try:
        summary = [
            f"{x.get('file_name') or x.get('image_url', '?')}:"
            f"{(x.get('caption') or '')[:60]}"
            for x in (images or [])
        ]
    except Exception:
        summary = ["<unserializable>"]
    logger.debug("[IMAGE-STAGE] stage=%s count=%d images=%s", stage, len(images or []), summary)


def _image_top_n_for_scope(scope, *, docs: list | None = None) -> int:
    from app.services.section_heading import HeadingScope, subtopics_for_main_section

    if ENABLE_LLM_IMAGE_SELECT:
        return max(TOP_RELATED_IMAGES, LLM_IMAGE_SELECT_CANDIDATES)

    if isinstance(scope, HeadingScope) and scope.is_main_section:
        n = len(subtopics_for_main_section(scope, docs or []))
        if n == 0:
            n = len(scope.child_headings or [])
        return min(12, max(TOP_RELATED_IMAGES, n + 1))
    return TOP_RELATED_IMAGES


def _fetch_related_images(
    scope,
    *,
    collection_name: str,
    chapter_ids: list[str],
    chapter_names: list[str],
    chapter: str,
    query: str,
    docs: list,
    conversation_history: list[dict] | None,
    top_n: int,
) -> list[dict]:
    from app.services.image_service.caption_search import merge_candidates, search_chapter_figures
    from app.services.section_retrieval import related_images_for_heading_scope

    primary = related_images_for_heading_scope(
        scope,
        collection_name=collection_name,
        chapter_ids=chapter_ids,
        chapter_names=chapter_names,
        chapter_single=chapter,
        query=query,
        retrieved_docs=docs,
        conversation_history=conversation_history,
        fallback_top_n=top_n,
    )
    # Page-based retrieval only sees figures near the retrieved text; add the chapter's
    # best caption matches so the right map / diagram / portrait can be picked at all.
    explicit = _explicit_show_image_ask(query)
    extra = search_chapter_figures(query, chapter_ids, explicit=explicit)
    return merge_candidates(primary, extra, explicit=explicit) if extra else primary


def _docs_text(docs: list[Any] | None) -> str:
    parts: list[str] = []
    for d in docs or []:
        t = getattr(d, "page_content", None) or ""
        if t:
            parts.append(t)
    return "\n".join(parts)


def figure_hint_block_from_docs(
    docs: list[Any] | None,
    *,
    chapter_ids: list[str] | None = None,
) -> str:
    """Short prompt block so the tutor only names figures that can be shown.

    Prefer chapter image inventory (extracted, visible assets) over RAG-only mentions so
    the model does not cite Fig. N when no matching image will attach.
    """
    from app.services.image_service.image_intent_extractor import (
        activity_numbers_cited_in_text,
        figure_numbers_cited_in_text,
    )

    docs_text = _docs_text(docs)
    nums = figure_numbers_cited_in_text(docs_text)[:8]
    acts = activity_numbers_cited_in_text(docs_text)[:8]

    # Keep only figures that have a showable textbook image in this chapter.
    if chapter_ids and nums:
        try:
            found = _db_figures_for_numbers(chapter_ids, nums)
            showable = {str(f.get("figure_number") or "").strip() for f in found}
            nums = [n for n in nums if n in showable]
        except Exception:
            logger.warning("figure hint inventory filter failed", exc_info=True)

    if not nums and not acts:
        return (
            "TEXTBOOK FIGURES: If the student asks to show Fig./Figure N or Activity N, acknowledge "
            "it is being shown — never say you cannot see textbook figures. Do not invent figure or "
            "activity numbers. Name a Fig. N only when you are sure the app can attach its image. "
            "If they ask to list chapter figures, say the figures are shown below "
            "— do not invent a list."
        )
    parts: list[str] = []
    if nums:
        listed = ", ".join(f"Fig. {n}" for n in nums)
        parts.append(f"figures: {listed}")
    if acts:
        listed_acts = ", ".join(f"Activity {n}" for n in acts)
        parts.append(f"activities: {listed_acts}")
    listed_all = "; ".join(parts)
    return (
        f"TEXTBOOK FIGURES / ACTIVITIES IN CONTEXT (app shows matching images automatically): "
        f"{listed_all}. You may name only these — and only when an image can appear with your reply. "
        "If the student asks to show one of them, "
        "acknowledge briefly — never say you cannot see it. When you name an Activity N, explain "
        "it from the chapter text; its diagram appears below only when the app finds one, so say "
        "\"if the diagram is shown below\" rather than claiming it is on screen, and do not send them "
        "to the book for the picture. Do not invent other figure or activity numbers. "
        "If they ask to list chapter figures, say the figures are shown below."
    )


def figure_inventory_text(images: list[dict]) -> str:
    """Deterministic short list for chapter figure inventory asks."""
    if not images:
        return "I couldn't find textbook figures for this chapter right now."
    lines = ["Here are the textbook figures from this chapter:"]
    for im in images:
        num = str(im.get("figure_number") or "").strip()
        cap = (im.get("caption") or "").strip()
        if num and cap:
            lines.append(f"Fig. {num} — {cap}")
        elif num:
            lines.append(f"Fig. {num}")
        elif cap:
            lines.append(cap)
    lines.append("The matching images are shown below.")
    return "\n".join(lines)


def _match_cited(
    cited: list[str],
    candidates: list[dict],
) -> list[dict]:
    by_num: dict[str, dict] = {}
    for c in candidates:
        num = str(c.get("figure_number") or "").strip()
        if num and num not in by_num:
            by_num[num] = c
    return [by_num[n] for n in cited if n in by_num]


def _prefer_cited_figure_candidates(
    question: str,
    answer: str,
    candidates: list[dict],
    *,
    retrieved_docs: list[Any] | None = None,
    rag_short_circuit: bool = True,
) -> list[dict] | None:
    """Prefer Fig N cites on ranked candidates: question → RAG → answer (trusted).

    rag_short_circuit=False: a figure merely mentioned in retrieved passages is not
    returned on its own (it may be unrelated to the answer); RAG cites still mark
    answer cites as trusted.
    """
    from app.services.image_service.image_intent_extractor import figure_numbers_cited_in_text

    if not candidates:
        return None

    q_cited = figure_numbers_cited_in_text(question)
    hit = _match_cited(q_cited, candidates)
    if hit:
        return hit

    rag_cited = figure_numbers_cited_in_text(_docs_text(retrieved_docs))
    if rag_short_circuit:
        hit = _match_cited(rag_cited, candidates)
        if hit:
            return hit

    a_cited = figure_numbers_cited_in_text(answer)
    if not a_cited:
        return None
    rag_set = set(rag_cited)
    trusted: list[str] = []
    by_num = {
        str(c.get("figure_number") or "").strip(): c
        for c in candidates
        if c.get("figure_number")
    }
    for n in a_cited:
        c = by_num.get(n)
        if not c:
            continue
        if n in rag_set or float(c.get("relevance") or 0) >= _STRONG_RELEVANCE:
            trusted.append(n)
    return _match_cited(trusted, candidates) or None


def _rag_cited_first(candidates: list[dict], retrieved_docs: list[Any] | None) -> list[dict]:
    """Figures cited in the retrieved passages go to the front of the LLM pool."""
    from app.services.image_service.image_intent_extractor import figure_numbers_cited_in_text

    cited = set(figure_numbers_cited_in_text(_docs_text(retrieved_docs)))
    if not cited:
        return list(candidates)
    first = [c for c in candidates if str(c.get("figure_number") or "").strip() in cited]
    rest = [c for c in candidates if str(c.get("figure_number") or "").strip() not in cited]
    return first + rest


def _db_figures_for_numbers(
    chapter_ids: list[str] | None,
    numbers: list[str],
) -> list[dict]:
    if not chapter_ids or not numbers:
        return []
    from app.services.image_service.textbook_image_retrieval import chapter_figures_by_number

    return chapter_figures_by_number(
        chapter_ids,
        numbers,
        max_n=min(_MAX_CITED_FIGURES, max(1, len(numbers))),
    )


def _chapter_figure_prefixes(chapter_ids: list[str] | None) -> set[str]:
    from app.services.image_service.textbook_image_retrieval import chapter_figure_number_prefixes

    return chapter_figure_number_prefixes(chapter_ids)


def _db_activities_for_numbers(
    chapter_ids: list[str] | None,
    numbers: list[str],
) -> list[dict]:
    if not chapter_ids or not numbers:
        return []
    from app.services.image_service.textbook_image_retrieval import chapter_activities_by_number

    return chapter_activities_by_number(
        chapter_ids,
        numbers,
        max_n=min(_MAX_CITED_FIGURES, max(1, len(numbers))),
    )


def _merge_cited_image_rows(*batches: list[dict]) -> list[dict]:
    """Dedupe by url / file_name while preserving cite order."""
    out: list[dict] = []
    seen: set[str] = set()
    for batch in batches:
        for row in batch or []:
            key = str(row.get("url") or row.get("file_name") or id(row))
            if key in seen:
                continue
            seen.add(key)
            out.append(row)
            if len(out) >= _MAX_CITED_FIGURES:
                return out
    return out


def requested_figure_prompt_block(numbers: list[str], found: list[dict]) -> str:
    """Ground the answer in the figure the student asked for: real caption and page, already on screen.

    Without it the model said "I can't generate images" and invented a page number.
    """
    if not numbers:
        return ""
    by_num = {str(f.get("figure_number") or "").strip(): f for f in found}
    lines = ["STUDENT ASKED FOR A TEXTBOOK FIGURE."]
    for n in numbers:
        f = by_num.get(n)
        if not f:
            lines.append(
                f"Fig. {n} is not in this chapter's textbook. Say so plainly and offer the closest "
                "topic instead — do not describe or invent it."
            )
            continue
        detail = f"Fig. {n} — \"{(f.get('caption') or '').strip()}\" (textbook page {f.get('page')})"
        about = (f.get("visual_description") or f.get("figure_context") or "").strip()
        if about:
            detail += f". What it shows: {about[:240]}"
        lines.append(detail + ".")
    if found:
        pages = ", ".join(str(f.get("page")) for f in found)
        lines.append(
            "The app is showing these figures with your reply. Introduce the figure naturally by its "
            "number (\"Here's Fig. 3.9 …\") — don't say it is displayed on their screen — then "
            "briefly explain what it shows using only the details above and the "
            f"chapter context. If you mention a page, use exactly: {pages}. Never say you cannot "
            "show, find or generate images, and never send them to look it up elsewhere."
        )
    return "\n".join(lines)


def requested_activity_prompt_block(numbers: list[str], found: list[dict]) -> str:
    """Ground the reply in the Activity diagram already shown on the student's screen."""
    if not numbers:
        return ""
    by_num = {str(f.get("activity_number") or "").strip(): f for f in found}
    lines = ["STUDENT ASKED FOR A TEXTBOOK ACTIVITY."]
    for n in numbers:
        f = by_num.get(n)
        if not f:
            lines.append(
                f"Activity {n} is not in this chapter's textbook images. Say so plainly and "
                "describe the activity from chapter context only — do not invent a diagram."
            )
            continue
        detail = (
            f"Activity {n} — \"{(f.get('caption') or '').strip()}\" "
            f"(textbook page {f.get('page')})"
        )
        about = (f.get("visual_description") or f.get("figure_context") or "").strip()
        if about:
            detail += f". What it shows: {about[:240]}"
        lines.append(detail + ".")
    if found:
        pages = ", ".join(str(f.get("page")) for f in found)
        lines.append(
            "These activity diagrams are ALREADY DISPLAYED on the student's screen right now. "
            "Say it is on their screen, then walk through the activity in plain words using only "
            "the details above and the chapter context — do not assume they have the book open. "
            f"If you mention a page, use exactly: {pages}. Never say you cannot show, find or "
            "generate images, and never send them to look it up elsewhere."
        )
    return "\n".join(lines)


def _strong_relevance_fallback(candidates: list[dict]) -> list[dict]:
    strong = [
        c for c in candidates if float(c.get("relevance") or 0) >= _STRONG_RELEVANCE
    ]
    if not strong:
        return []
    strong.sort(key=lambda c: float(c.get("relevance") or 0), reverse=True)
    return strong[: max(1, TOP_RELATED_IMAGES)]


def _any_candidate_fallback(candidates: list[dict]) -> list[dict]:
    """Soft fail-open when the student explicitly asked to see a figure."""
    if not candidates:
        return []
    ranked = sorted(
        candidates, key=lambda c: float(c.get("relevance") or 0), reverse=True
    )
    return ranked[: max(1, TOP_RELATED_IMAGES)]


def _explicit_show_image_ask(question: str) -> bool:
    from app.services.chapter_scope import is_image_follow_up_request
    from app.services.image_service.image_intent_extractor import (
        _IMAGE_REQUEST_RE,
        is_chapter_figure_list_ask,
    )

    q = question or ""
    if (
        is_image_follow_up_request(q)
        or _IMAGE_REQUEST_RE.search(q)
        or is_chapter_figure_list_ask(q)
    ):
        return True
    return bool(
        re.search(
            r"\b(?:show|see|display|open|bring|get|fetch)\b.{0,48}\b"
            r"(?:images?|pictures?|figures?|diagrams?|maps?|illustrations?)\b",
            q,
            re.I,
        )
    )


async def _select_related_images_for_answer(
    question: str,
    answer: str,
    candidates: list[dict],
    *,
    retrieved_docs: list[Any] | None = None,
    chapter_ids: list[str] | None = None,
) -> list[dict]:
    """Final figure pick, minus crops that are mostly printed page text."""
    import asyncio

    from app.services.image_service.image_intent_extractor import figure_numbers_cited_in_text
    from app.services.image_service.text_heavy import drop_text_heavy

    picked = await _select_related_images_core(
        question, answer, candidates, retrieved_docs=retrieved_docs, chapter_ids=chapter_ids
    )
    if not picked:
        return picked
    # Figures the student asked for or the answer names stay, even if they are text-heavy.
    asked = set(figure_numbers_cited_in_text(question or "")) | set(
        figure_numbers_cited_in_text(answer or "")
    )
    try:
        return await asyncio.wait_for(
            asyncio.to_thread(drop_text_heavy, picked, keep_figures=asked), timeout=4.0
        )
    except Exception:
        return picked


async def _select_related_images_core(
    question: str,
    answer: str,
    candidates: list[dict],
    *,
    retrieved_docs: list[Any] | None = None,
    chapter_ids: list[str] | None = None,
) -> list[dict]:
    """Prefer exact Fig N / Activity N (DB) / list-ask catalog; else candidates + LLM pick."""
    from app.services.image_service.image_intent_extractor import (
        activity_numbers_cited_in_text,
        figure_numbers_cited_in_text,
        is_chapter_figure_list_ask,
    )

    if is_chapter_figure_list_ask(question) and chapter_ids:
        from app.services.image_service.textbook_image_retrieval import (
            chapter_figures_catalog,
        )

        catalog = chapter_figures_catalog(chapter_ids)
        if catalog:
            _log_image_stage("chapter_figure_catalog", catalog)
            return catalog

    q_cited = figure_numbers_cited_in_text(question)
    a_cited = figure_numbers_cited_in_text(answer)
    q_acts = activity_numbers_cited_in_text(question)
    a_acts = activity_numbers_cited_in_text(answer)

    # Exact Fig N / Activity N asks / answer cites are returned alone: padding them with
    # ranked candidates shows figures the answer never talks about.
    if chapter_ids and (q_cited or q_acts):
        found = _merge_cited_image_rows(
            _db_figures_for_numbers(chapter_ids, q_cited) if q_cited else [],
            _db_activities_for_numbers(chapter_ids, q_acts) if q_acts else [],
        )
        if found:
            _log_image_stage("question_fig_activity_db", found)
            return found[:_MAX_CITED_FIGURES]

    if chapter_ids and (a_cited or a_acts):
        found = _merge_cited_image_rows(
            _db_figures_for_numbers(chapter_ids, a_cited) if a_cited else [],
            _db_activities_for_numbers(chapter_ids, a_acts) if a_acts else [],
        )
        if found:
            _log_image_stage("answer_fig_activity_db", found)
            return found[:_MAX_CITED_FIGURES]

    cited = _prefer_cited_figure_candidates(
        question,
        answer,
        candidates,
        retrieved_docs=retrieved_docs,
        rag_short_circuit=not ENABLE_LLM_IMAGE_SELECT,
    )
    if cited:
        _log_image_stage("cited_figure_short_circuit", cited)
        return cited[: max(1, TOP_RELATED_IMAGES)]
    if not ENABLE_LLM_IMAGE_SELECT:
        if _explicit_show_image_ask(question) and candidates:
            picked = _strong_relevance_fallback(candidates) or _any_candidate_fallback(
                candidates
            )
            _log_image_stage("explicit_show_no_llm", picked)
            return picked
        return candidates
    from app.services.image_service.llm_image_select import select_images_for_qa_status

    pool = _rag_cited_first(candidates, retrieved_docs)
    selected, decided = await select_images_for_qa_status(question, answer, pool)
    if selected:
        _log_image_stage("llm_select", selected)
        return selected
    if decided:
        # The LLM saw the answer and judged no candidate depicts it — don't override
        # that with heuristic picks.
        _log_image_stage("llm_select_none_fit", [])
        return []
    fallback = _strong_relevance_fallback(candidates)
    if fallback:
        _log_image_stage("llm_select_fail_open", fallback)
        return fallback
    if _explicit_show_image_ask(question):
        soft = _any_candidate_fallback(candidates)
        if soft:
            _log_image_stage("explicit_show_soft_fail_open", soft)
        return soft
    return []


_FIG_CITE_PHRASE = (
    r"fig(?:ure)?s?\.?\s*(?:no\.?|number|#)?\s*[-–:]?\s*{num}(?![\d.]*\d)(?:\s*\([a-z]\))?"
)


def scrub_unknown_figure_cites(
    answer: str,
    chapter_ids: list[str] | None,
    *,
    question: str = "",
    attached_numbers: list[str] | set[str] | None = None,
) -> str:
    """Drop Fig. N cites that will not (or did not) get a matching image card.

    The model sometimes names a figure from another chapter, invents a number, or cites a
    real chapter figure whose image was never extracted. Leaving those names in prose while
    fewer images attach confuses the student (e.g. "Figs. 2.3, 2.12, and 2.16" with only two
    cards). Scrub any cite that is not showable — unless the student asked for that figure
    ("Fig. 2.7 is not in this chapter" stays as the honest reply).

    When *attached_numbers* is provided (post image-select), that set is the allow-list so
    text stays in sync with the images actually emitted.
    """
    from app.services.image_service.image_intent_extractor import figure_numbers_cited_in_text

    text = answer or ""
    # A figure the student asked for stays: "Fig. 2.7 is not in this chapter" is the honest reply.
    asked = set(figure_numbers_cited_in_text(question or ""))
    cited = [n for n in figure_numbers_cited_in_text(text) if n not in asked]
    if not cited:
        return text

    if attached_numbers is not None:
        known = {str(n).strip() for n in attached_numbers if str(n).strip()}
    else:
        if not chapter_ids:
            return text
        try:
            found = _db_figures_for_numbers(chapter_ids, cited)
        except Exception:
            logger.warning("figure cite check failed", exc_info=True)
            return text
        known = {str(f.get("figure_number") or "").strip() for f in found}

    unknown = [n for n in cited if n not in known]
    if not unknown:
        return text

    from app.services.image_service.image_intent_extractor import _FIG_NUM_RE, _FIG_REF_QUERY_RE

    def _trim_list(m: re.Match) -> str:
        """'Figs. 1.7 and 2.9' → 'Fig. 1.7' when only 1.7 is showable."""
        nums = _FIG_NUM_RE.findall(m.group(1))
        if len(nums) < 2:
            return m.group(0)
        keep = [n for n in nums if n in known]
        if not keep:
            return f"Fig. {nums[0]}"  # removed by the single-number rules below
        if len(keep) == 1:
            return f"Fig. {keep[0]}"
        return "Figs. " + ", ".join(keep[:-1]) + f" and {keep[-1]}"

    text = _FIG_REF_QUERY_RE.sub(_trim_list, text)
    for n in unknown:
        phrase = _FIG_CITE_PHRASE.format(num=re.escape(n))
        # "(see Fig. 2.7)" / "(Fig. 2.7)" → gone
        text = re.sub(rf"\s*\(\s*(?:see\s+|refer\s+to\s+)?{phrase}\s*\)", "", text, flags=re.I)
        # "Check figure no 2.7 to see …" / "Look at Fig. 2.7." → whole clause gone
        text = re.sub(
            rf"(?:^|(?<=[.!?]\s))\s*(?:please\s+)?(?:check|see|look\s+at|refer\s+to|observe)\s+"
            rf"(?:the\s+)?{phrase}[^.!?\n]*[.!?]?",
            "",
            text,
            flags=re.I | re.M,
        )
        # Any other mention: "as shown in Figure 2.7" → "as shown in your textbook"
        text = re.sub(phrase, "your textbook", text, flags=re.I)
        text = re.sub(
            r"(^|[.!?]\s+)your textbook", lambda m: m.group(1) + "Your textbook", text, flags=re.M
        )
    logger.info("Scrubbed figure cites without showable image: %s", unknown)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def attached_figure_numbers(images: list[dict] | None) -> list[str]:
    """Ordered unique figure_number values from emitted related_images rows."""
    out: list[str] = []
    for im in images or []:
        n = str(im.get("figure_number") or "").strip()
        if n and n not in out:
            out.append(n)
    return out
