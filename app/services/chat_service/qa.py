"""Public chapter-aware QA entrypoints (sync-style async + stream)."""
from __future__ import annotations

import asyncio
import os
import logging
import re
from collections.abc import Awaitable, Callable
from typing import Any, AsyncIterator

from app.core.student_messages import ANSWER_NOT_IN_CHAPTER, CHAT_LLM_BUSY

VOICE_RETRY_LINE = "Sorry, I couldn't get that answer ready just now. Could you ask me again in a moment?"
BRIDGE_LEAD = "This isn't in your chapter, but here's the short answer."
_BRIDGE_LEAD_ECHO_RE = re.compile(
    r"^\s*this\s+isn['’]?t\s+in\s+your\s+chapter,?\s*but(?:\s+here['’]?s\s+the\s+short\s+answer)?\s*[.:,]?\s*",
    re.I,
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _strip_bridge_lead(text: str) -> str:
    return _BRIDGE_LEAD_ECHO_RE.sub("", text, count=1)


# Mid-answer repeats of the bridge lead ("…14. This isn't in your chapter, but it…").
_BRIDGE_REPEAT_RE = re.compile(
    r"\s*this\s+isn['’]?t\s+in\s+your\s+chapter,?\s*but(?:\s+here['’]?s\s+the\s+short\s+answer)?\s*[.:,]?\s*",
    re.I,
)


class _PhraseDropper:
    """Remove a phrase from a token stream, holding back just enough text to catch it
    when it is split across tokens."""

    def __init__(self, pattern: re.Pattern[str], hold: int = 64) -> None:
        self._re, self._hold, self._buf = pattern, hold, ""

    def _clean(self, text: str) -> str:
        if not self._re.search(text):
            return text
        text = self._re.sub(lambda m: " " if m.start() > 0 else "", text)
        # "…itself. it uses" -> "…itself. It uses" where the phrase was cut out.
        return re.sub(r"([.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)

    def feed(self, token: str) -> str:
        self._buf = self._clean(self._buf + token)
        if len(self._buf) <= self._hold:
            return ""
        out, self._buf = self._buf[: -self._hold], self._buf[-self._hold :]
        return out

    def flush(self) -> str:
        out, self._buf = self._clean(self._buf), ""
        return out


# A generic closing check-in ("Does that make sense?", "Does that idea feel clear to you?",
# "Got it?") — prompts ask the model not to, but it keeps doing it; voice repeats it each turn.
_STOCK_CHECKIN_RE = re.compile(
    r"^\s*(?:"
    r"(?:does|did|is|do)\s+(?:that|this|it|everything|all\s+that)\b[^?]{0,70}?"
    r"\b(?:make\s+sense|help|click|clear|easy|okay|ok|feel\s+(?:clear|easy|okay|ok))\b[^?]{0,25}"
    r"|got\s+it|okay|ok|right|make\s+sense|clear|sound\s+good"
    r")\s*\??\s*$",
    re.I,
)


class _StockCheckinTail:
    """Hold back the reply's last sentence; drop it at the end if it is a stock check-in."""

    def __init__(self) -> None:
        self._buf = ""

    def feed(self, token: str) -> str:
        self._buf += token
        # Emit through the last sentence or line end that is followed by more text. Bullets and
        # formulas have no full stop: without the line end the whole list arrived at once.
        m = None
        for m in re.finditer(r"[.!?…](?:[\"'”’)\]]*)\s+|\S[^\S\n]*\n\s*", self._buf):
            pass
        if m is None:
            return ""
        out, self._buf = self._buf[: m.end()], self._buf[m.end():]
        return out

    def flush(self) -> str:
        tail, self._buf = self._buf, ""
        last = tail.strip().splitlines()[-1] if tail.strip() else ""
        if last and len(last) <= 110 and _STOCK_CHECKIN_RE.match(last):
            kept = tail.rstrip()[: len(tail.rstrip()) - len(last)]
            return kept.rstrip() + ("\n" if kept.strip() else "")
        return tail


async def _llm_retrieval_query(
    query: str, history: list[dict] | None, chapter: str, current: str, *, voice: bool = False
) -> str:
    """Standalone search query for a context-dependent follow-up; *current* otherwise."""
    from app.services.chapter_scope import is_gap_check_query
    from app.services.query_rewrite import TIMEOUT_SEC, rewrite_followup
    from app.services.voice_chapter_vocab import is_chapter_overview_request

    if is_chapter_overview_request(query) or is_gap_check_query(query):
        return current
    try:
        # On a call the student is waiting in silence: the word rules take over sooner.
        better = await rewrite_followup(query, history, chapter, timeout=0.9 if voice else TIMEOUT_SEC)
    except Exception:
        return current
    return better or current


_SOURCE_FILLER = frozenset("a an the to of in on at by for and or with from".split())


def sources_from_docs(docs: list, limit: int = 4) -> list[dict]:
    """Distinct textbook sections / pages behind an answer (best-ranked first)."""
    out: list[dict] = []
    seen: set[tuple] = set()
    for d in docs or []:
        meta = getattr(d, "metadata", None) or {}
        num = str(meta.get("section_number") or "").strip()
        title = str(meta.get("section_title") or "").strip()
        try:
            page = int(meta.get("page")) + 1 if meta.get("page") not in (None, "") else None
        except (TypeError, ValueError):
            page = None
        title = "".join(ch for ch in title if ch.isprintable()).strip()
        title = re.sub(r"^(.{3,}?)\s+\1$", r"\1", title, flags=re.I)  # "Figure it Out Figure it Out"
        head = (getattr(d, "page_content", "") or "")[:80].lower()
        if re.search(r"\b(snapshots|summary|key points|let us recapitulate)\b", head):
            # End-of-chapter recap sits after the last section, so it inherits that
            # section's label (e.g. "5.6 Floating and Sinking") — name it for what it is.
            num, title = "", "Chapter summary"
        elif _EXERCISE_CHUNK_RE.search(getattr(d, "page_content", "") or ""):
            num, title = "", "Chapter exercises"
        letters = sum(ch.isalpha() for ch in title)
        if title and (
            len(title) < 4
            or letters < len(title) * 0.5  # a formula line ("1 + 3 + 5 + 7 + 9 = 25"), not a heading
            or not any(w.lower() not in _SOURCE_FILLER for w in title.split())
        ):
            title, num = "", ""  # extraction noise like "5.10 to" (a figure range, not a section)
        key = (num, title.lower()) if (num or title) else ("page", page)
        if key in seen or (not num and not title and page is None):
            continue
        seen.add(key)
        out.append({"section_number": num or None, "section_title": title[:120] or None, "page": page})
        if len(out) >= limit:
            break
    return out

def _first_sentences(text: str, n: int) -> str:
    return " ".join(_SENTENCE_SPLIT_RE.split(text.strip())[:n])


def _least_discussed_first(docs: list, history: list[dict] | None) -> list:
    """Passages sharing the fewest names with what the tutor already said come first."""
    said = " ".join(
        (t.get("content") or "") for t in (history or []) if (t.get("role") or "") == "assistant"
    ).lower()

    def overlap(doc) -> float:
        names = set(re.findall(r"\b[A-Z][a-z]{3,}\b", getattr(doc, "page_content", "") or ""))
        return sum(1 for w in names if w.lower() in said) / len(names) if names else 1.0

    return sorted(docs, key=overlap)
from app.config import (
    CONTEXT_CHAR_BUDGET,
    ENABLE_LLM_IMAGE_SELECT,
    IMAGE_RETRIEVAL_TIMEOUT_SEC,
    LLM_MAX_TOKENS,
    OVERVIEW_CONTEXT_CHAR_BUDGET,
    OVERVIEW_CONTEXT_CHAR_BUDGET_NO_EXCERPTS,
    OVERVIEW_TOPICS_PER_PART,
    RETRIEVAL_K,
    TOP_RELATED_IMAGES,
)
from app.services.chat_service.answer_types import (
    _apply_agent_mode,
    _is_mathematics_subject,
    _is_science_subject,
    _normalize_agent_mode,
    _resolve_answer_type,
    _structure_tier,
    _voice_should_use_text_format,
    detect_answer_type,
    detect_question_type,
)
from app.services.vector_service import InMemoryDocVectorStore
from app.services.chat_service.dialogue import (
    _is_affirmation_followup,
    _is_personal_dialogue_response,
)
from app.services.chat_service.images import (
    _db_activities_for_numbers,
    _db_figures_for_numbers,
    _image_top_n_for_scope,
    _log_image_stage,
    _merge_cited_image_rows,
    _select_related_images_for_answer,
    figure_hint_block_from_docs,
    requested_activity_prompt_block,
    requested_figure_prompt_block,
)
from app.services.chat_service.llm import _ensure_mistral_config

# Patch-compat: tests patch app.services.chat_service._stream_mistral_async / _fetch_related_images
# / _call_mistral_async — look up on the package at call time (not a local import binding).
def _top_doc_pages(docs: list | None, n: int = 3) -> list[int]:
    """Pages of the top retrieved passages (for crediting the topic they belong to)."""
    from app.services.chapter_outline import _page

    out: list[int] = []
    for d in (docs or [])[:n]:
        try:
            p = int(_page(d))
        except Exception:
            continue
        if p >= 0:
            out.append(p)
    return out


def _turn_pages(scope: Any, docs: list | None) -> list[int]:
    """Where in the book this turn's answer comes from.

    A matched heading's page wins: with a heading match the passages come back in page
    order (the whole section), so the first few are not the most relevant ones.
    """
    matched = getattr(scope, "matched", None)
    if matched is not None:
        try:
            return [max(0, int(getattr(matched, "page", 0) or 0))]
        except (TypeError, ValueError):
            return []
    return _top_doc_pages(docs)


def _cs():
    from app.services import chat_service as m
    return m
from app.services.chat_service.postprocess import (
    _DIRECT_ANSWER_TOKEN_LIMIT,
    _MAIN_SECTION_TOKEN_LIMIT,
    _expand_short_answer,
    _finalize_direct_answer,
    _join_context_within_budget,
    normalize_direct_answer_prose,
    strip_embedded_figure_lines,
)
from app.services.chat_service.prompts import (
    PROMPT,
    _build_chat_messages,
    _build_prompt,
    _mentor_profile_after_turn,
    _mentor_profile_for_turn,
    _prepare_math_engine_block,
    _safe_build_chat_messages,
    active_topic_lesson_block,
    build_session_greeting,
)
from app.services.chat_service.postprocess import _mistral_token_limit_for_answer_type

logger = logging.getLogger(__name__)

# Strong refs: the loop only keeps weak refs to tasks, so unreferenced ones can vanish mid-run.
_bg_tasks: set[asyncio.Task] = set()


def _bg_done(task: asyncio.Task) -> None:
    _bg_tasks.discard(task)
    if not task.cancelled() and task.exception() is not None:
        logger.error("Background tutor bookkeeping failed", exc_info=task.exception())


_CODE_FENCE_RE = re.compile(r"```.*?(?:```|$)", re.S)


def _strip_code_fences(text: str) -> str:
    """Drop ```math-lesson``` / ```science-experiment``` JSON so image select sees prose."""
    return _CODE_FENCE_RE.sub("", text or "").strip() or (text or "")


def _image_select_question(query: str, effective_query: str) -> str:
    """Image follow-ups ("show me the diagram") swap effective_query to the prior topic;
    selection still needs the student's words so the explicit-ask fallback fires."""
    from app.services.chapter_scope import is_image_follow_up_request

    if effective_query and effective_query != query and is_image_follow_up_request(query):
        return f"{query} — about: {effective_query}"
    return effective_query or query


def _query_changed(effective_query: str, *searched: str | None) -> bool:
    """True when chapter-awareness swapped in a question retrieval never searched for."""
    eff = (effective_query or "").strip().lower()
    return bool(eff) and eff not in {(q or "").strip().lower() for q in searched}


def _observe(task: asyncio.Task) -> asyncio.Task:
    """Mark a task's exception as retrieved; the turn may bail out before awaiting it."""
    task.add_done_callback(lambda t: t.cancelled() or t.exception())
    return task


def _in_background(fn: Callable[..., Any], /, **kwargs: Any) -> None:
    """Run sync bookkeeping (LIA events, topic progress) off the event loop; the answer never waits on it."""
    task = asyncio.create_task(asyncio.to_thread(fn, **kwargs))
    _bg_tasks.add(task)
    task.add_done_callback(_bg_done)


def _topics_left_reply(**kwargs: Any) -> str | None:
    from app.core.database import SessionLocal
    from app.modules.student_learning.topic_progress import try_topics_left_reply

    with SessionLocal() as db:
        return try_topics_left_reply(db, **kwargs)


def _assistant_chapter_text(history: list[dict] | None) -> str:
    parts: list[str] = []
    for turn in history or []:
        if (turn.get("role") or "").lower() == "assistant":
            text = (turn.get("content") or "").strip()
            if text:
                parts.append(text)
    return "\n".join(parts)


def _gap_check_decision(
    query: str,
    history: list[dict] | None,
    coverage_guidance: str,
    *,
    chapter_ids: list[str] | None,
    board: str,
    class_level: str,
    subject_name: str,
    chapter: str,
) -> tuple[str | None, str]:
    """Compare prior answers with the chapter topic list.

    A complete explanation stops here. A partial one tells the model the exact
    titles still missing, so it cannot claim a covered topic was left out.
    """
    from app.modules.student_learning.topic_progress import (
        list_chapter_topics,
        topics_missing_from_text,
    )
    from app.services.chapter_scope import is_gap_check_query

    if not is_gap_check_query(query):
        return None, coverage_guidance
    topics: list[dict] = []
    if chapter_ids:
        try:
            chapter_id = int(str(chapter_ids[0]).strip())
        except (TypeError, ValueError):
            chapter_id = 0
        if chapter_id:
            try:
                topics = list_chapter_topics(
                    chapter_id=chapter_id,
                    board=board,
                    class_level=class_level,
                    subject_name=subject_name,
                    chapter_name=chapter,
                )
            except Exception:
                logger.exception("gap-check topic list failed")
                topics = []
    if not topics:
        return None, coverage_guidance
    missing = topics_missing_from_text(topics, _assistant_chapter_text(history))
    if not missing:
        return (
            "I didn't miss anything. That explanation already covers every topic in this chapter.",
            coverage_guidance,
        )
    lines = []
    for topic in missing:
        num = (topic.get("section_number") or "").strip()
        title = (topic.get("title") or "").strip()
        lines.append(f"- {num} {title}".strip())
    extra = (
        "STILL MISSING — explain only these topics, in this order. "
        "Do not say any other topic was missed:\n" + "\n".join(lines)
    )
    return None, (coverage_guidance + "\n\n" + extra).strip()


def _chapter_topics_list_reply(**kwargs: Any) -> str | None:
    from app.core.database import SessionLocal
    from app.modules.student_learning.topic_progress import try_chapter_topics_list_reply

    with SessionLocal() as db:
        return try_chapter_topics_list_reply(db, **kwargs)


_ONE_TOPIC = re.compile(  # "show me topic 2", "explain all the topics": not a plain list
    r"\btopic\s+(?!in\b|of\b|from\b|list\b|names?\b|please\b|present\b|covered\b)\w|\btopics\s+\d|\b(explain|teach|each|detail\w*|describe|about)\b", re.I
)
_ABOUT_CHAPTER = re.compile(r"\b(topics?|chapters?|lessons?|units?|syllabus)\b", re.I)


def _chapter_topics_answer(query: str, chapter_ids: list[str] | None, *, spoken: bool, **place: str) -> tuple[str, str]:
    """(ready topic list, "") when asked for the list; ("", note naming the real topics) for another question about the chapter."""
    from app.core.database import SessionLocal
    from app.modules.student_learning import topic_progress as tp

    if not chapter_ids or not (_ABOUT_CHAPTER.search(query) or tp.is_chapter_topics_list_query(query)):
        return "", ""
    try:
        with SessionLocal() as db:
            meta = tp.resolve_chapter_meta_from_upload(db, int(str(chapter_ids[0]).strip()))
        name = place.get("chapter") or meta.get("chapter_name") or ""
        topics = tp.list_chapter_topics(
            chapter_id=int(str(chapter_ids[0]).strip()), chapter_name=name,
            **{k: place.get(k) or meta.get(k) or "" for k in ("board", "class_level", "subject_name")},
        )
    except Exception as exc:
        logger.warning("topic list not ready: %s", type(exc).__name__)
        return "", ""
    if not topics:
        return "", ""
    if tp.is_chapter_topics_list_query(query) and not _ONE_TOPIC.search(query):
        return tp.format_chapter_topics_list_answer(topics, chapter_label=name or "this chapter", spoken=spoken), ""
    return "", (
        tp.chapter_toc_context_block(topics).replace("(cover each one; do not skip)", "(the only main topics)")
        + "\nIf you name the chapter's topics, use exactly these names and this number of topics. Anything smaller is a part of one of them, never a topic."
    )


def _overview_doc_budget(info: dict, default: int) -> int:
    """Raw-page budget for a whole-chapter walkthrough (its topic excerpts carry the content)."""
    if not info.get("overview"):
        return default
    cap = OVERVIEW_CONTEXT_CHAR_BUDGET if info.get("excerpts") else OVERVIEW_CONTEXT_CHAR_BUDGET_NO_EXCERPTS
    return min(default, cap)


def _chapter_toc_for_overview(
    *,
    query: str,
    chapter_ids: list[str] | None,
    subject_name: str = "",
    chapter: str = "",
    board: str = "",
    class_level: str = "",
    docs: list | None = None,
    overview_part: int | None = None,
    split_parts: bool = False,
    part_out: dict | None = None,
) -> tuple[str, list | None]:
    """Topic list (+ each topic's opening text) for whole-chapter walkthroughs.

    With ``split_parts`` a chapter with more than ``OVERVIEW_TOPICS_PER_PART`` topics is
    taught one part at a time (``overview_part``, 1-based): only that part's topics,
    excerpts and pages go in the prompt. ``part_out`` receives ``overview`` (bool),
    ``excerpts`` (bool), ``part`` and ``parts``.

    Returns ``(block, docs)``. For an unnumbered chapter with a lesson outline the
    docs lose end matter (teacher transcripts, answer keys) and the block carries
    the opening text of every topic, so the summary of each part comes from that
    part — not from whichever chunks the search happened to return.
    """
    from app.modules.student_learning.topic_progress import (
        chapter_toc_context_block,
        is_chapter_topics_list_query,
        list_chapter_topics,
        topics_from_retrieved_docs,
    )
    from app.services.chapter_scope import is_gap_check_query
    from app.services.voice_chapter_vocab import is_chapter_overview_request

    if not (
        is_chapter_overview_request(query)
        or is_chapter_topics_list_query(query)
        or is_gap_check_query(query)
    ):
        return "", docs
    topics: list[dict] = []
    excerpts = ""
    if chapter_ids:
        try:
            chapter_id = int(str(chapter_ids[0]).strip())
        except (TypeError, ValueError):
            chapter_id = 0
        if chapter_id:
            topics = list_chapter_topics(
                chapter_id=chapter_id,
                board=board,
                class_level=class_level,
                subject_name=subject_name,
                chapter_name=chapter,
            )
    overview = is_chapter_overview_request(query)
    # Part slice [lo, hi) of the topic list; the whole list when not split.
    part, parts, lo, hi = 1, 1, 0, len(topics)
    if overview and split_parts and len(topics) > OVERVIEW_TOPICS_PER_PART:
        per = max(1, OVERVIEW_TOPICS_PER_PART)
        parts = -(-len(topics) // per)
        part = min(max(int(overview_part or 1), 1), parts)
        lo, hi = (part - 1) * per, min(part * per, len(topics))
    if topics and chapter_ids and overview and len(chapter_ids) == 1:
        try:
            from app.modules.student_learning.topic_progress import (
                chapter_outline_and_chunks,
                topic_key,
            )
            from app.services.chapter_outline import (
                lesson_docs,
                part_page_range,
                topic_excerpts_block,
            )

            outline, chunks = chapter_outline_and_chunks(
                chapter_id=int(str(chapter_ids[0]).strip()),
                board=board,
                class_level=class_level,
                subject_name=subject_name,
                chapter_name=chapter,
            )
            # Only when the topic list itself came from this outline.
            outline_keys = [topic_key(t.get("title") or "") for t in (outline or {}).get("topics") or []]
            if outline and [t.get("key") for t in topics] == outline_keys:
                docs = lesson_docs(list(docs or []), outline)
                excerpts = topic_excerpts_block(chunks, outline, only=range(lo, hi))
                if parts > 1:
                    # Keep only this part's pages so the answer stays on its topics.
                    start, stop = part_page_range(outline, lo, hi)
                    from app.services.chapter_outline import _page

                    in_part = [d for d in (docs or []) if start <= _page(d) < stop]
                    docs = in_part or docs
        except Exception:
            logger.exception("overview outline context failed")
    if not topics:
        topics = topics_from_retrieved_docs(docs, chapter_name=chapter)
        lo, hi = 0, len(topics)
    block = chapter_toc_context_block(topics[lo:hi], start=lo + 1)
    if block and parts > 1:
        rest = "the remaining topics come in the next part" if part < parts else "this is the last part"
        block = (
            f"CHAPTER WALKTHROUGH — PART {part} OF {parts}: cover ONLY the topics listed below "
            f"({rest}).\n{block}"
        )
    if block and excerpts:
        block = f"{block}\n\n{excerpts}"
    if part_out is not None:
        part_out.update(
            overview=bool(overview and block),
            excerpts=bool(excerpts),
            part=part,
            parts=parts,
            # Topics this walkthrough (part) teaches — credited to the student's progress.
            topic_keys=[t.get("key") for t in topics[lo:hi] if t.get("key")] if overview else [],
        )
    return block, docs


def _section_instruction_with_figures(
    section_instruction: str,
    docs: list,
    *,
    skip_retrieval: bool,
    chapter_ids: list[str] | None = None,
) -> str:
    if skip_retrieval:
        return ""
    hint = figure_hint_block_from_docs(docs, chapter_ids=chapter_ids)
    base = (section_instruction or "").strip()
    if not hint:
        return base
    return f"{base}\n\n{hint}".strip() if base else hint


_EXERCISE_CHUNK_RE = re.compile(
    r"\b(true or false|state whether|fill in the blanks?|match the (?:following|columns?)|"
    r"tick (?:the )?(?:correct|right)|choose the correct|let us enhance our learning|"
    r"exercises?\s*$|keep the curiosity alive)\b",
    re.I | re.M,
)


# Textbook prompts and exercise lines read as nonsense when quoted as "what your textbook says".
_FALLBACK_PROMPT_START_RE = re.compile(
    r"^(?:write|find|fill|draw|try|can you|could you|do you|did you|look|observe|discuss|make|list|"
    r"match|complete|check|think|solve|colou?r|answer|measure|let us|let's|figure it out|now,? find|"
    r"which|what|why|how|where|when|who)\b",
    re.I,
)
_FALLBACK_SMALL_WORDS = frozenset({"a", "an", "and", "the", "of", "in", "on", "to", "for", "with", "or"})


def _fallback_lines(text: str) -> str:
    """Drop page numbers and heading lines (e.g. "3", "A Square and A Cube", "1.1 Square Numbers")."""
    kept = []
    for line in (text or "").splitlines():
        ln = line.strip()
        if not ln or re.fullmatch(r"[\d\s.]+", ln):
            continue
        words = ln.split()
        if not re.search(r"[.?!:;,]$", ln) and len(words) <= 8:
            body = [w for w in words if w.lower() not in _FALLBACK_SMALL_WORDS and w[:1].isalpha()]
            if re.match(r"^\d+(?:\.\d+)+\s+\S", ln) or (body and all(w[:1].isupper() for w in body)):
                continue
        kept.append(ln)
    return "\n".join(kept)


def _fallback_sentence_ok(sentence: str) -> bool:
    p = sentence.strip()
    return (
        len(p.split()) >= 6
        and not _CHUNK_NOISE_SENTENCE_RE.search(p)
        and not p.endswith("?")
        and not _FALLBACK_PROMPT_START_RE.match(p)
    )


def _best_chunk_fallback(query: str, docs: list, *, min_score: int = 0) -> str:
    from app.services.query_match import document_page, keyword_match_score

    best_text, best_score, best_page = "", -1, 10**9
    for d in docs:
        text = (d.page_content or "").strip()
        if not text:
            continue
        # End-of-chapter exercises ("True or False: friction increases speed") read as
        # wrong facts when quoted as "what your textbook says".
        if _EXERCISE_CHUNK_RE.search(text):
            continue
        score = keyword_match_score(query, text)
        pg = document_page(d)
        if score > best_score or (score == best_score and pg < best_page):
            best_score, best_page, best_text = score, pg, text

    if not best_text or best_score < min_score:
        return ANSWER_NOT_IN_CHAPTER

    cleaned = _clean_chunk_for_student(_fallback_lines(best_text))
    parts = [p for p in re.split(r"(?<=[.?!])\s+", cleaned) if _fallback_sentence_ok(p)]
    snippet = " ".join(parts[:3]).strip()
    if not snippet:
        return ANSWER_NOT_IN_CHAPTER
    return f"Here's what your textbook says: {snippet}"


def _busy_with_math(math_block: str, *, voice: bool = False) -> str:
    """The AI is busy, but the maths engine already worked the sum out: give that answer."""
    final = re.search(r"Final answer \(use exactly\):\s*(.+)", math_block or "")
    if not final:
        return ""
    answer = final.group(1).strip()
    if voice:
        spoken = answer.replace("**", "").replace("$", "")
        if re.search(r"[\\^_{}]", spoken):
            return ""
        return f"The answer is {spoken.rstrip('.')}. I'm a little slow right now, so ask me again in a moment for the steps."
    steps = re.search(r"Solution \(use these lines under \*\*Solution\*\*\):\n(.+?)\n\s*\nFinal answer", math_block, re.S)
    concept = re.search(r"^Concept:\s*(.+)", math_block, re.M)
    parts = [
        concept.group(1).strip() if concept else "",
        f"**Solution**\n{steps.group(1).strip()}" if steps else "",
        f"**Final Answer**\n{answer}",
        "I'm a little slow right now. Ask me again in a moment if you want it explained more.",
    ]
    return "\n\n".join(p for p in parts if p)


def _busy_with_book(query: str, docs: list) -> str:
    """The AI is busy or failed: say so first, then the book's own words if they really match."""
    book = _best_chunk_fallback(query, docs, min_score=2) if docs else ""
    prefix = "Here's what your textbook says: "
    if not book or book == ANSWER_NOT_IN_CHAPTER or not book.startswith(prefix):
        return CHAT_LLM_BUSY
    asked = set(re.findall(r"\d{2,}", query or ""))
    if asked and not any(n in book for n in asked):
        return CHAT_LLM_BUSY  # "square root of 1936" must not be answered with a passage about 324
    return (
        "I'm a little slow right now, so here is what your textbook says for now:\n\n"
        f"> {book[len(prefix):]}\n\n"
        "Ask me again in a moment for a full explanation."
    )


_THAT_FIGURE_RE = re.compile(
    r"\b(?:that|this|the\s+same|those|these)\s+(?:figure|fig|picture|image|diagram|map|photo)s?\b",
    re.I,
)
_IMAGE_WORDS = frozenset({
    "show", "image", "images", "picture", "pictures", "figure", "figures", "diagram",
    "diagrams", "photo", "photos", "illustration", "book", "textbook", "chapter",
    "science", "social", "english", "mathematics", "maths", "math", "from", "about",
})


def _is_image_request(query: str) -> bool:
    from app.services.chapter_scope import is_image_follow_up_request

    return is_image_follow_up_request(query)


def _image_hint_terms(query: str) -> set[str]:
    from app.services.chapter_scope import substantive_query_terms

    return {t for t in substantive_query_terms(query) if t not in _IMAGE_WORDS}


def _last_assistant_text(conversation_history: list[dict] | None) -> str:
    for turn in reversed(conversation_history or []):
        if (turn.get("role") or "").lower() == "assistant":
            return turn.get("content") or ""
    return ""


def _figures_named_in_last_reply(conversation_history: list[dict] | None) -> list[str]:
    from app.services.image_service.image_intent_extractor import figure_numbers_cited_in_text

    for turn in reversed(conversation_history or []):
        if (turn.get("role") or "").lower() == "assistant":
            return figure_numbers_cited_in_text(turn.get("content") or "")
    return []


def _no_excerpt_guidance(chapter: str, chapter_names: list[str] | None) -> str:
    focus = chapter or ", ".join(chapter_names or []) or "this chapter"
    return (
        "NO CHAPTER EXCERPT MATCHED THIS MESSAGE. If it follows up on the conversation (another example, "
        "the second point, a recap), answer from the conversation history. If the question is about this "
        f"chapter's own topic ({focus}), answer it accurately from what a teacher of this chapter would "
        "say. If it is a new question closely related to the subject of the chapter, answer in at most two "
        "sentences starting with \"This isn't in your chapter, but\", then link back to the chapter. If it "
        "is unrelated to the subject, say in one line that it's not in this book and steer back. If the "
        "question rests on a false premise, say plainly that it is not true and give the correct fact. "
        "Never say the context is unavailable."
    )


def _shown_figures_prompt_block(rows: list[dict], *, kind: str | None = None) -> str:
    """Tell the model which textbook pictures are already on screen (numbered or not)."""
    lines = ["STUDENT ASKED TO SEE A TEXTBOOK PICTURE. The app is showing these with your reply:"]
    for f in rows:
        num = str(f.get("figure_number") or "").strip()
        cap = (f.get("caption") or "").strip()
        about = (f.get("visual_description") or f.get("figure_context") or "").strip()
        label = f"Fig. {num}" if num else "A picture"
        detail = f"- {label} (textbook page {f.get('page')})"
        if cap:
            detail += f": \"{cap[:120]}\""
        if about:
            detail += f". What it shows: {about[:240]}"
        lines.append(detail)
    if kind == "map" and not any(
        "map" in f"{f.get('caption', '')} {f.get('visual_description', '')} {f.get('title', '')}".lower()
        or "kingdom" in str(f.get("caption", "")).lower()
        or "empire" in str(f.get("caption", "")).lower()
        for f in rows
    ):
        lines.append(
            "None of these is a map: say plainly in one line that this chapter has no such map, "
            "then describe the closest picture above."
        )
    lines.append(
        "Introduce the first picture naturally by its figure number and what it shows (e.g. "
        "\"Here's Fig. 3.9, a map of Shivaji's kingdom.\") — don't say \"it is displayed on your "
        "screen\". Explain it using only the details above and the chapter context. Never say "
        "you cannot show, display or find images, and never send them to look in their book."
    )
    return "\n".join(lines)


async def _resolve_figure_request(
    query: str,
    conversation_history: list[dict] | None,
    chapter_ids: list[str] | None,
    asked_figs: list[str],
    messages: list[dict] | None,
) -> tuple[list[str], list[dict]]:
    """Figure numbers to look up, plus figures already chosen for a generic request.

    - "what is that figure trying to show?" → the figure(s) named in the last reply.
    - "show me a diagram / map from this chapter" (no number, no topic) → the chapter's own
      figures, so the model is told they are on screen instead of saying it can't show images.
    """
    if not chapter_ids or asked_figs:
        return asked_figs, []
    hints = _image_hint_terms(query)
    refers_back = bool(_THAT_FIGURE_RE.search(query or ""))
    if refers_back:
        named = _figures_named_in_last_reply(conversation_history)[:2]
        if named:
            return named, []
        # Unnumbered picture from the last turn: rank by what the tutor just said about it.
        hints |= _image_hint_terms(_last_assistant_text(conversation_history))
    if not (_is_image_request(query) or refers_back):
        return asked_figs, []
    from app.services.image_service.caption_search import requested_kind, search_chapter_figures

    kind = None if refers_back else requested_kind(query)
    generic: list[dict] = []
    if not refers_back:
        # Meaning of the request vs. every figure caption in the chapter ("map of the
        # Maratha empire" -> Fig. 3.9 "Chhatrapati Shivaji's Kingdom"), not just keywords.
        generic = await asyncio.to_thread(search_chapter_figures, query, chapter_ids, explicit=True, limit=3)
    if not generic:
        try:
            from app.services.image_service.textbook_image_retrieval import (
                chapter_figures_for_generic_request,
            )

            generic = await asyncio.to_thread(
                chapter_figures_for_generic_request,
                chapter_ids,
                hints,
                max_n=1 if refers_back else 3,
            )
        except Exception as exc:
            logger.warning("generic figure lookup failed: %s", exc)
            return asked_figs, []
    if generic:
        block = _shown_figures_prompt_block(generic, kind=kind)
        if block and messages and messages[0].get("role") == "system":
            messages[0]["content"] = messages[0]["content"] + "\n\n" + block
    return asked_figs, generic


# Running headers / footers / figure labels that PDF extraction leaves in chunks
# ("22 Exploring Society: India and Beyond | Grade 8 Part 1", "Chapter 1 — Title 5").
_CHUNK_HEADER_RE = re.compile(
    r"(?:^|\s)\d{1,3}\s+[^|\n.]{3,80}\|\s*(?:Grade|Class)\s*\d+(?:\s+Part\s*\d+)?"
    r"|(?:^|\s)(?:Chapter|Unit)\s*\d+\s*[\u2014\u2013:-]\s*[^.\n]{3,80}?\s\d{1,3}(?=\s+[A-Z])"
    r"|\bFig(?:ure)?\.?\s*\d+(?:\.\d+)*\.?",
)
_CHUNK_NOISE_SENTENCE_RE = re.compile(r"\|")


def _clean_chunk_for_student(text: str) -> str:
    t = re.sub(r"[\u2009\u200a\u00a0]", " ", text or "")
    t = _CHUNK_HEADER_RE.sub(" ", t)
    t = re.sub(r"\s{2,}", " ", t)
    return t.strip()


def _context_with_brief(
    docs: list,
    char_budget: int,
    *,
    collection_name: str,
    chapter_ids: list[str] | None,
    chapter_names: list[str] | None,
    query: str = "",
) -> str:
    """Textbook passages for the prompt, with the chapter brief (and NCERT answer) on top.

    Same total size as before: the brief's room comes out of the passage budget.
    """
    from app.services.chapter_brief import brief_chars_for, chapter_brief, with_brief

    if not docs or not chapter_ids:
        return _join_context_within_budget(docs, char_budget=char_budget)
    try:
        from app.services.vector_service import fetch_chapter_chunks

        chunks = fetch_chapter_chunks(collection_name, chapter_ids, chapter_names=chapter_names)  # cached
    except Exception as exc:
        logger.warning("chapter brief: chapter fetch failed: %s", exc)
        chunks = []
    brief = chapter_brief(chunks, max_chars=brief_chars_for(char_budget)) if chunks else ""
    try:
        from app.services.answer_key import answer_key_block

        key_block = answer_key_block(query, chunks)
    except Exception as exc:
        logger.warning("answer key lookup failed: %s", exc)
        key_block = ""
    # Brief, answer key and their headings come out of the passage budget: same total size.
    overhead = len(brief) + len(key_block) + (120 if brief else 0)
    passages = _join_context_within_budget(docs, char_budget=max(1500, char_budget - overhead))
    context = with_brief(passages, brief)
    return f"{key_block}\n\n{context}" if key_block else context


async def chapter_aware_qa(
    query: str,
    *,
    collection_name: str,
    chapter_ids: list[str] | None = None,
    class_level: str = "",
    board: str = "",
    subject_name: str = "",
    chapter: str = "",
    chapter_names: list[str] | None = None,
    conversation_history: list[dict] | None = None,
    conversation_memory: Any | None = None,
    student_name: str = "",
    student_key: str = "",
    images_only: bool = False,
    agent_mode: str | None = None,
    image_ids: list[str] | None = None,
    student_user_id: int | None = None,
    lesson_context: str | None = None,
) -> tuple[str, list[dict], dict | None, dict | None]:
    """
    Retrieve relevant chunks from ChromaDB and answer via Mistral (async).

    Returns ``(answer_text, related_images, math_lesson, science_experiment)``.
    """
    from app.services.math_lesson.service import safe_finalize_math_answer
    from app.services.science_experiment.service import finalize_science_answer
    from app.services.conversation_context import resolve_conversation_context, should_retrieve_images
    from app.services.conversation_memory import prepare_conversation_inputs
    from app.services.section_retrieval import retrieve_for_tutor_query
    from app.services.chapter_scope import is_misheard_confirmation_reply, resolve_chapter_awareness_turn
    from app.services.section_heading import HeadingScope
    from app.services.voice_ack import resolve_dialogue_act

    # "ok, next" / "continue" has no topic words: teach the next chapter topic in book order.
    if chapter_ids and not False:
        from app.services.next_topic import next_topic_query

        try:
            _nq = await asyncio.to_thread(
                next_topic_query,
                query,
                conversation_history,
                chapter_ids=chapter_ids,
                board=board,
                class_level=class_level,
                subject_name=subject_name,
                chapter=chapter or ((chapter_names or [""])[0]),
                student_key=student_key or "",
            )
        except Exception:
            _nq = None
        if _nq:
            query = _nq

    recent_hist, session_mem = prepare_conversation_inputs(
        conversation_history,
        memory=conversation_memory,
        chapter=chapter,
    )

    dialogue_act_resolved = resolve_dialogue_act(query)
    if dialogue_act_resolved and is_misheard_confirmation_reply(query, conversation_history):
        dialogue_act_resolved = None
    # "Yes" to "Would you like to see how…?" must keep teaching + retrieve chapter context.
    from app.services.chat_service.dialogue import _is_accepting_tutor_continue_offer as _accept_offer

    if dialogue_act_resolved in ("ack", "closing") and _accept_offer(query, recent_hist):
        dialogue_act_resolved = None
    skip_retrieval = bool(dialogue_act_resolved)

    conv = resolve_conversation_context(
        query,
        conversation_history=recent_hist,
        chapter=chapter,
        memory=session_mem,
    )
    _apply_agent_mode(conv, agent_mode)
    retrieval_query = conv.retrieval_query or query
    # "yes" to "Would you like a real-life example of …?" searches for that offer, not "yes".
    from app.services.chat_service.dialogue import offer_followup_query

    offer_query = offer_followup_query(query, recent_hist)
    if offer_query != query:
        retrieval_query = offer_query
    elif not skip_retrieval:
        retrieval_query = await _llm_retrieval_query(query, recent_hist, chapter, retrieval_query)

    image_block = ""
    math_override = ""
    from app.services.answer_guard import check_in_verdict, scrub_false_praise, verdict_block

    check_in = check_in_verdict(query, conversation_history, class_level=class_level or "")
    prefer_image_over_rag = False
    if image_ids and student_user_id is not None:
        from app.modules.image_understanding.service import understand as understand_images
        from app.modules.image_understanding.prompts import image_should_override_chapter_rag

        bundle = await understand_images(
            image_ids,
            query,
            user_id=int(student_user_id),
            class_level=class_level,
            subject_name=subject_name,
            board=board,
        )
        if bundle:
            image_block = bundle.tutor_prompt_block
            math_override = bundle.math_prompt_block
            prefer_image_over_rag = image_should_override_chapter_rag(bundle.result)
            if bundle.retrieval_query:
                retrieval_query = bundle.retrieval_query
            if not (query or "").strip() and bundle.retrieval_query:
                query = bundle.retrieval_query
                conv = resolve_conversation_context(
                    query,
                    conversation_history=recent_hist,
                    chapter=chapter,
                    memory=session_mem,
                )
                _apply_agent_mode(conv, agent_mode)

    if skip_retrieval or prefer_image_over_rag:
        docs, scope, section_instruction = [], HeadingScope(kind="general"), ""
        if prefer_image_over_rag:
            section_instruction = (
                "STUDENT IMAGE TURN: Answer only from the uploaded image and the student's "
                "question about it. Do not use unrelated chapter stories or characters."
            )
    else:
        docs, scope, section_instruction = await asyncio.to_thread(
            retrieve_for_tutor_query,
            retrieval_query,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
        )

    # Topics-left questions: answer from coverage store (no LLM needed).
    if student_key and student_key.isdigit() and chapter_ids and not skip_retrieval and not prefer_image_over_rag:
        try:
            left_reply = await asyncio.to_thread(
                _topics_left_reply,
                user_id=int(student_key),
                query=query,
                chapter_ids=chapter_ids,
                subject_name=subject_name,
                chapter=chapter,
                board=board,
                class_level=class_level,
            )
            if left_reply:
                return left_reply, [], None, None
        except Exception:
            logger.exception("topics-left reply failed")

    # Full topic inventory — deterministic list (text or spoken), no LLM menu/experiment.
    if not skip_retrieval and not prefer_image_over_rag:
        try:
            topics_reply = await asyncio.to_thread(
                _chapter_topics_list_reply,
                query=query,
                chapter_ids=chapter_ids,
                subject_name=subject_name,
                chapter=chapter,
                board=board,
                class_level=class_level,
                docs=docs,
                spoken=False,
            )
            if topics_reply:
                return topics_reply, [], None, None
        except Exception:
            logger.exception("chapter topics list reply failed")

    if skip_retrieval:
        early, effective_query, coverage_guidance = None, query, ""
    else:
        early, effective_query, _assessment, coverage_guidance = await resolve_chapter_awareness_turn(
            query,
            docs=docs,
            conversation_history=recent_hist,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            board=board,
            class_level=class_level,
            subject_name=subject_name,
            scope_query=retrieval_query,
        )
    if early:
        return early, [], None, None
    gap_early, coverage_guidance = _gap_check_decision(
        query,
        recent_hist,
        coverage_guidance,
        chapter_ids=chapter_ids,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
        chapter=chapter,
    )
    if gap_early:
        return gap_early, [], None, None
    if not coverage_guidance and docs:
        from app.services.chapter_scope import in_context_guidance

        coverage_guidance = in_context_guidance(query, docs, spoken=False)
    if not skip_retrieval and not prefer_image_over_rag and _query_changed(
        effective_query, query, retrieval_query
    ):
        docs, scope, section_instruction = await asyncio.to_thread(
            retrieve_for_tutor_query,
            effective_query,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
        )

    img_allowed = should_retrieve_images(
        conv,
        chapter_ids=chapter_ids,
        heading_scope_kind=scope.kind,
        subject_name=subject_name,
    )
    if skip_retrieval or prefer_image_over_rag:
        img_allowed = False
    if images_only:
        related: list[dict] = []
        if chapter_ids and img_allowed and docs:
            img_top_n = _image_top_n_for_scope(scope, docs=docs)
            try:
                related = await asyncio.wait_for(
                    asyncio.to_thread(
                        _cs()._fetch_related_images,
                        scope,
                        collection_name=collection_name,
                        chapter_ids=chapter_ids,
                        chapter_names=chapter_names or [],
                        chapter=chapter,
                        query=effective_query,
                        docs=docs,
                        conversation_history=recent_hist,
                        top_n=img_top_n,
                    ),
                    timeout=IMAGE_RETRIEVAL_TIMEOUT_SEC,
                )
            except Exception as exc:
                logger.warning("Image-only retrieval failed: %s", exc)
        return "", related, None, None
    if not docs and not coverage_guidance and not skip_retrieval and not image_block:
        # Same as the streaming path: let the model build on the conversation or bridge,
        # instead of a canned "couldn't find this" (which also fired on retrieval hiccups).
        coverage_guidance = _no_excerpt_guidance(chapter, chapter_names)

    learner_snapshot, understanding_scores = await _mentor_profile_for_turn(
        student_key,
        effective_query,
        recent_hist,
        conv.resolved_topic or effective_query,
    )

    if student_key and student_key.isdigit():
        from app.services.learning_intelligence.clients.lia_client import emit_chat_user_question

        last_assistant = ""
        for turn in reversed(recent_hist or []):
            if (turn.get("role") or "").lower() == "assistant":
                last_assistant = (turn.get("content") or "").strip()
                break
        _in_background(
            emit_chat_user_question,
            student_user_id=int(student_key),
            school_id=None,
            query=effective_query,
            subject_name=subject_name,
            chapter=chapter,
            chapter_ids=chapter_ids,
            class_level=class_level,
            board=board,
            understanding_scores=understanding_scores,
            agent_mode=agent_mode,
            last_assistant=last_assistant,
        )
        from app.modules.student_learning.topic_progress import record_turn_topic_progress

        scope_title = None
        if getattr(scope, "matched", None) is not None:
            scope_title = getattr(scope.matched, "title", None)
        _in_background(
            record_turn_topic_progress,
            student_user_id=int(student_key),
            query=offer_query if effective_query == query else effective_query,
            doc_pages=_turn_pages(scope, docs),
            chapter_ids=chapter_ids,
            subject_name=subject_name,
            chapter=chapter,
            board=board,
            class_level=class_level,
            scope_title=scope_title,
        )

    # Thread: may fetch the chapter and (once per chapter, cached) build its outline.
    overview_info: dict = {}
    toc_block, docs = await asyncio.to_thread(
        _chapter_toc_for_overview,
        query=effective_query,
        chapter_ids=chapter_ids,
        subject_name=subject_name,
        chapter=chapter,
        board=board,
        class_level=class_level,
        docs=docs,
        part_out=overview_info,
    )
    if skip_retrieval:
        context = ""
    elif overview_info.get("overview"):
        context = _join_context_within_budget(
            docs, char_budget=_overview_doc_budget(overview_info, CONTEXT_CHAR_BUDGET)
        )
    else:
        context = await asyncio.to_thread(
            _context_with_brief,
            docs,
            CONTEXT_CHAR_BUDGET,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            query=effective_query,
        )
    if overview_info.get("topic_keys") and student_key and str(student_key).isdigit():
        from app.modules.student_learning.topic_progress import record_turn_topic_progress as _rtp

        _in_background(
            _rtp,
            student_user_id=int(student_key),
            query="",
            chapter_ids=chapter_ids,
            subject_name=subject_name,
            chapter=chapter,
            board=board,
            class_level=class_level,
            extra_keys=list(overview_info["topic_keys"]),
        )
    if toc_block:
        context = f"{toc_block}\n\n{context}".strip() if context else toc_block
    img_top_n = _image_top_n_for_scope(scope, docs=docs)
    text_coverage = coverage_guidance
    if dialogue_act_resolved == "intro":
        text_coverage = (
            (coverage_guidance + "\n\n" if coverage_guidance else "")
            + "DIALOGUE: The student is introducing themselves — greet briefly and invite a "
            "lesson question. Do not say the topic is uncovered or show an a/b chapter menu."
        )
    elif dialogue_act_resolved in ("closing", "ack"):
        text_coverage = (
            (coverage_guidance + "\n\n" if coverage_guidance else "")
            + "DIALOGUE: Acknowledge warmly from conversation history only — do not re-teach "
            "or dump chapter content. Offer one next step (example, quiz, next part, wrap up)."
        )
    # Thread: prompt building reads LIA guidance from the DB.
    messages = await asyncio.to_thread(
        _safe_build_chat_messages,
        effective_query,
        context,
        class_level=class_level,
        board=board,
        subject_name=subject_name,
        chapter=chapter,
        student_name=student_name,
        section_instruction=_section_instruction_with_figures(
            section_instruction,
            docs,
            skip_retrieval=skip_retrieval,
            chapter_ids=chapter_ids,
        ),
        heading_scope=scope,
        conversation_history=recent_hist,
        conversation_memory=session_mem,
        chapter_coverage_guidance=text_coverage,
        learner_snapshot=learner_snapshot,
        understanding_scores=understanding_scores,
        resolved_topic=conv.resolved_topic or effective_query,
        agent_mode=agent_mode,
        student_key=student_key,
        chapter_ids=chapter_ids,
        dialogue_act=dialogue_act_resolved,
        image_understanding_block=image_block,
        math_engine_override=math_override,
        lesson_context=lesson_context,
    )
    if messages is not None and check_in is not None:
        messages[0]["content"] = messages[0]["content"] + "\n\n" + verdict_block(check_in)
    if messages is None:
        answer = _best_chunk_fallback(effective_query, docs)
        related: list[dict] = []
        if chapter_ids and img_allowed:
            try:
                related = await asyncio.wait_for(
                    asyncio.to_thread(
                        _cs()._fetch_related_images,
                        scope,
                        collection_name=collection_name,
                        chapter_ids=chapter_ids,
                        chapter_names=chapter_names or [],
                        chapter=chapter,
                        query=effective_query,
                        docs=docs,
                        conversation_history=recent_hist,
                        top_n=img_top_n,
                    ),
                    timeout=IMAGE_RETRIEVAL_TIMEOUT_SEC,
                )
            except Exception as exc:
                logger.warning("Image retrieval failed (build fallback): %s", exc)
        clean, math_lesson = await asyncio.to_thread(
            safe_finalize_math_answer,
            answer,
            effective_query,
            class_level=class_level,
            subject_name=subject_name,
            conversation_history=recent_hist,
        )
        return clean, related, math_lesson, None

    answer_type = _resolve_answer_type(
        effective_query,
        subject_name=subject_name,
        conversation_history=recent_hist,
        chapter=chapter,
        conv=conv,
        dialogue_act=dialogue_act_resolved,
    )
    if _normalize_agent_mode(agent_mode) == "practice":
        answer_type = "quiz"
    elif _normalize_agent_mode(agent_mode) in ("ask", "explain") and answer_type in ("quiz", "mcq"):
        answer_type = "explanation"
    token_limit = _mistral_token_limit_for_answer_type(
        answer_type,
        heading_scope=scope,
        subject_name=subject_name,
        query=effective_query,
    )
    policy = _answer_policy(effective_query, subject_name, answer_type, math_override, voice=False)
    if policy.thinks:
        token_limit = (token_limit or LLM_MAX_TOKENS) + policy.extra_tokens

    from app.services.image_service.image_intent_extractor import (
        figure_numbers_cited_in_text as _cited_figs,
    )

    asked_figs_ns = _cited_figs(query) if chapter_ids else []
    asked_figs_ns, requested_figs_ns = await _resolve_figure_request(
        query, conversation_history, chapter_ids, asked_figs_ns, messages
    )
    if asked_figs_ns and not requested_figs_ns:
        try:
            requested_figs_ns = await asyncio.to_thread(
                _db_figures_for_numbers, chapter_ids, asked_figs_ns
            )
        except Exception as exc:
            logger.warning("requested figure lookup failed: %s", exc)
        block = requested_figure_prompt_block(asked_figs_ns, requested_figs_ns)
        if block and messages and messages[0].get("role") == "system":
            messages[0]["content"] = messages[0]["content"] + "\n\n" + block

    llm_ok = False
    try:
        answer = await _cs()._call_mistral_async(
            messages,
            max_tokens=token_limit,
            empty_fallback="",
            temperature=policy.temperature,
            mode=policy.mode,
        )
        if not (answer or "").strip():
            raise RuntimeError("LLM returned no answer after retries")
        llm_ok = True
        try:
            answer = await _finalize_direct_answer(
                messages,
                answer,
                effective_query,
                answer_type=answer_type,
                heading_scope=scope,
                conversation_history=recent_hist,
                subject_name=subject_name,
            )
        except Exception as exc:
            # A post-processing failure must not throw away a good model answer.
            logger.warning("finalize_direct_answer failed, keeping raw answer: %s", exc)
    except FileNotFoundError:
        answer = _busy_with_book(effective_query, docs)
    except Exception as exc:
        logger.error("Mistral call failed: %s: %s", type(exc).__name__, exc)
        answer = CHAT_LLM_BUSY

    from app.services.chapter_scope import scrub_wrong_premise_echo

    answer = scrub_wrong_premise_echo(
        answer,
        effective_query,
        docs=docs,
        chapter_names=chapter_names,
    )
    from app.services.arithmetic_check import fix_arithmetic_claims

    from app.services.arithmetic_check import trim_incomplete_tail

    answer = trim_incomplete_tail(fix_arithmetic_claims(answer))
    answer = await _verified_answer(messages, answer, policy, token_limit, subject_name)
    unscrubbed = answer
    answer = scrub_false_praise(answer, check_in, query)
    from app.services.problem_log import log_turn

    log_turn(
        query,
        answer,
        conversation_history,
        {"false_praise_removed": answer != unscrubbed},
        subject=subject_name or "",
        class_level=class_level or "",
        chapter=chapter or "",
        channel="chat",
        answer_mode=policy.mode,
    )
    if chapter_ids:
        from app.services.chat_service.images import scrub_unknown_figure_cites

        answer = await asyncio.to_thread(
            lambda: scrub_unknown_figure_cites(answer, chapter_ids, question=query)
        )

    async def _related_images() -> list[dict]:
        if not (chapter_ids and img_allowed):
            return []
        related: list[dict] = []
        try:
            related = await asyncio.wait_for(
                asyncio.to_thread(
                    _cs()._fetch_related_images,
                    scope,
                    collection_name=collection_name,
                    chapter_ids=chapter_ids,
                    chapter_names=chapter_names or [],
                    chapter=chapter,
                    query=effective_query,
                    docs=docs,
                    conversation_history=recent_hist,
                    top_n=img_top_n,
                ),
                timeout=IMAGE_RETRIEVAL_TIMEOUT_SEC,
            )
            # Don't burn quota on image_select when the answer LLM already failed,
            # unless the student asked for Fig N / a chapter figure list (DB path).
            from app.services.image_service.image_intent_extractor import (
                activity_numbers_cited_in_text,
                figure_numbers_cited_in_text,
                is_chapter_figure_list_ask,
            )

            cite_or_list = (
                is_chapter_figure_list_ask(effective_query)
                or bool(figure_numbers_cited_in_text(effective_query))
                or bool(figure_numbers_cited_in_text(answer))
                or bool(activity_numbers_cited_in_text(effective_query))
                or bool(activity_numbers_cited_in_text(answer))
            )
            if llm_ok or cite_or_list:
                related = await _select_related_images_for_answer(
                    _image_select_question(query, effective_query),
                    _strip_code_fences(answer),
                    related,
                    retrieved_docs=docs,
                    chapter_ids=chapter_ids,
                )
            elif ENABLE_LLM_IMAGE_SELECT:
                related = []
        except asyncio.TimeoutError:
            logger.warning(
                "Image retrieval timed out after %.0fs for query=%r",
                IMAGE_RETRIEVAL_TIMEOUT_SEC,
                effective_query[:80],
            )
        except Exception as exc:
            logger.warning("Image retrieval failed: %s", exc)
        return related

    async def _panels(text: str) -> tuple[str, dict | None, dict | None]:
        # Thread: the panel fallback is a blocking LLM call.
        text, lesson = await asyncio.to_thread(
            safe_finalize_math_answer,
            text,
            effective_query,
            class_level=class_level,
            subject_name=subject_name,
            conversation_history=recent_hist,
        )
        text, experiment = await asyncio.to_thread(
            finalize_science_answer,
            text,
            effective_query,
            class_level=class_level,
            subject_name=subject_name,
        )
        return text, lesson, experiment

    related, (answer, math_lesson, science_experiment) = await asyncio.gather(
        _related_images(), _panels(answer)
    )
    if requested_figs_ns:
        related = _merge_cited_image_rows(requested_figs_ns, related)

    from app.services.chat_service.images import (
        attached_figure_numbers,
        figure_inventory_text,
        scrub_unknown_figure_cites,
    )
    from app.services.image_service.image_intent_extractor import is_chapter_figure_list_ask

    if is_chapter_figure_list_ask(effective_query) and related:
        answer = figure_inventory_text(related)
        math_lesson = science_experiment = None
    elif chapter_ids and related:
        # Final sync when cards attached: drop any remaining Fig. N that has no card
        # (partial DB hits / URL dedupe). Skip when retrieval returned [] so a timeout
        # does not strip DB-valid cites the first scrub already kept.
        answer = await asyncio.to_thread(
            lambda: scrub_unknown_figure_cites(
                answer,
                chapter_ids,
                question=query,
                attached_numbers=attached_figure_numbers(related),
            )
        )

    await _mentor_profile_after_turn(
        student_key,
        conv.resolved_topic or effective_query,
        understanding_scores,
    )
    if student_key and student_key.isdigit():
        from app.services.learning_intelligence.clients.lia_client import emit_chat_assistant_response

        emit_chat_assistant_response(
            student_user_id=int(student_key),
            subject_name=subject_name,
            chapter=chapter,
            topic=conv.resolved_topic or effective_query,
            agent_mode=agent_mode,
        )
    return answer, related, math_lesson, science_experiment


async def _match_ncert_answer(
    messages: list[dict],
    answer: str,
    token_limit: int | None,
    policy,
    meta: dict | None,
) -> str:
    """When the official NCERT answer is in the prompt and ours disagrees, re-solve once."""
    from app.services import answer_key

    note = answer_key.correction_note(messages, answer)
    if not note:
        if meta is not None and answer_key.official_answer_from_messages(messages):
            meta["ncert_answer_match"] = True
        return answer
    try:
        again = await _cs()._call_mistral_async(
            list(messages) + [{"role": "assistant", "content": answer}, {"role": "user", "content": note}],
            max_tokens=token_limit,
            empty_fallback="",
            temperature=0.0,
            mode="reason" if policy.mode == "fast" else policy.mode,
        )
    except Exception as exc:
        logger.warning("NCERT answer re-solve failed: %s", exc)
        return answer
    if (again or "").strip() and not answer_key.correction_note(messages, again):
        logger.info("NCERT answer re-solve accepted")
        if meta is not None:
            meta["ncert_answer_match"] = True
        return again.strip()
    if meta is not None:
        meta["ncert_answer_match"] = False
    return answer


async def _continue_correctly(
    messages: list[dict], sent: str, held: str, policy, token_limit: int | None
) -> str:
    """The rest of an answer whose next step was wrong. ``sent`` has reached the student already."""
    from app.services.equation_check import check_equations, correction_note
    from app.services.live_check import rest_of_answer

    report = check_equations(sent + held)
    # Numbers put right where that is safe; used when the second try is no better.
    fixed = report.text[len(sent):] if report.text.startswith(sent) else held
    if report.ok:
        return fixed
    note = (
        f"{correction_note(report)}\n\nThe student already has everything up to here:\n"
        f"\"{sent.strip()[-300:]}\"\nWrite only what comes after it, correctly. Do not repeat it."
    )
    try:
        again = await _cs()._call_mistral_async(
            list(messages) + [{"role": "assistant", "content": sent + held}, {"role": "user", "content": note}],
            max_tokens=token_limit,
            empty_fallback="",
            temperature=0.0,
            mode="reason" if policy.mode == "fast" else policy.mode,
        )
    except Exception as exc:
        logger.warning("corrected continuation failed: %s", exc)
        return fixed
    again = rest_of_answer(sent, again or "")
    second = check_equations(sent + again)
    if again.strip() and len(second.wrong) < len(report.wrong) and second.text.startswith(sent):
        return second.text[len(sent):]
    return fixed


async def _verified_answer(
    messages: list[dict],
    answer: str,
    policy,
    token_limit: int | None,
    subject_name: str,
    *,
    regenerate: bool = True,
    meta: dict | None = None,
) -> str:
    """SymPy-check every equation; fix wrong numbers, re-solve once if a step is wrong.

    Phase 1 items 3 and 5: the student never sees an equation that is false when we can tell.
    """
    from app.services.equation_check import check_equations, correction_note

    if regenerate:
        answer = await _match_ncert_answer(messages, answer, token_limit, policy, meta)
    report = check_equations(answer)
    if meta is not None and report.checked:
        meta["equations_checked"] = report.checked
        meta["equations_verified"] = report.ok
    if report.ok:
        return report.text
    if not regenerate:
        return report.text
    retry = list(messages) + [
        {"role": "assistant", "content": answer},
        {"role": "user", "content": correction_note(report)},
    ]
    try:
        again = await _cs()._call_mistral_async(
            retry,
            max_tokens=token_limit,
            empty_fallback="",
            temperature=0.0,
            mode="reason" if policy.mode == "fast" else policy.mode,
        )
    except Exception as exc:
        logger.warning("equation re-solve failed: %s", exc)
        return report.text
    second = check_equations(again or "")
    if (again or "").strip() and len(second.wrong) < len(report.wrong):
        if meta is not None:
            meta["equations_verified"] = second.ok
        logger.info("equation re-solve accepted (wrong %d -> %d)", len(report.wrong), len(second.wrong))
        return second.text
    return report.text


def _answer_policy(query: str, subject_name: str, answer_type: str, math_override: str, *, voice: bool):
    """Fast / reason / hard for this turn (see app.services.answer_policy)."""
    from app.services.answer_policy import choose_policy

    return choose_policy(
        query,
        subject_name=subject_name,
        answer_type=answer_type,
        question_type=detect_question_type(query),
        math_solved=bool(math_override),
        voice=voice,
    )


async def _asked_pictures(query: str, history: list[dict] | None, chapter_ids: list[str] | None) -> list[dict] | None:
    """The pictures the student asked to see, found before the words are written so that both agree. None: not ready yet."""
    from app.services.image_service.caption_search import search_chapter_figures

    topic = query
    if not _image_hint_terms(query):  # "show me a picture": of what we were just talking about
        topic = f"{query} {next((str(t.get('content') or '') for t in reversed(history or []) if t.get('role') == 'user'), '')}".strip()
    try:
        async with asyncio.timeout(8):
            found = await asyncio.to_thread(search_chapter_figures, topic, chapter_ids, explicit=True)
            return await _select_related_images_for_answer(topic, f"The student wants to see this: {topic}", found, retrieved_docs=[], chapter_ids=chapter_ids)
    except TimeoutError:  # just after a restart; the search goes on in its thread and is ready for the next ask
        logger.warning("asked pictures: not ready in time")
        return None
    except Exception as exc:
        logger.warning("asked pictures not found: %s", type(exc).__name__)
        return []


async def _whole_chapter_stream(
    query: str, *, typed: str = "", collection_name: str, chapter_ids: list[str] | None, class_level: str, board: str,
    subject_name: str, chapter: str, chapter_names: list[str] | None, history: list[dict] | None,
    agent_mode: str | None, prefers_short: bool, explained_points: list[str] | None,
    lesson_context: str | None, student_key: str, meta: dict | None,
    emit_images: Callable[[list[dict]], Awaitable[None]] | None, photo: Any | None = None,
    spoken: bool = False, mark: Callable[[str], None] = lambda step: None,
    lab: Callable[[str], Awaitable[None]] | None = None, words_done: Callable[[], Awaitable[None]] | None = None,
) -> AsyncIterator[str]:
    """Typed chat, and voice calls (``spoken``), answered from the whole chapter (see chat_brain). Yields nothing when the older route
    must answer: the walkthrough's Continue button, or a chapter with no stored text."""
    from app.services import chat_brain
    from app.services.answer_guard import check_in_verdict, verdict_block
    from app.services.image_service.image_intent_extractor import (
        activity_numbers_cited_in_text, figure_numbers_cited_in_text, is_chapter_figure_list_ask,
    )
    from app.services.exact_sum import ResultLast
    from app.services.live_check import LiveCheck

    looking_for = chat_brain.about(f"{query} {photo.retrieval_query}" if photo else query, history)
    text, chunks, in_parts = await chat_brain.load_chapter(collection_name, chapter_ids, chapter_names, looking_for)
    if not text:
        return
    mark("book")
    if spoken:  # "seven times eight" is checked like "7 times 8"
        from app.services.answer_match import words_to_number

        typed = words_to_number(typed or query)
        if table := chat_brain.spoken_table(typed):
            query = typed = table
    place = dict(subject_name=subject_name, chapter=chapter, board=board, class_level=class_level)
    signed_in = bool(student_key and student_key.isdigit())
    if signed_in:
        try:
            left = await asyncio.to_thread(
                _topics_left_reply, user_id=int(student_key), query=query, chapter_ids=chapter_ids, **place
            )
        except Exception:
            left = None
        if left:
            yield left
            return
    # The same list as the Mastered menu. Left to itself, the AI names subtopics as topics, differently each time.
    listed, toc = await asyncio.to_thread(_chapter_topics_answer, query, chapter_ids, spoken=spoken, **place)
    if listed:
        yield listed
        return
    said = typed if spoken else query
    verdict = check_in_verdict(said, history, class_level=class_level or "") if chat_brain.looks_like_an_answer(said) else None
    notes = chat_brain.spoken_notes(typed) if spoken else chat_brain.notes_for(typed or query, prefers_short=prefers_short)
    agent = "" if spoken else _normalize_agent_mode(agent_mode)  # the voice server sends "ask" for every turn
    if agent == "practice":
        notes.append("Practice mode: mark what the student just answered, if anything, then give ONE next question. "
                     "After a first wrong try give one hint and let them try again, not the answer.")
    elif agent == "ask":
        notes.append("Quick question mode: under 60 words, no question at the end.")
    wants_pictures = not photo and bool(
        _is_image_request(query) or is_chapter_figure_list_ask(query)
        or figure_numbers_cited_in_text(query) or activity_numbers_cited_in_text(query)
    )
    asked_pictures = await _asked_pictures(query, history, chapter_ids) if wants_pictures else None
    if photo:
        notes = [n for n in notes if n == chat_brain.DANGER_NOTE]  # the length rules are for typed questions
        notes.append("The student sent a photo with this message. What it says:\n" + photo.tutor_prompt_block + "\n" + (photo.math_prompt_block or "")
                     + "\nFirst write the question you read in the photo in one short line, so that the student can check it. If the photo shows their own working, "
                     "work the sum out yourself first, then say which step is right and where the first mistake is. Simple words, short lines.")
    if asked_pictures:
        notes.append("The app shows these textbook pictures right under your reply: "
                     + "; ".join(str(r.get("caption") or r.get("figure_number") or "a picture")[:160] for r in asked_pictures[:5])
                     + ". Talk only about these pictures, and say only what these captions and the chapter tell, because you cannot see them yourself. "
                     "1 to 3 short sentences on what to look at, then answer anything else asked. Never say that you cannot show or draw pictures.")
    elif wants_pictures and asked_pictures is None:
        notes.append("The textbook pictures are still loading. If the student asked to SEE one, say in one short sentence that the picture is still loading and to ask again "
                     "in a minute, then tell in words what it looks like. Never say that you cannot show pictures.")
    elif asked_pictures is not None:
        notes.append("NO picture is shown under this reply, even if earlier replies had one: none was found for this. Never write that a picture is below. If the student asked to SEE one, say so kindly in a few words and describe it "
                     "in words instead. If they only asked what an activity, figure or exercise is about, just answer from the chapter.")
    if verdict is not None:
        notes.append(verdict_block(verdict))
    else:
        notes.append(await chat_brain.worked_answer(typed or query, history, 1.5 if spoken else chat_brain.SOLVE_SEC))
    notes.append(active_topic_lesson_block(lesson_context))
    notes.append(toc)
    # With a chat behind it, "next" means what follows the last message; the app's own guess jumped elsewhere.
    asked = typed if typed and history and len(typed.split()) <= 3 and not spoken else query
    messages = chat_brain.build_messages(
        asked, text, parts=in_parts, class_level=class_level, subject=subject_name, chapter=chapter, history=history, notes=notes,
        spoken=spoken,
    )
    small = chat_brain.build_messages(
        asked, chat_brain.best_parts(chunks, looking_for, chat_brain.SMALL_CHARS), parts=True, turns_kept=4,
        class_level=class_level, subject=subject_name, chapter=chapter, history=history, notes=notes, spoken=spoken,
    )
    mark("prompt")
    policy = _answer_policy(query, subject_name, "explanation", "", voice=False)
    hard = policy.mode == "hard" and not spoken
    limit = 350 if spoken else 1200 + (policy.extra_tokens if hard else 0)
    finish: dict[str, Any] = {}
    live = LiveCheck(query=query, verdict=verdict, docs=chunks, chapter_ids=chapter_ids, chapter_names=chapter_names)
    from app.services.image_service.caption_search import search_chapter_figures

    # Found while the answer is being written; which ones to show is decided against the finished answer.
    # Captions only (about 1 s): the full ranking took up to 22 s on a chapter's first question.
    found_task = None
    if asked_pictures is None and len(query.split()) > 2 and not (_is_mathematics_subject(subject_name) and re.search(r"\d", query)):
        found_task = _observe(asyncio.create_task(asyncio.to_thread(
            search_chapter_figures, query, chapter_ids, explicit=False
        )))
    parts: list[str] = []
    started = False
    # Whole sentences and lines only: the sum checker read "7 × 7 = 4" before the "9" came and showed 499.
    whole, result_last = _StockCheckinTail(), ResultLast()
    if spoken:
        result_last.flush()  # spoken words have no lines: it would hold back the first sentence
    try:
        async for token in chat_brain.stream_answer(
            messages, small=small, max_tokens=limit, mode="hard" if hard else "fast", finish=finish,
            indic=bool(chat_brain.INDIC_LETTERS.search(typed or query)) and not spoken,
            hedge=chat_brain.VOICE_HEDGE_SEC if spoken else None,
        ):
            if not started:
                mark("AI")
            started = True
            token = result_last.feed(whole.feed(token))
            token = await live.feed(token) if token else ""
            if token:
                parts.append(token)
                yield token
        if not started:
            return
        tail = result_last.feed(whole.flush()) + result_last.flush()
        tail = await live.feed(tail) if tail else ""
        if tail:
            parts.append(tail)
            yield tail

        async def _put_right(sent: str, held: str) -> str:
            if sent.strip():
                return await _continue_correctly(messages, sent, held, policy, limit)
            return await _verified_answer(messages, held, policy, limit, subject_name, meta=meta)

        rest = await live.finish(_put_right)
        if rest:
            parts.append(rest)
            yield rest
    except Exception as exc:
        logger.warning("whole-chapter answer stopped: %s: %s", type(exc).__name__, exc)
        if not "".join(parts).strip():
            return  # nothing on screen yet: the older route answers
        finish["reason"] = "length"
    answer = "".join(parts)
    if not answer.strip():
        return
    if words_done:
        await words_done()
        yield ""

    outside = bool(chat_brain._OUTSIDE.search(answer[:200]))
    docs = [] if outside or len(answer.split()) < 12 else chat_brain.passages_behind(answer, chunks)
    if meta is not None:
        # False shows "Not found in your chapter": only for a real answer from outside it, not for a kind word.
        meta["sources"], meta["grounded"] = sources_from_docs(docs), True if docs else (
            False if outside or re.match(r"\W*(who|what|when|where|which|why|how)\b", typed or query, re.I) else None)
        meta["answer_mode"] = policy.mode
        if finish.get("reason") == "length":
            meta["truncated"] = True
        if docs:
            from app.services.voice_tutor import topic_key

            key, seen = topic_key(query), list(explained_points or [])
            meta["explained_points"] = (seen + [key] if key and key not in seen else seen)[-20:]
    from app.services.problem_log import log_turn

    log_turn(query, answer, history, dict(meta or {}), subject=subject_name or "", class_level=class_level or "",
             chapter=chapter or "", channel="voice" if spoken else "chat", answer_mode=policy.mode)

    async def _pictures() -> list[dict]:
        if asked_pictures is not None:
            return asked_pictures
        if found_task is None or not docs or len(answer.split()) < 30:
            return []
        found = await found_task
        return await _select_related_images_for_answer(query, answer, found, retrieved_docs=docs, chapter_ids=chapter_ids)

    async def _lab() -> None:
        # "Hi!" answered with "How can I help you with squares?" is not about squares.
        told = " ".join(s for s in re.split(r"(?<=[.!?])\s+", answer) if not s.endswith("?"))
        if lab and len(told.split()) >= 10 and not _HELLO.match(query) and not chat_brain._OUTSIDE.search(answer):
            await lab(told)

    async def _topic() -> None:
        if not signed_in or not docs:
            return
        from app.modules.student_learning.topic_progress import record_turn_topic_progress, turn_topic_tag
        from app.services.learning_intelligence.clients.lia_client import emit_chat_user_question

        turn = dict(query=query, chapter_ids=chapter_ids, **place)
        pages = _top_doc_pages(docs)
        _in_background(record_turn_topic_progress, student_user_id=int(student_key), doc_pages=pages, scope_title=None, **turn)
        _in_background(
            emit_chat_user_question, student_user_id=int(student_key), school_id=None, understanding_scores=None,
            agent_mode=agent_mode, last_assistant=next((t.get("content") or "" for t in reversed(history or []) if t.get("role") == "assistant"), ""), **turn,
        )
        if meta is not None:
            meta["topic_tag"] = await asyncio.to_thread(lambda: turn_topic_tag(doc_pages=pages, scope_title=None, **turn))

    pictures, *_ = await asyncio.gather(
        asyncio.wait_for(_pictures(), chat_brain.EXTRAS_SEC), asyncio.wait_for(_topic(), chat_brain.EXTRAS_SEC),
        asyncio.wait_for(_lab(), chat_brain.EXTRAS_SEC),
        return_exceptions=True,
    )
    if isinstance(pictures, BaseException):
        logger.warning("pictures skipped: %s: %s", type(pictures).__name__, pictures)
        pictures = []
    if emit_images:
        await emit_images(pictures)
        yield ""


_HELLO = re.compile(r"^\W*(?:hi|hello|hey|good (?:morning|afternoon|evening|night)|thanks?|thank you|bye|how are you|can you hear)\b", re.I)


async def _voice_lab(query, answer, class_level, subject_name, emit_maths, emit_science) -> None:
    """The interactive panel that fits a spoken answer, if one does. From the ready-made ones only, so no AI call."""
    from app.services.math_lesson.service import safe_finalize_math_answer
    from app.services.science_experiment.service import finalize_science_answer

    try:
        if emit_maths and _is_mathematics_subject(subject_name):
            _, panel = await asyncio.to_thread(
                safe_finalize_math_answer, answer, query, class_level=class_level, subject_name=subject_name,
                allow_fallback=True,  # no history: an old topic's lab must not follow a new question
            )
            emit = emit_maths
        elif emit_science and _is_science_subject(subject_name):
            _, panel = await asyncio.to_thread(
                finalize_science_answer, answer, query, class_level=class_level, subject_name=subject_name, allow_llm_pass2=False,
            )
            emit = emit_science
        else:
            return
    except Exception as exc:
        logger.warning("voice lab skipped: %s", type(exc).__name__)
        return
    if panel:
        await emit(panel, answer)


async def chapter_aware_qa_stream(
    query: str,
    *,
    collection_name: str,
    chapter_ids: list[str] | None = None,
    class_level: str = "",
    board: str = "",
    subject_name: str = "",
    chapter: str = "",
    chapter_names: list[str] | None = None,
    emit_related_images: Callable[[list[dict]], Awaitable[None]] | None = None,
    emit_clean_answer: Callable[[str], Awaitable[None]] | None = None,
    emit_math_lesson: Callable[[dict | None, str], Awaitable[None]] | None = None,
    emit_science_experiment: Callable[[dict | None, str], Awaitable[None]] | None = None,
    conversation_history: list[dict] | None = None,
    conversation_memory: Any | None = None,
    student_name: str = "",
    student_key: str = "",
    voice_mode: bool = False,
    tutor_state: str = "TEACHING",
    understanding_scores: dict | None = None,
    learner_snapshot: dict | None = None,
    pipeline_timing: Any | None = None,
    agent_mode: str | None = None,
    quiz_pending: bool = False,
    quiz_question: str = "",
    quiz_attempts: int = 0,
    explained_points: list[str] | None = None,
    nest_intent: str | None = None,
    dialogue_act: str | None = None,
    filler_phrase_played: str | None = None,
    affect_trajectory: list[str] | None = None,
    voice_metadata_out: dict | None = None,
    image_ids: list[str] | None = None,
    student_user_id: int | None = None,
    emit_status: Callable[[dict], Awaitable[None]] | None = None,
    prefers_short: bool = False,
    quiz_state: dict | None = None,
    overview_part: int | None = None,
    lesson_context: str | None = None,
) -> AsyncIterator[str]:
    """
    Streaming version of chapter_aware_qa.

    Optionally invokes *emit_related_images* when ranked images are ready
    (usually during the first tokens, without blocking retrieval).
    """
    import time

    began = time.perf_counter()
    typed = query  # "next" becomes the next topic's name below

    def _mark(step: str) -> None:
        """When each step ended, in ms from the start: the voice server's timeline shows them."""
        if voice_mode and voice_metadata_out is not None:
            voice_metadata_out.setdefault("timing", {}).setdefault(step, round((time.perf_counter() - began) * 1000))

    if overview_part and not voice_mode:
        from app.services.voice_chapter_vocab import is_chapter_overview_request

        # The Continue button: whatever its label, this turn is the next walkthrough part.
        if not is_chapter_overview_request(query):
            query = f"Explain this chapter (part {int(overview_part)})"
    # "ok, next" / "continue" has no topic words: teach the next chapter topic in book order.
    if chapter_ids and not quiz_pending:
        from app.services.next_topic import next_topic_query

        try:
            _nq = await asyncio.to_thread(
                next_topic_query,
                query,
                conversation_history,
                chapter_ids=chapter_ids,
                board=board,
                class_level=class_level,
                subject_name=subject_name,
                chapter=chapter or ((chapter_names or [""])[0]),
                student_key=student_key or "",
            )
        except Exception:
            _nq = None
        if _nq:
            query = _nq
    try:
        from app.modules.monitoring.activity import bind_request_surface

        mode = (agent_mode or "").strip().lower()
        if mode in ("free", "ask", "practice", "explain"):
            bind_request_surface(agent_mode=mode, voice_mode=False, feature="assistant")
        else:
            bind_request_surface(
                agent_mode=None,
                voice_mode=bool(voice_mode),
                feature="voice" if voice_mode else "chat",
            )
    except Exception:
        pass
    from app.config import CONTEXT_CHAR_BUDGET, EARLY_IMAGE_MIN_CHARS, RETRIEVAL_K, VOICE_EARLY_IMAGE_MIN_CHARS, VOICE_MAX_TOKENS, VOICE_CONTEXT_CHAR_BUDGET, VOICE_RETRIEVAL_K
    from app.services.conversation_context import resolve_conversation_context, should_retrieve_images
    from app.services.conversation_memory import format_memory_for_prompt, prepare_conversation_inputs
    from app.services.image_service.textbook_image_retrieval import early_related_images_for_query
    from app.services.math_lesson.service import safe_finalize_math_answer
    from app.services.science_experiment.service import finalize_science_answer
    from app.services.section_retrieval import retrieve_for_tutor_query, voice_context_budget

    retrieval_k = VOICE_RETRIEVAL_K if voice_mode else RETRIEVAL_K
    context_budget = VOICE_CONTEXT_CHAR_BUDGET if voice_mode else CONTEXT_CHAR_BUDGET

    if voice_mode:
        from app.services.voice_stt_postprocess import (
            INCOMPLETE_UTTERANCE_REPLY,
            is_incomplete_voice_utterance,
        )

        if is_incomplete_voice_utterance(query) and not image_ids:
            if emit_related_images:
                await emit_related_images([])
            yield INCOMPLETE_UTTERANCE_REPLY
            return

    if emit_status:
        await emit_status({"type": "status", "stage": "searching"})
        yield ""  # flush: main.py only sends queued events between tokens

    from app.services.voice_ack import resolve_dialogue_act

    # LLM-first: closing/ack/intro skip chapter RAG (voice + text) but still call the model.
    from app.services.chapter_scope import is_misheard_confirmation_reply, resolve_chapter_awareness_turn

    dialogue_act_resolved = resolve_dialogue_act(
        query, dialogue_act=dialogue_act, quiz_pending=quiz_pending
    )
    if dialogue_act_resolved and is_misheard_confirmation_reply(query, conversation_history):
        dialogue_act_resolved = None
    # "Yes" to a specific tutor offer continues the lesson — do not skip chapter retrieval.
    from app.services.chat_service.dialogue import _is_accepting_tutor_continue_offer as _accept_offer

    if dialogue_act_resolved in ("ack", "closing") and _accept_offer(
        query, conversation_history
    ):
        dialogue_act_resolved = None
    skip_retrieval = bool(dialogue_act_resolved)

    from app.services.chat_service.turn_rules import asks_for_short_answers, build_turn_rules, is_non_answer

    prefers_short = bool(prefers_short or asks_for_short_answers(query))
    # Text chat quiz: the client holds the open questions; voice keeps its own quiz in NestJS.
    quiz_feedback_block = ""
    quiz_state_out: dict | None = quiz_state if isinstance(quiz_state, dict) else None
    if not voice_mode and quiz_state_out is not None:
        from app.services import quiz_grading

        if quiz_grading.has_open_questions(quiz_state_out) and not is_non_answer(query):
            grades = await quiz_grading.grade_quiz_answer(quiz_state_out, query)
            if grades and not quiz_grading.is_not_an_answer(grades):
                quiz_state_out = quiz_grading.apply_grades(quiz_state_out, grades)
                quiz_feedback_block = quiz_grading.build_feedback_block(quiz_state_out, grades)
                # A quiz answer ("1-b, 2-a") is not a chapter question: no retrieval, no scope gate.
                dialogue_act_resolved = None
                skip_retrieval = True
                if not quiz_grading.has_open_questions(quiz_state_out):
                    quiz_state_out = None
    if voice_metadata_out is not None and not voice_mode:
        voice_metadata_out["quiz_state"] = quiz_state_out
        voice_metadata_out["prefers_short"] = prefers_short

    photo = None
    if image_ids and student_user_id is not None and not voice_mode:
        from app.modules.image_understanding.service import understand as read_photo

        if emit_status:
            await emit_status({"type": "image_processing"})
            yield ""
        photo = await read_photo(
            image_ids, query, user_id=int(student_user_id), class_level=class_level, subject_name=subject_name, board=board
        )
        if photo and emit_status:
            await emit_status({
                "type": "image_understood", "image_type": photo.result.image_type, "intent": photo.intent, "confidence": photo.result.confidence,
            })
    if not (image_ids and photo is None) and not quiz_feedback_block and not overview_part:
        answered = False

        async def lab(answer: str) -> None:
            await _voice_lab(query, answer, class_level, subject_name, emit_math_lesson, emit_science_experiment)

        async def words_done() -> None:
            # The voice server speaks the last sentence now, not after the pictures are found.
            if emit_status:
                await emit_status({"type": "text_end"})

        async for piece in _whole_chapter_stream(
            query if (query or "").strip() or not photo else "Please help me with what is in this photo.", typed=typed, photo=photo, collection_name=collection_name, chapter_ids=chapter_ids, class_level=class_level, board=board,
            subject_name=subject_name, chapter=chapter, chapter_names=chapter_names, history=conversation_history,
            agent_mode=agent_mode, prefers_short=prefers_short, explained_points=explained_points,
            lesson_context=lesson_context, student_key=student_key, meta=voice_metadata_out,
            emit_images=emit_related_images, spoken=voice_mode, mark=_mark,
            lab=lab if voice_mode else None, words_done=words_done if voice_mode else None,
        ):
            answered = True
            yield piece
        if answered:
            return

    recent_hist, session_mem = prepare_conversation_inputs(
        conversation_history,
        memory=conversation_memory,
        chapter=chapter,
    )

    voice_ctx: dict[str, Any] = {}
    student_affect = None
    # Voice: affect (may call the LLM) and learner profile (Redis) don't feed retrieval,
    # so they run while retrieval does and are awaited before the prompt is built.
    affect_task: asyncio.Task | None = None
    profile_task: asyncio.Task | None = None
    # Text: learner profile + understanding; both modes: LIA guidance. Prefetched alongside
    # retrieval and only used when chapter-awareness keeps the student's question unchanged.
    mentor_task: asyncio.Task | None = None
    guidance_task: asyncio.Task | None = None
    prefetch_query = ""
    if voice_mode:
        last_assistant_pre = ""
        for turn in reversed(recent_hist or []):
            if (turn.get("role") or "").lower() == "assistant":
                last_assistant_pre = (turn.get("content") or "").strip()
                break
        from app.services.student_affect import evaluate_student_affect_async

        affect_task = _observe(
            asyncio.create_task(
                evaluate_student_affect_async(
                    query,
                    last_assistant=last_assistant_pre,
                    tutor_state=tutor_state or "TEACHING",
                )
            )
        )
        if student_key and learner_snapshot is None:
            from app.services.learner_profile import load_learner_profile

            profile_task = _observe(asyncio.create_task(load_learner_profile(student_key)))

    def _drop_voice_presteps() -> None:
        for task in (affect_task, profile_task, mentor_task, guidance_task):
            if task is not None and not task.done():
                task.cancel()

    async def _finish_voice_presteps() -> None:
        nonlocal student_affect, understanding_scores, learner_snapshot
        if affect_task is not None:
            from app.services.student_affect import merge_affect_trajectory, rapport_from_trajectory

            student_affect = await affect_task
            understanding_scores = student_affect.to_understanding_scores()
            merged_trajectory = merge_affect_trajectory(
                affect_trajectory, student_affect.primary
            )
            session_mem.affect_trajectory = merged_trajectory
            if student_affect.primary in ("excited", "affirmation", "curious"):
                session_mem.last_positive_moment = query[:120]
            session_mem.engagement_trend = (
                session_mem.engagement_trend * 0.7 + student_affect.engagement * 0.3
            )
            voice_ctx["affect"] = student_affect
            voice_ctx["affect_trajectory"] = merged_trajectory
            voice_ctx["rapport_hint"] = rapport_from_trajectory(merged_trajectory)
        if profile_task is not None:
            profile = await profile_task
            learner_snapshot = profile.snapshot().__dict__

    conv = resolve_conversation_context(
        query,
        conversation_history=recent_hist,
        chapter=chapter,
        memory=session_mem,
    )
    _apply_agent_mode(conv, agent_mode)
    retrieval_query = conv.retrieval_query or query
    # "yes" to "Would you like a real-life example of …?" searches for that offer, not "yes".
    from app.services.chat_service.dialogue import offer_followup_query

    offer_query = offer_followup_query(query, recent_hist)
    if offer_query != query:
        retrieval_query = offer_query
    elif not skip_retrieval:
        retrieval_query = await _llm_retrieval_query(
            query, recent_hist, chapter, retrieval_query, voice=voice_mode
        )
    _mark("question")
    from app.services.chat_service.turn_rules import wants_new_content

    # "Teach me something new" has no topic words of its own — search the chapter itself.
    if wants_new_content(query) and (chapter or chapter_names):
        retrieval_query = chapter or chapter_names[0]

    image_block = ""
    math_override = ""
    from app.services.answer_guard import check_in_verdict, scrub_false_praise, verdict_block

    check_in = check_in_verdict(query, conversation_history, class_level=class_level or "")
    prefer_image_over_rag = False
    if image_ids and student_user_id is not None:
        if emit_status:
            await emit_status({"type": "image_processing"})
            yield ""
        from app.modules.image_understanding.service import understand as understand_images
        from app.modules.image_understanding.prompts import image_should_override_chapter_rag

        bundle = photo or await understand_images(  # the photo is deleted once it has been read
            image_ids,
            query,
            user_id=int(student_user_id),
            class_level=class_level,
            subject_name=subject_name,
            board=board,
        )
        if bundle:
            image_block = bundle.tutor_prompt_block
            math_override = bundle.math_prompt_block
            prefer_image_over_rag = image_should_override_chapter_rag(bundle.result)
            if bundle.retrieval_query:
                retrieval_query = bundle.retrieval_query
            if not (query or "").strip() and bundle.retrieval_query:
                query = bundle.retrieval_query
                conv = resolve_conversation_context(
                    query,
                    conversation_history=recent_hist,
                    chapter=chapter,
                    memory=session_mem,
                )
                _apply_agent_mode(conv, agent_mode)
            if emit_status:
                await emit_status(
                    {
                        "type": "image_understood",
                        "image_type": bundle.result.image_type,
                        "intent": bundle.intent,
                        "confidence": bundle.result.confidence,
                    }
                )

    if voice_mode:
        context_budget = voice_context_budget(context_budget, retrieval_query)

    if student_key and student_key.isdigit():
        prefetch_query = query
        prefetch_topic = conv.resolved_topic or query
        if not voice_mode and learner_snapshot is None:
            mentor_task = _observe(
                asyncio.create_task(
                    _mentor_profile_for_turn(student_key, query, recent_hist, prefetch_topic)
                )
            )

        async def _turn_guidance() -> dict | None:
            from app.services.learning_intelligence.clients.lia_client import get_guidance_for_turn_async

            scores = understanding_scores
            if affect_task is not None:
                scores = (await affect_task).to_understanding_scores()
            elif mentor_task is not None:
                scores = (await mentor_task)[1]
            return await get_guidance_for_turn_async(
                student_user_id=int(student_key),
                query=prefetch_query,
                topic=prefetch_topic,
                subject_name=subject_name,
                chapter=chapter,
                chapter_ids=chapter_ids,
                class_level=class_level,
                board=board,
                agent_mode=agent_mode,
                understanding_scores=scores,
            )

        guidance_task = _observe(asyncio.create_task(_turn_guidance()))

    def _prefetch_valid() -> bool:
        return bool(prefetch_query) and (effective_query or "").strip() == prefetch_query.strip()

    async def _guidance_result() -> dict | None:
        """Hints about this student. On a call they may hold the answer back only briefly."""
        if voice_mode:
            await asyncio.wait({guidance_task}, timeout=0.25)
            if not guidance_task.done():
                guidance_task.cancel()
                return None
        return await guidance_task

    from app.services.section_heading import HeadingScope

    if skip_retrieval or prefer_image_over_rag:
        docs, scope, section_instruction = [], HeadingScope(kind="general"), ""
        if prefer_image_over_rag:
            section_instruction = (
                "STUDENT IMAGE TURN: Answer only from the uploaded image and the student's "
                "question about it. Do not use unrelated chapter stories or characters."
            )
        if pipeline_timing is not None:
            pipeline_timing.mark_rag_done()
    elif voice_mode:
        docs, scope, section_instruction = await asyncio.to_thread(
            retrieve_for_tutor_query,
            retrieval_query,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            k=retrieval_k,
            context_chars=context_budget,
        )
        if pipeline_timing is not None:
            pipeline_timing.mark_rag_done()
    else:
        docs, scope, section_instruction = await asyncio.to_thread(
            retrieve_for_tutor_query,
            retrieval_query,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            k=retrieval_k,
            context_chars=context_budget,
        )

    if student_key and student_key.isdigit() and chapter_ids and not skip_retrieval and not prefer_image_over_rag:
        try:
            left_reply = await asyncio.to_thread(
                _topics_left_reply,
                user_id=int(student_key),
                query=query,
                chapter_ids=chapter_ids,
                subject_name=subject_name,
                chapter=chapter,
                board=board,
                class_level=class_level,
            )
            if left_reply:
                _drop_voice_presteps()
                if emit_related_images:
                    await emit_related_images([])
                yield left_reply
                return
        except Exception:
            logger.exception("topics-left reply failed (stream)")

    if not skip_retrieval and not prefer_image_over_rag:
        try:
            topics_reply = await asyncio.to_thread(
                _chapter_topics_list_reply,
                query=query,
                chapter_ids=chapter_ids,
                subject_name=subject_name,
                chapter=chapter,
                board=board,
                class_level=class_level,
                docs=docs,
                spoken=bool(voice_mode),
            )
            if topics_reply:
                _drop_voice_presteps()
                if emit_related_images:
                    await emit_related_images([])
                yield topics_reply
                return
        except Exception:
            logger.exception("chapter topics list reply failed (stream)")
    _mark("search")

    if skip_retrieval:
        early, effective_query, coverage_guidance = None, query, ""
    else:
        early, effective_query, _assessment, coverage_guidance = await resolve_chapter_awareness_turn(
            query,
            docs=docs,
            conversation_history=recent_hist,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            board=board,
            class_level=class_level,
            subject_name=subject_name,
            scope_query=retrieval_query,
            spoken=voice_mode,
        )
    if early:
        _drop_voice_presteps()
        if emit_related_images:
            await emit_related_images([])
        yield early
        return
    gap_early, coverage_guidance = _gap_check_decision(
        query,
        recent_hist,
        coverage_guidance,
        chapter_ids=chapter_ids,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
        chapter=chapter,
    )
    if gap_early:
        _drop_voice_presteps()
        if emit_related_images:
            await emit_related_images([])
        yield gap_early
        return
    if not coverage_guidance and docs:
        from app.services.chapter_scope import in_context_guidance

        coverage_guidance = in_context_guidance(query, docs, spoken=voice_mode)
    if not skip_retrieval and not prefer_image_over_rag and _query_changed(
        effective_query, query, retrieval_query
    ):
        docs, scope, section_instruction = await asyncio.to_thread(
            retrieve_for_tutor_query,
            effective_query,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            k=retrieval_k,
            context_chars=context_budget,
        )

    if docs and wants_new_content(query):
        docs = _least_discussed_first(docs, recent_hist)

    _mark("topic check")
    await _finish_voice_presteps()

    use_text_format = _voice_should_use_text_format(
        subject_name,
        voice_mode=voice_mode,
        understanding_scores=understanding_scores,
        query=effective_query,
        heading_scope=scope,
    )
    if skip_retrieval:
        use_text_format = False
    voice_live_teaching = voice_mode and not use_text_format

    img_allowed = should_retrieve_images(
        conv,
        chapter_ids=chapter_ids,
        heading_scope_kind=scope.kind,
        subject_name=subject_name,
        voice_mode=voice_mode,
    )
    if skip_retrieval or prefer_image_over_rag:
        img_allowed = False
        if emit_related_images:
            await emit_related_images([])
    img_top_n = _image_top_n_for_scope(scope, docs=docs)
    if not docs and not coverage_guidance and not skip_retrieval and not image_block:
        # Nothing retrieved: a follow-up builds on the conversation; a new question is bridged or
        # politely refused by the model instead of a canned "couldn't find this" line.
        coverage_guidance = _no_excerpt_guidance(chapter, chapter_names)

    if emit_related_images and not img_allowed:
        await emit_related_images([])

    if student_key and student_key.isdigit():
        from app.services.learning_intelligence.clients.lia_client import emit_chat_user_question

        last_assistant = ""
        for turn in reversed(recent_hist or []):
            if (turn.get("role") or "").lower() == "assistant":
                last_assistant = (turn.get("content") or "").strip()
                break
        _in_background(
            emit_chat_user_question,
            student_user_id=int(student_key),
            school_id=None,
            query=effective_query,
            subject_name=subject_name,
            chapter=chapter,
            chapter_ids=chapter_ids,
            class_level=class_level,
            board=board,
            understanding_scores=understanding_scores,
            agent_mode=agent_mode,
            last_assistant=last_assistant,
        )
        from app.modules.student_learning.topic_progress import record_turn_topic_progress

        scope_title = None
        if getattr(scope, "matched", None) is not None:
            scope_title = getattr(scope.matched, "title", None)
        _in_background(
            record_turn_topic_progress,
            student_user_id=int(student_key),
            query=offer_query if effective_query == query else effective_query,
            doc_pages=_turn_pages(scope, docs),
            chapter_ids=chapter_ids,
            subject_name=subject_name,
            chapter=chapter,
            board=board,
            class_level=class_level,
            scope_title=scope_title,
        )
        if voice_metadata_out is not None and not voice_mode:  # a chip in text chat only
            from app.modules.student_learning.topic_progress import turn_topic_tag

            voice_metadata_out["topic_tag"] = await asyncio.to_thread(
                lambda: turn_topic_tag(
                    query=offer_query if effective_query == query else effective_query,
                    doc_pages=_turn_pages(scope, docs),
                    chapter_ids=chapter_ids,
                    subject_name=subject_name,
                    chapter=chapter,
                    board=board,
                    class_level=class_level,
                    scope_title=scope_title,
                )
            )

    # Thread: may fetch the chapter and (once per chapter, cached) build its outline.
    overview_info: dict = {}
    toc_block, docs = await asyncio.to_thread(
        _chapter_toc_for_overview,
        query=effective_query,
        chapter_ids=chapter_ids,
        subject_name=subject_name,
        chapter=chapter,
        board=board,
        class_level=class_level,
        docs=docs,
        # Voice reads the whole walkthrough aloud; parts + Continue are a text-chat button.
        overview_part=overview_part,
        split_parts=not voice_mode,
        part_out=overview_info,
    )
    if overview_info.get("overview") or skip_retrieval:
        context = _join_context_within_budget(
            docs, char_budget=_overview_doc_budget(overview_info, context_budget)
        )
    else:
        context = await asyncio.to_thread(
            _context_with_brief,
            docs,
            context_budget,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            query=effective_query,
        )
    if overview_info.get("topic_keys") and student_key and str(student_key).isdigit():
        from app.modules.student_learning.topic_progress import record_turn_topic_progress as _rtp

        _in_background(
            _rtp,
            student_user_id=int(student_key),
            query="",
            chapter_ids=chapter_ids,
            subject_name=subject_name,
            chapter=chapter,
            board=board,
            class_level=class_level,
            extra_keys=list(overview_info["topic_keys"]),
        )
        if voice_metadata_out is not None and not voice_mode:  # a chip in text chat only
            from app.modules.student_learning.topic_progress import turn_topic_tag

            voice_metadata_out["topic_tag"] = await asyncio.to_thread(
                lambda: turn_topic_tag(
                    query="",
                    chapter_ids=chapter_ids,
                    subject_name=subject_name,
                    chapter=chapter,
                    board=board,
                    class_level=class_level,
                    extra_keys=list(overview_info["topic_keys"]),
                )
            )
    overview_parts: tuple[int, int] | None = None
    if overview_info.get("overview") and int(overview_info.get("parts") or 1) > 1:
        overview_parts = (int(overview_info["part"]), int(overview_info["parts"]))
    if skip_retrieval:
        context = (quiz_state or {}).get("context", "") if quiz_feedback_block else ""
    if voice_metadata_out is not None and not skip_retrieval and not prefer_image_over_rag:
        # Where in the book the answer came from, for the "From your textbook" chip.
        voice_metadata_out["sources"] = sources_from_docs(docs)
        voice_metadata_out["grounded"] = bool(docs)
    if toc_block:
        context = f"{toc_block}\n\n{context}".strip() if context else toc_block
    logger.info(
        "[VOICE-TURN] mode=%s docs=%d ctx_chars=%d sufficient=%s q=%r rq=%r act=%r",
        "voice" if voice_live_teaching else ("voice-text" if voice_mode else "chat"),
        len(docs or []),
        len(context),
        bool(docs),
        (query or "")[:80],
        (retrieval_query or "")[:80],
        dialogue_act_resolved,
    )

    if mentor_task is not None and _prefetch_valid():
        learner_snapshot, understanding_scores = await mentor_task
    if not voice_live_teaching and student_key and learner_snapshot is None:
        learner_snapshot, understanding_scores = await _mentor_profile_for_turn(
            student_key,
            effective_query,
            recent_hist,
            conv.resolved_topic or effective_query,
        )

    if voice_live_teaching:
        from app.services.voice_tutor import (
            LearnerProfileSnapshot,
            ReplyIntent,
            TutorState,
            UnderstandingScores,
            build_voice_mistral_messages,
            classify_reply_intent,
            next_tutor_state,
            topic_key,
            update_quiz_state,
        )

        try:
            tutor_st = TutorState(tutor_state)
        except ValueError:
            tutor_st = TutorState.TEACHING
        scores = understanding_scores or {}
        understanding = UnderstandingScores(
            understanding=float(scores.get("understanding", 0.5)),
            confidence=float(scores.get("confidence", 0.5)),
            confusion=float(scores.get("confusion", 0.0)),
            is_affirmation=bool(scores.get("is_affirmation")),
            wants_expansion=bool(scores.get("wants_expansion")),
            wants_quiz=bool(scores.get("wants_quiz")),
        )
        reply_intent = classify_reply_intent(query, quiz_pending=quiz_pending)
        if dialogue_act_resolved == "closing":
            reply_intent = ReplyIntent.CLOSING
        elif dialogue_act_resolved == "ack":
            # Soft react — reuse CLOSING guidance shape via dialogue_act in prompts.
            reply_intent = ReplyIntent.CLOSING if not quiz_pending else ReplyIntent.UNCLEAR
        voice_ctx["tutor_st"] = tutor_st
        voice_ctx["understanding"] = understanding
        voice_ctx["reply_intent"] = reply_intent
        voice_ctx["explained_points"] = list(explained_points or [])
        voice_ctx["dialogue_act"] = dialogue_act_resolved
        learner = (
            LearnerProfileSnapshot(**learner_snapshot)
            if learner_snapshot
            else None
        )
        from app.services.chat_service.turn_rules import requested_count
        from app.services.voice_prompts import voice_word_cap_var

        count = requested_count(query)
        if count:
            voice_word_cap_var.set(count[0] * (8 if count[1] == "points" else 15))
        elif prefers_short:
            voice_word_cap_var.set(40)
        else:
            voice_word_cap_var.set(None)
        messages = build_voice_mistral_messages(
            # Always the student's raw utterance — retrieval may use a different
            # string via retrieval_query / scope, but never silently swap this.
            query,
            context if not skip_retrieval else "",
            class_level=class_level,
            board=board,
            subject_name=subject_name,
            chapter=chapter,
            student_name=student_name,
            conversation_history=recent_hist,
            tutor_state=tutor_st,
            understanding=understanding,
            learner=learner,
            expand_deep=(
                False
                if skip_retrieval
                else (understanding.wants_expansion or understanding.confusion >= 0.55)
            ),
            quiz_pending=quiz_pending,
            quiz_question=quiz_question,
            quiz_attempts=quiz_attempts,
            explained_points=explained_points,
            reply_intent=reply_intent,
            student_affect=student_affect,
            nest_intent=nest_intent,
            dialogue_act=dialogue_act_resolved,
            filler_phrase_played=filler_phrase_played,
        )
        messages[0]["content"] = messages[0]["content"] + "\n\n" + build_turn_rules(
            query, prefers_short=prefers_short, explained_points=explained_points, voice=True
        )
        if image_block:
            messages[0]["content"] = messages[0]["content"] + "\n\n" + image_block
        if math_override:
            messages[0]["content"] = messages[0]["content"] + "\n\n" + math_override
        if check_in is not None:
            messages[0]["content"] = messages[0]["content"] + "\n\n" + verdict_block(check_in)
        if coverage_guidance:
            messages[0]["content"] = messages[0]["content"] + "\n\n" + coverage_guidance
        rapport = voice_ctx.get("rapport_hint") or ""
        if rapport:
            messages[0]["content"] = messages[0]["content"] + "\n\n" + rapport
        if session_mem.turn_count or session_mem.conversation_summary:
            mem_block = format_memory_for_prompt(session_mem)
            if mem_block:
                messages[0]["content"] = messages[0]["content"] + "\n\n" + mem_block
        if guidance_task is not None and _prefetch_valid():
            lia = await _guidance_result()
            if lia and lia.get("prompt_instructions"):
                messages[0]["content"] = messages[0]["content"] + "\n\n" + lia["prompt_instructions"]
        elif student_key and student_key.isdigit():
            from app.services.learning_intelligence.clients.lia_client import get_guidance_for_turn_async

            lia = await get_guidance_for_turn_async(
                student_user_id=int(student_key),
                query=effective_query,
                topic=conv.resolved_topic or effective_query,
                subject_name=subject_name,
                chapter=chapter,
                chapter_ids=chapter_ids,
                class_level=class_level,
                board=board,
                agent_mode=agent_mode,
                understanding_scores=understanding_scores,
            )
            if lia and lia.get("prompt_instructions"):
                messages[0]["content"] = messages[0]["content"] + "\n\n" + lia["prompt_instructions"]
        lesson_block = active_topic_lesson_block(lesson_context)
        if lesson_block and messages and messages[0].get("role") == "system":
            messages[0]["content"] = messages[0]["content"] + "\n\n" + lesson_block
    else:
        text_coverage = coverage_guidance
        if dialogue_act_resolved == "intro":
            text_coverage = (
                (coverage_guidance + "\n\n" if coverage_guidance else "")
                + "DIALOGUE: The student is introducing themselves — greet briefly and invite a "
                "lesson question. Do not say the topic is uncovered or show an a/b chapter menu."
            )
        elif dialogue_act_resolved in ("closing", "ack"):
            text_coverage = (
                (coverage_guidance + "\n\n" if coverage_guidance else "")
                + "DIALOGUE: Acknowledge warmly from conversation history only — do not re-teach "
                "or dump chapter content. Offer one next step (example, quiz, next part, wrap up)."
            )
        prefetched: dict[str, Any] = {}
        if guidance_task is not None and _prefetch_valid():
            prefetched["turn_guidance"] = await _guidance_result()
        elif guidance_task is not None:
            guidance_task.cancel()
        # Thread: prompt building reads LIA guidance from the DB unless it was prefetched.
        messages = await asyncio.to_thread(
            _safe_build_chat_messages,
            effective_query,
            context,
            class_level=class_level,
            board=board,
            subject_name=subject_name,
            chapter=chapter,
            student_name=student_name,
            section_instruction=_section_instruction_with_figures(
                section_instruction,
                docs,
                skip_retrieval=skip_retrieval,
                chapter_ids=chapter_ids,
            ),
            heading_scope=scope,
            conversation_history=recent_hist,
            conversation_memory=session_mem,
            chapter_coverage_guidance=text_coverage,
            learner_snapshot=learner_snapshot,
            understanding_scores=understanding_scores,
            resolved_topic=conv.resolved_topic or effective_query,
            agent_mode=agent_mode,
            student_key=student_key,
            chapter_ids=chapter_ids,
            dialogue_act=dialogue_act_resolved,
            image_understanding_block=image_block,
            math_engine_override=math_override,
            prefers_short=prefers_short,
            explained_points=explained_points,
            quiz_feedback_block=quiz_feedback_block,
            overview_part=overview_parts,
            lesson_context=lesson_context,
            **prefetched,
        )

    if messages is None:
        fb = _best_chunk_fallback(effective_query, docs)
        if emit_related_images:
            await emit_related_images([])
        yield fb
        return

    from app.services.image_service.image_intent_extractor import (
        activity_numbers_cited_in_text,
        figure_numbers_cited_in_text,
    )

    asked_figs = figure_numbers_cited_in_text(query) if chapter_ids else []
    asked_acts = activity_numbers_cited_in_text(query) if chapter_ids else []
    requested_figs: list[dict] = []
    requested_acts: list[dict] = []
    if chapter_ids and not asked_acts:
        asked_figs, requested_figs = await _resolve_figure_request(
            query, conversation_history, chapter_ids, asked_figs, messages
        )
    if asked_figs:
        try:
            requested_figs = await asyncio.to_thread(_db_figures_for_numbers, chapter_ids, asked_figs)
        except Exception as exc:
            logger.warning("requested figure lookup failed: %s", exc)
        block = requested_figure_prompt_block(asked_figs, requested_figs)
        if block and messages and messages[0].get("role") == "system":
            messages[0]["content"] = messages[0]["content"] + "\n\n" + block
    if asked_acts:
        try:
            requested_acts = await asyncio.to_thread(
                _db_activities_for_numbers, chapter_ids, asked_acts
            )
        except Exception as exc:
            logger.warning("requested activity lookup failed: %s", exc)
        act_block = requested_activity_prompt_block(asked_acts, requested_acts)
        if act_block and messages and messages[0].get("role") == "system":
            messages[0]["content"] = messages[0]["content"] + "\n\n" + act_block

    last_imgs: list[dict] = []
    images_emitted = False
    # A named figure / activity is shown before the first token — no ranking, no pedagogy gate.
    requested_assets = _merge_cited_image_rows(requested_figs, requested_acts)
    if requested_assets and emit_related_images:
        _log_image_stage("requested_figure_activity", requested_assets)
        await emit_related_images(requested_assets)
        last_imgs = requested_assets
        images_emitted = True
    early_image_min = VOICE_EARLY_IMAGE_MIN_CHARS if voice_live_teaching else EARLY_IMAGE_MIN_CHARS
    answer_type = _resolve_answer_type(
        effective_query,
        subject_name=subject_name,
        conversation_history=recent_hist,
        chapter=chapter,
        conv=conv,
        dialogue_act=dialogue_act_resolved,
    )
    if quiz_feedback_block:
        answer_type = "quiz_feedback"
    elif _normalize_agent_mode(agent_mode) == "practice":
        # Practice alternates: ask, then feedback. A side question while a quiz is open is answered.
        from app.services.quiz_grading import has_open_questions

        quiz_open = has_open_questions(quiz_state_out)
        if answer_type not in ("answer_student_mcq", "cite") and not quiz_open:
            answer_type = "quiz"
    elif _normalize_agent_mode(agent_mode) in ("ask", "explain") and answer_type in ("quiz", "mcq"):
        answer_type = "explanation"
    voice_token_limit = VOICE_MAX_TOKENS if voice_live_teaching else None
    if voice_token_limit is None:
        voice_token_limit = _mistral_token_limit_for_answer_type(
            answer_type,
            heading_scope=scope,
            subject_name=subject_name,
            query=effective_query,
        )
    policy = _answer_policy(effective_query, subject_name, answer_type, math_override, voice=voice_mode)
    if policy.thinks:
        voice_token_limit = (voice_token_limit or LLM_MAX_TOKENS) + policy.extra_tokens
    if voice_metadata_out is not None:
        voice_metadata_out["answer_mode"] = policy.mode

    async def _retrieve_images_for_answer(
        answer_text: str, *, llm_ok: bool = True
    ) -> list[dict]:
        if not chapter_ids or not img_allowed:
            return []
        from app.services.image_service.image_intent_extractor import (
            activity_numbers_cited_in_text,
            figure_numbers_cited_in_text,
            is_chapter_figure_list_ask,
        )

        cite_or_list = (
            is_chapter_figure_list_ask(query)
            or bool(figure_numbers_cited_in_text(query))
            or bool(figure_numbers_cited_in_text(answer_text))
            or bool(activity_numbers_cited_in_text(query))
            or bool(activity_numbers_cited_in_text(answer_text))
        )
        # ChatGPT-style select needs a real tutor answer; don't burn quota after LLM 429.
        # Fig N / Activity N / list-ask still resolve from the chapter DB without LLM image select.
        if ENABLE_LLM_IMAGE_SELECT and not llm_ok and not cite_or_list:
            return []
        try:
            candidates = await asyncio.wait_for(
                asyncio.to_thread(
                    _cs()._fetch_related_images,
                    scope,
                    collection_name=collection_name,
                    chapter_ids=chapter_ids,
                    chapter_names=chapter_names or [],
                    chapter=chapter,
                    query=effective_query,
                    docs=docs,
                    conversation_history=recent_hist,
                    top_n=img_top_n,
                ),
                timeout=IMAGE_RETRIEVAL_TIMEOUT_SEC,
            )
            return await _select_related_images_for_answer(
                _image_select_question(query, effective_query),
                answer_text,
                candidates,
                retrieved_docs=docs,
                chapter_ids=chapter_ids,
            )
        except asyncio.TimeoutError:
            logger.warning(
                "Image retrieval timed out after %.0fs (stream end)",
                IMAGE_RETRIEVAL_TIMEOUT_SEC,
            )
            return []
        except Exception as exc:
            logger.warning("Image retrieval failed (stream end): %s", exc)
            return []

    # Bootstrap image search from retrieved textbook context while the LLM streams.
    # When LLM select is on: skip early/bootstrap emits (single final emit after answer).
    from app.services.image_service.textbook_image_retrieval import _context_excerpt_from_docs

    bootstrap_ctx = _context_excerpt_from_docs(docs)[:2000]
    img_task: asyncio.Task[list[dict]] | None = None
    early_img_task: asyncio.Task[list[dict]] | None = None
    emit_early_task: asyncio.Task[None] | None = None
    # Voice selects against the finished answer like chat: matching the retrieved page instead
    # attached that page's figure to every turn, even small talk. Late figures still stick —
    # the client attaches them to their own turn's line.
    if chapter_ids and img_allowed and not ENABLE_LLM_IMAGE_SELECT:
        early_img_task = asyncio.create_task(
            asyncio.to_thread(
                early_related_images_for_query,
                chapter_ids,
                docs,
                query,
                top_n=img_top_n,
                conversation_history=recent_hist,
                chapter_single=chapter,
            )
        )
        img_task = asyncio.create_task(_retrieve_images_for_answer(bootstrap_ctx))

    async def _emit_early_images_when_ready() -> None:
        nonlocal images_emitted, last_imgs
        if early_img_task is None or not emit_related_images or not img_allowed:
            return
        try:
            imgs = await early_img_task
        except Exception:
            imgs = []
        if imgs and not images_emitted:
            last_imgs = imgs
            _log_image_stage("early_emit", imgs)
            await emit_related_images(imgs)
            images_emitted = True

    if chapter_ids and img_allowed and early_img_task is not None:
        emit_early_task = asyncio.create_task(_emit_early_images_when_ready())

    final_img_task: asyncio.Task[list[dict]] | None = None

    async def _cancel_bg_tasks() -> None:
        for task in (emit_early_task, img_task, early_img_task, final_img_task):
            if task is not None and not task.done():
                task.cancel()
        for task in (emit_early_task, img_task, early_img_task, final_img_task):
            if task is None:
                continue
            try:
                await task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass

    async def _maybe_emit_bootstrap_images(answer_so_far: str = "") -> None:
        nonlocal images_emitted, last_imgs
        if images_emitted or not emit_related_images or not img_allowed:
            return
        if early_img_task is not None and early_img_task.done():
            try:
                last_imgs = early_img_task.result()
            except Exception:
                last_imgs = []
            if last_imgs:
                _log_image_stage("early_emit", last_imgs)
                await emit_related_images(last_imgs)
                images_emitted = True
                return
        min_chars = early_image_min
        if len(answer_so_far) < min_chars:
            return
        if img_task is None or not img_task.done():
            return
        try:
            last_imgs = img_task.result()
        except Exception:
            last_imgs = []
        if last_imgs:
            _log_image_stage("bootstrap_emit", last_imgs)
            await emit_related_images(last_imgs)
            images_emitted = True

    full_answer: list[str] = []
    shown = False  # some of the answer has reached the student
    try:
        llm_ok = False
        stream_temperature = None
        if voice_live_teaching and student_affect is not None:
            from app.config import LLM_TEMPERATURE, VOICE_LLM_TEMPERATURE_DIALOGUE

            dialogue_primaries = {
                "greeting",
                "closing",
                "personal",
                "affirmation",
                "excited",
                "bored",
                "frustrated",
            }
            if getattr(student_affect, "primary", "") in dialogue_primaries:
                stream_temperature = VOICE_LLM_TEMPERATURE_DIALOGUE
            else:
                stream_temperature = LLM_TEMPERATURE
        if emit_status:
            from app.services.llm_client import llm_slot_free

            # ponytail: one-shot check; a student who starts waiting after this point sees "thinking".
            stage = "thinking" if llm_slot_free("voice" if voice_mode else "chat") else "waiting"
            await emit_status({"type": "status", "stage": stage})
            yield ""
        # Related-but-off-chapter: the label is spoken verbatim; models kept dropping it, and
        # when told it was already said they often said it again, so their opening is held back.
        # Only for "related, NOT IN CHAPTER" — "RELATED MATH PRACTICE" is the chapter's own method
        # applied to new numbers, and must not open with "This isn't in your chapter".
        bridging = (coverage_guidance or "").startswith("CHAPTER COVERAGE: RELATED, NOT IN CHAPTER") and bool(messages)
        if bridging:
            messages[0]["content"] += (
                f'\n\nThe reply already begins with "{BRIDGE_LEAD}" — continue right after it with the '
                "short general answer, then link back to the chapter. Do not repeat that opening."
            )
        # The lead is sent with the first real token, never before: if the model then fails,
        # the student must not hear "This isn't in your chapter…" followed by an error line.
        lead_pending = bridging
        repeat_drop = _PhraseDropper(_BRIDGE_REPEAT_RE) if bridging else None
        checkin_tail = _StockCheckinTail()
        from app.services.chat_service.turn_rules import requested_count

        count = requested_count(query)
        # "In three sentences": held and trimmed — a fourth "Does that help?" breaks the request.
        sentence_cap = count[0] if count and count[1] == "sentences" else 0
        from app.services.answer_key import official_answer_from_messages
        from app.services.live_check import LiveCheck

        # Every sentence is checked before it goes out. Held whole only when it can be judged only
        # whole: against the book's official answer, or cut to the sentence count asked for.
        live = LiveCheck(
            query=query,
            verdict=check_in,
            docs=docs,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            hold=bool(sentence_cap or (policy.thinks and official_answer_from_messages(messages))),
        )
        told_checking = False
        opening = ""
        finish: dict[str, Any] = {}
        _mark("prompt")
        async for token in _cs()._stream_mistral_async(
            messages,
            max_tokens=voice_token_limit,
            feature="voice" if voice_mode else "chat",
            temperature=policy.temperature if policy.temperature is not None else stream_temperature,
            mode=policy.mode,
            finish=finish,
        ):
            _mark("AI")
            if bridging:
                opening += token
                if len(opening) < len(BRIDGE_LEAD) + 8:
                    continue
                token, bridging = _strip_bridge_lead(opening), False
                if not token:
                    continue
            if repeat_drop is not None:
                token = repeat_drop.feed(token)
                if not token:
                    continue
            token = checkin_tail.feed(token)
            if not token:
                continue
            if lead_pending:
                token, lead_pending = BRIDGE_LEAD + " " + token, False
            token = await live.feed(token)
            if live.holding and not told_checking and emit_status:
                told_checking = True
                await emit_status({"type": "status", "stage": "checking"})
                yield ""
            if not token:
                continue
            full_answer.append(token)
            await _maybe_emit_bootstrap_images("".join(full_answer))
            shown = True
            yield token
        tail = ""
        if bridging and opening:
            tail = _strip_bridge_lead(opening)
            if repeat_drop is not None:
                tail = repeat_drop.feed(tail)
        if repeat_drop is not None:
            tail += repeat_drop.flush()
        tail = checkin_tail.feed(tail) + checkin_tail.flush()
        if tail.strip():
            if lead_pending:
                tail, lead_pending = BRIDGE_LEAD + " " + tail, False
            if finish.get("reason") == "length":
                from app.services.arithmetic_check import trim_incomplete_tail

                so_far = live.sent + live.held
                whole = trim_incomplete_tail(so_far + tail)
                tail = whole[len(so_far):] if whole.startswith(so_far) else ""
            tail = await live.feed(tail)
            if tail:
                full_answer.append(tail)
                yield tail

        async def _put_right(sent: str, held: str) -> str:
            if sent.strip():
                return await _continue_correctly(messages, sent, held, policy, voice_token_limit)
            whole = await _verified_answer(
                messages, held, policy, voice_token_limit, subject_name, meta=voice_metadata_out
            )
            return _first_sentences(whole, sentence_cap) if sentence_cap else whole

        rest = await live.finish(_put_right)
        if rest:
            full_answer.append(rest)
            yield rest
        answer_text = "".join(full_answer)
        llm_ok = bool((answer_text or "").strip()) and answer_text.strip() != BRIDGE_LEAD
        if llm_ok and finish.get("reason") == "length":
            logger.warning("answer hit the token limit (%s): %r", voice_token_limit, (query or "")[:80])
            if voice_metadata_out is not None:
                voice_metadata_out["truncated"] = True
        # Continue button for the next part — only after a real answer to this part.
        if llm_ok and overview_parts and overview_parts[0] < overview_parts[1] and voice_metadata_out is not None:
            voice_metadata_out["overview_next_part"] = overview_parts[0] + 1
            voice_metadata_out["overview_parts"] = overview_parts[1]
        # Empty LLM stream → textbook snippet so the UI never shows a blank bubble.
        if not llm_ok:
            if voice_metadata_out is not None:
                voice_metadata_out["llm_failed"] = True
            fb = VOICE_RETRY_LINE if voice_mode else CHAT_LLM_BUSY
            worked = _busy_with_math(math_override, voice=voice_mode)
            # The model is busy / failed, but we already found the textbook passage: give the
            # student the book's own words (when they match the question) instead of only "try again".
            if worked:
                fb = worked
            elif docs and not skip_retrieval and not voice_mode:
                fb = _busy_with_book(effective_query, docs)
            elif docs and not skip_retrieval:
                book = _best_chunk_fallback(effective_query, docs)
                if book and book != ANSWER_NOT_IN_CHAPTER:
                    fb = book + (
                        " I'm a little slow right now, so ask again in a moment for a fuller explanation."
                    )
            answer_text = fb
            yield fb
        if not voice_live_teaching:
            original_len = len(answer_text)
            try:
                answer_text = await _finalize_direct_answer(
                    messages,
                    answer_text,
                    effective_query,
                    answer_type=answer_type,
                    heading_scope=scope,
                    conversation_history=recent_hist,
                    subject_name=subject_name,
                )
                if emit_clean_answer and answer_text and len(answer_text) != original_len:
                    await emit_clean_answer(answer_text)
                elif len(answer_text) > original_len:
                    supplement = answer_text[original_len:]
                    if supplement:
                        yield supplement
                elif len(answer_text) < original_len:
                    # ponytail: shrink replaced streamed text — client keeps full stream today;
                    # cache stores the shorter final answer.
                    pass
            except Exception as exc:
                logger.warning("Stream answer finalize failed: %s", exc)
        if llm_ok:
            # Already checked sentence by sentence; this only records the result for the "checked" tick.
            await _verified_answer(
                messages, answer_text, policy, voice_token_limit, subject_name,
                regenerate=False, meta=voice_metadata_out,
            )
        if voice_metadata_out is not None and math_override and voice_metadata_out.get("equations_verified") is not False:
            voice_metadata_out["math_engine_solved"] = True  # the final answer came from SymPy
        turn_flags: dict = dict(voice_metadata_out or {})
        if live.praise_removed:
            turn_flags["false_praise_removed"] = True
        if llm_ok:
            from app.services.problem_log import log_turn

            log_turn(
                query,
                answer_text,
                conversation_history,
                turn_flags,
                subject=subject_name or "",
                class_level=class_level or "",
                chapter=chapter or "",
                channel="voice" if voice_mode else "chat",
                answer_mode=policy.mode,
            )
        math_lesson = None
        science_experiment = None
        should_finalize_math = use_text_format or (
            voice_mode and _is_mathematics_subject(subject_name)
        )
        should_finalize_science = use_text_format or (
            voice_mode and _is_science_subject(subject_name)
        )
        if img_task is not None and not img_task.done():
            img_task.cancel()
            try:
                await img_task
            except asyncio.CancelledError:
                pass
            except Exception:
                pass
        # Image selection only needs the prose, so it runs while the panels are built.
        final_img_task = _observe(
            asyncio.create_task(
                _retrieve_images_for_answer(_strip_code_fences(answer_text), llm_ok=llm_ok)
            )
        )
        if should_finalize_math:
            from app.services.chapter_scope import detect_chapter_scope_choice

            is_scope_choice = (
                detect_chapter_scope_choice(effective_query, conversation_history) is not None
            )
            allow_fallback = not is_scope_choice and (use_text_format or voice_live_teaching)
            streamed_prose = answer_text
            # Written board (given → formula → steps) built alongside the panel: spoken answers
            # say "P equals 4 times s" and the student never sees the formula.
            board_task = None
            if allow_fallback:
                from app.services.math_lesson.worked_solution import build_worked_solution

                board_task = _observe(
                    asyncio.create_task(
                        build_worked_solution(
                            effective_query, _strip_code_fences(answer_text), recent_hist
                        )
                    )
                )
            clean_answer, math_lesson = await asyncio.to_thread(
                safe_finalize_math_answer,
                answer_text,
                effective_query,
                class_level=class_level,
                subject_name=subject_name,
                allow_fallback=allow_fallback,
                conversation_history=recent_hist,
            )
            # Never ship an empty clean_answer — incomplete ```math-lesson fences can wipe prose.
            display_answer = (clean_answer or "").strip() or streamed_prose
            if board_task is not None:
                try:
                    board = await board_task
                except Exception:
                    board = None
                if board:
                    from app.services.math_lesson.worked_solution import apply_worked_solution

                    math_lesson = apply_worked_solution(math_lesson, board, class_level=class_level) or math_lesson
                    from app.services.math_lesson.worked_solution import wants_layout

                    if voice_mode and math_lesson and wants_layout(effective_query):
                        # Voice: the spoken prose stays natural for the ear; the transcript shows
                        # the same answer laid out (Formula / Given / Working / Answer) instead of
                        # a second card repeating it.
                        from app.services.math_lesson.worked_solution import display_text

                        laid_out = display_text(_strip_code_fences(display_answer), board)
                        if laid_out:
                            math_lesson["displayAnswer"] = laid_out
                            math_lesson.pop("workedSolution", None)
            if math_lesson and emit_math_lesson:
                await emit_math_lesson(math_lesson, display_answer)
                yield ""  # flush: main.py only sends queued events between tokens
            if use_text_format or voice_live_teaching:
                answer_text = display_answer
        if should_finalize_science:
            streamed_prose = answer_text
            clean_answer, science_experiment = await asyncio.to_thread(
                finalize_science_answer,
                answer_text,
                effective_query,
                class_level=class_level,
                subject_name=subject_name,
            )
            display_answer = (clean_answer or "").strip() or streamed_prose
            if science_experiment and emit_science_experiment:
                await emit_science_experiment(science_experiment, display_answer)
                yield ""
            elif emit_clean_answer and display_answer and display_answer != streamed_prose:
                # Fence stripped but no panel — replace streamed JSON dump with prose.
                await emit_clean_answer(display_answer)
                yield ""
            if use_text_format or (voice_mode and _is_science_subject(subject_name)):
                answer_text = display_answer
        final_imgs = await final_img_task
        if requested_figs and not final_imgs:
            final_imgs = requested_figs
        last_imgs = final_imgs
        from app.services.chat_service.images import (
            attached_figure_numbers,
            figure_inventory_text,
            scrub_unknown_figure_cites,
        )
        from app.services.image_service.image_intent_extractor import is_chapter_figure_list_ask

        if is_chapter_figure_list_ask(effective_query) and final_imgs:
            inv = figure_inventory_text(final_imgs)
            answer_text = inv
            if emit_clean_answer:
                await emit_clean_answer(inv)
        elif chapter_ids and final_imgs:
            synced = await asyncio.to_thread(
                lambda: scrub_unknown_figure_cites(
                    answer_text,
                    chapter_ids,
                    question=query,
                    attached_numbers=attached_figure_numbers(final_imgs),
                )
            )
            if synced != answer_text:
                answer_text = synced
                if emit_clean_answer:
                    await emit_clean_answer(answer_text)
        _log_image_stage("final_emit", final_imgs)
        if emit_related_images:
            await emit_related_images(final_imgs)
        if voice_live_teaching and voice_metadata_out is not None and voice_ctx:
            from app.services.voice_tutor import (
                ReplyIntent,
                next_tutor_state,
                topic_key,
            )

            aff = voice_ctx.get("affect")
            tutor_st = voice_ctx.get("tutor_st")
            understanding = voice_ctx.get("understanding")
            reply_intent = voice_ctx.get("reply_intent")
            if tutor_st and understanding:
                new_state = next_tutor_state(
                    current=tutor_st,
                    scores=understanding,
                    assistant_reply=answer_text,
                )
                explained_out = list(voice_ctx.get("explained_points") or [])
                if reply_intent == ReplyIntent.NEW_QUESTION:
                    key = topic_key(query)
                    if key and key not in explained_out:
                        explained_out.append(key)
                voice_metadata_out["tutor_state"] = new_state.value
                voice_metadata_out["explained_points"] = explained_out[-20:]
                if aff is not None:
                    voice_metadata_out["affect_summary"] = aff.summary()
                    voice_metadata_out["affect_hint"] = aff.to_student_hint()
                    voice_metadata_out["affect_primary"] = aff.primary
                if voice_ctx.get("affect_trajectory"):
                    voice_metadata_out["affect_trajectory"] = voice_ctx["affect_trajectory"]
                if _is_mathematics_subject(subject_name):
                    from app.services.voice_tutor import check_question_answer, pending_question

                    asked = pending_question(answer_text)
                    expected = (
                        check_question_answer(asked, class_level=class_level, context=answer_text)
                        if asked
                        else ""
                    )
                    if expected:
                        voice_metadata_out["quiz_expected"] = expected
                logger.info(
                    "voice_turn affect=%s tutor_state=%s source=%s",
                    getattr(aff, "primary", "neutral"),
                    new_state.value,
                    getattr(aff, "source", "n/a"),
                )
        if not voice_mode and voice_metadata_out is not None and answer_text:
            from app.services import quiz_grading
            from app.services.voice_tutor import topic_key

            if answer_type in ("quiz", "mcq"):
                fresh = quiz_grading.new_quiz_state(answer_text, context)
                if fresh:
                    voice_metadata_out["quiz_state"] = fresh
            explained_out = list(explained_points or [])
            if not skip_retrieval and answer_type not in ("quiz", "mcq", "quiz_feedback", "cite"):
                key = topic_key(effective_query)
                if key and key not in explained_out:
                    explained_out.append(key)
            voice_metadata_out["explained_points"] = explained_out[-20:]
        if answer_text and not voice_live_teaching:
            if student_key and understanding_scores:
                await _mentor_profile_after_turn(
                    student_key,
                    conv.resolved_topic or effective_query,
                    understanding_scores,
                )
                if student_key.isdigit():
                    from app.services.learning_intelligence.clients.lia_client import (
                        emit_chat_assistant_response,
                    )

                    emit_chat_assistant_response(
                        student_user_id=int(student_key),
                        subject_name=subject_name,
                        chapter=chapter,
                        topic=conv.resolved_topic or effective_query,
                        agent_mode=agent_mode,
                    )
    except FileNotFoundError:
        fb = VOICE_RETRY_LINE if voice_mode else _busy_with_book(query, docs)
        last_imgs = requested_figs or await _retrieve_images_for_answer(fb, llm_ok=False)
        if emit_related_images:
            await emit_related_images(last_imgs)
        yield fb
    except Exception as exc:
        logger.error("Mistral stream failed: %s: %s", type(exc).__name__, exc)
        if voice_metadata_out is not None:
            voice_metadata_out["llm_failed"] = True
        worked = _busy_with_math(math_override, voice=voice_mode)
        if worked:
            if emit_related_images:
                await emit_related_images(requested_figs or [])
            yield worked
            return
        if not voice_mode and shown:
            # Part of the answer is already on screen: say it stopped, don't paste the book after it.
            if voice_metadata_out is not None:
                voice_metadata_out.pop("llm_failed", None)
                voice_metadata_out["truncated"] = True
            return
        if not voice_mode and docs:
            # Every provider failed, but the textbook passage is already in hand: show it.
            if emit_related_images:
                await emit_related_images(requested_figs or [])
            yield _busy_with_book(effective_query, docs)
            return
        if voice_mode:
            # A raw textbook chunk read aloud is worse than asking again.
            if emit_related_images:
                await emit_related_images([])
            yield VOICE_RETRY_LINE
            return
        if emit_related_images:
            await emit_related_images(requested_figs or [])
        yield CHAT_LLM_BUSY
    finally:
        await _cancel_bg_tasks()


def get_qa_chain(vectorstore):
    """
    Backward-compatible wrapper for the old main.py ``/chat`` endpoint.
    Returns a sync-compatible object whose ``.run()`` blocks the caller
    (acceptable only for the legacy /chat route).
    """

    class _QARunnable:
        def run(self, query: str) -> str:
            import asyncio

            retriever = vectorstore.as_retriever(search_kwargs={"k": RETRIEVAL_K})
            docs = retriever.invoke(query)

            if isinstance(vectorstore, InMemoryDocVectorStore):
                def _page(d):
                    m = getattr(d, "metadata", None) or {}
                    try:
                        return int(m.get("page", 0) or 0)
                    except Exception:
                        return 0
                docs = sorted(docs, key=_page)

            context = _join_context_within_budget(docs)
            prompt = PROMPT.format(context=context, question=query)

            # Run the async Mistral call in a new event loop (legacy sync path)
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    import concurrent.futures
                    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                        legacy_msgs = [{"role": "user", "content": prompt}]
                        future = pool.submit(asyncio.run, _cs()._call_mistral_async(legacy_msgs))
                        return future.result(timeout=90)
                return loop.run_until_complete(
                    _cs()._call_mistral_async([{"role": "user", "content": prompt}])
                )
            except Exception:
                return _best_chunk_fallback(query, docs)

    return _QARunnable()

