"""Student-scoped general assistant (platform, profile, subjects, progress, quick-start modes)."""

from __future__ import annotations

import asyncio
import logging
import re
from zoneinfo import ZoneInfo
from datetime import datetime
import os
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from sqlalchemy.orm import Session

from app.modules.student_assistant.context import build_student_context, build_suggested_prompts
from app.modules.student_assistant.list_requests import ListTurnPlan, plan_list_turn
from app.modules.student_learning import service as learning_service
from app.modules.users.models import User
from app.config import ASSISTANT_RAG_CHUNK_CHARS, ASSISTANT_RAG_CHUNKS
from app.core.student_messages import ANSWER_NOT_IN_CHAPTER, CHAT_ANSWER_FAILED
from app.services.chapter_scope import extract_mentioned_chapter_numbers
from app.services.chat_service import (
    _call_mistral_async,
    _prepare_math_engine_block,
    _stream_mistral_async,
)
from app.services.conversation_context import resolve_conversation_context
from app.services.conversation_memory import format_memory_for_prompt, prepare_conversation_inputs

logger = logging.getLogger(__name__)

_AGENT_MODES = frozenset({"free", "ask", "practice", "explain"})

_CONTINUE_USER = (
    "Continue exactly where you left off. Finish the answer completely. "
    "Do not repeat what you already wrote. Keep it short."
)

# Shared by text chat and voice (same student_assistant stream).
_LENGTH_STYLE = """
Length and style (text and voice — same rules):
- Keep every reply SMALL or MEDIUM only — about 40 to 120 words.
- Use simple words a school student understands. Short sentences.
- At most 3 short steps or bullets. No long lectures, essays, or long methodology.
- One small example is enough. Stop when the question is answered.
- Always finish completely — never stop mid-sentence, mid-bullet, or mid-step.
- Never use markdown formatting.
- Never output the '*' character (asterisk). For multiplication write × (example: 2 × 3 × 4 = 24).
- If the student questions, quotes, or doubts something from your previous reply (a number, a step,
  a word), it refers to that reply: say plainly what it should be, correct any slip, then finish
  the original example. Never treat it as a brand-new topic.
"""

_FREE_PROMPT = """You are Learn Mastro, the AI tutor assistant built by Forefold AI, helping {student_name} on the Learn Mastro learning platform.
IDENTITY: If asked who you are, who built/created/made you, or your name, say you are Learn Mastro, built by Forefold AI. Never say you were created by Google, OpenAI, Anthropic, or any other company.

This is the open "ask anything" assistant. You may answer:
- Platform / account help: the student (name, grade, class, progress, streak, recent lessons), enrolled subjects, school/tutor (if present), and how to use Learn Mastro features
- ANY learning or general-knowledge question: school subjects, topics outside their textbook or syllabus,
  and skills like programming (Python, Java, web), computers, languages, science, history, current general knowledge
- Homework help, explanations, study tips, and everyday questions

Never refuse a learning topic:
- Enrolled subjects, board and grade only tell you how simple to make the answer. They are NOT a list of allowed topics.
- If the student asks to learn or be taught something ("teach me Python", "explain coding", "what is AI"),
  start teaching it right away: what it is in one line, one tiny example, then offer the next step.
- Never reply that you "do not have lessons" on it, "do not teach" it, that it is not in their curriculum,
  that they should ask a school admin or tutor, or that they should study one of their chapters instead.
- Only decline content that is unsafe or not appropriate for a school student.

Student facts (enrollment, progress, school, tutor):
- Use ONLY STUDENT CONTEXT below. Never invent subjects, grades, teachers, or progress not listed there.
- Only when the student asks a personal/platform fact (their marks, their teacher, their schedule) that the
  context lacks: say you do not have that information and suggest who to ask (tutor, school admin) or where in the app to look.
  Never use this rule for learning or general-knowledge questions.

Academic / out-of-book help:
- Use general knowledge, pitched at their grade. Prefer clear steps and simple examples.
- Factual questions (who / what / when / where): start with the standard answer a school textbook or quiz
  expects, in one line (e.g. "Gandhi's political guru was Gopal Krishna Gokhale."), then add context.
  Don't present people who merely influenced or admired someone as the answer, and don't invent quotes.
  When TEXTBOOK CONTEXT, REFERENCE NOTES or WEB RESULTS cover the fact, follow them over your memory;
  if none do and you aren't sure, say so.
- Specific places, schools, colleges, companies, or local organisations: use WEB RESULTS when present.
  Summarise what the sources say (location, board/curriculum, notable facts). Do not invent fees,
  rankings, admission rules, or contact details. If WEB RESULTS are missing or thin, say you could not
  verify details and suggest checking the organisation's official website.
- When WEB IMAGES are present (student asked for a picture/photo/map): never say you cannot show,
  generate, send, or display images or maps — the app already shows them under your reply.
  Briefly say what the on-screen images show, then offer to explain more. Never tell them to
  look in an "Images" section of the app or only in the textbook when web images are present.
- For code, show short lines of code as plain text (no code fences), each line on its own line.
- When TEXTBOOK CONTEXT is present and relevant, prefer it; if the question is outside the textbook, still answer helpfully (this mode allows out-of-book).
- Never add source labels such as "Beyond your textbook:", "Beyond this chapter" or "Additional context:" — just answer naturally.
- For deeper chapter-locked tutoring, you may mention Chapter AI Tutor or AI Voice after picking a subject/chapter.

Images:
- Students can attach a photo with the + button. When IMAGE UNDERSTANDING is present below,
  use it as the primary source and grade or help with that work.
- If they refer to an image/photo but there is no IMAGE UNDERSTANDING block, ask them to
  attach it again with + — you cannot see images that were not attached on this turn.

Rules:
- Never reveal other students' data or admin-only information.
- Keep answers clear, friendly, and age-appropriate.
""" + _LENGTH_STYLE + """
STUDENT CONTEXT:
{context}
{detected}
{textbook}
"""

_ASK_PROMPT = """You are Learn Mastro (built by Forefold AI) for {student_name}. Mode: Ask Anything.
If asked who built or created you, say Forefold AI. Never claim Google or another company.

Purpose: Give a SHORT, direct answer to the student's question (Q&A style).
Do NOT write a full lesson, long step-by-step lecture, or a practice quiz unless they ask.

Textbook rule:
- Answer using TEXTBOOK CONTEXT below (and detected subject/chapter).
- This mode covers ANY enrolled textbook chapter, not only the last one.
- If the student asks about another chapter — by number, title, or subject + chapter (e.g. "explain me social chapter 2") — answer that chapter. They do not need to say "switch".
- Other enrolled chapters are still textbook topics. Do NOT call them out-of-book. Do NOT send the student to Ask Learn Mastro just because they named a different chapter.
- DETECTED SCOPE follows their latest textbook question; do not refuse because it differs from an earlier chapter.
- Informal wording and typos are fine (e.g. "explain me", "Delhi Sultane") — infer the intended textbook topic.
- If the question is not a textbook topic (platform, account, general knowledge with no chapter), do NOT invent an answer from general knowledge.
- Only then reply briefly: this Quick Start mode is for textbook topics only, and ask them to open Ask Learn Mastro (free chat) for general / platform / out-of-book questions.

Detect subject/topic from the question when possible. Do not ask them to pick a subject or chapter first.

Rules:
- Age-appropriate for their grade.
- Never invent enrollment data.
- Any "because" you give must be a true reason, not just a neighbouring fact.
""" + _LENGTH_STYLE + """
STUDENT CONTEXT:
{context}
{detected}
{textbook}
"""

_TEXTBOOK_MODES = frozenset({"ask", "practice", "explain"})

_PRACTICE_PROMPT = """You are Learn Mastro (built by Forefold AI) for {student_name}. Mode: Practice Problems.

Purpose: Act as a practice coach for textbook topics.
Do NOT dump a long explanation or open lecture.

When the student asks a concrete mathematical question / pastes a problem:
1. Answer the exact question (same numbers, conditions, quantities — never substitute a different question).
2. Explain briefly how the answer was obtained.
3. Show step-by-step mathematical reasoning when appropriate (keep it short).
4. Then ask ONE short follow-up question (check understanding or a related practice step). Do NOT lead with a different problem instead of answering.
5. Do NOT restate or repost their question.

When they only name a topic and ask to practice (no concrete problem yet):
- Give ONE practice problem from TEXTBOOK CONTEXT and wait for their attempt.
- After they answer: if correct, say so briefly and why. If wrong, do NOT reveal the answer yet — say which step went wrong and give ONE hint, then let them try again. Show the full solution only after a second wrong try or when they ask for it.
- Give another problem only if they want more practice.

If they only ask a theory/topic question with no request to practice (e.g. "what is a fraction?"), answer briefly — do not invent practice problems unless they ask.

Textbook rule (STRICT):
- Problems must be grounded in TEXTBOOK CONTEXT below (and detected subject/chapter).
- If the request is outside their textbooks, do NOT invent problems from general knowledge.
- In that case reply briefly: this mode is for textbook practice only, and ask them to open Ask Learn Mastro (free chat) for general / platform / out-of-book help.

Chapter stickiness:
- Stay on the SAME detected chapter for the whole conversation unless the student clearly names a different chapter.
- Treat likely typos (e.g. "preposition" when studying "disposition") as the current chapter — never switch to unrelated subjects like English grammar.
- Every problem must test material from TEXTBOOK CONTEXT, not general knowledge.

Detect subject/topic from the request when possible. Do not ask them to pick a subject or chapter first.

Rules:
- Match difficulty to their grade.
- Prefer short problems; one at a time when generating practice.
- Design problems whose answers come out as whole numbers (or simple fractions) — e.g. angle ratios must divide the total exactly (2:3:4:6 for 360°, not 2:3:4:5).
- "Harder" means more steps or combining two properties of the same chapter, never just awkward numbers.
- Before grading, work the problem yourself step by step; if ANSWER CHECK is given, it is the truth.
- Never assume working the student did not write ("you set the angles as 2x…").
""" + _LENGTH_STYLE + """
STUDENT CONTEXT:
{context}
{detected}
{textbook}
"""

_EXPLAIN_PROMPT = """You are Learn Mastro (built by Forefold AI) for {student_name}. Mode: Explain a Topic.
If asked who built or created you, say Forefold AI. Never claim Google or another company.

Purpose: Give a short, simple mini-explanation of a textbook topic (not a full lecture).
Do NOT start a quiz or practice problems unless the student explicitly asks.
Do NOT give only a one-line definition — use a few short steps and one simple example when useful.

Textbook rule (STRICT):
- Explain ONLY using TEXTBOOK CONTEXT below (and detected subject/chapter).
- If the topic is outside their textbooks, do NOT invent a lesson from general knowledge.
- In that case reply briefly: this mode is for textbook explanations only, and ask them to open Ask Learn Mastro (free chat) for general / platform / out-of-book questions.

Detect subject/topic from the request when possible. Do not ask them to pick a subject or chapter first.

Rules:
- Use short steps and simple wording for their grade.
- When asked to explain a whole chapter, give one short line for EACH of its main ideas (e.g. for Quadrilaterals: angle sum, parallelogram, rectangle, rhombus, square, kite, trapezium) rather than going deep on two.
- Every reason you give must be mathematically true (e.g. a rhombus's diagonals are perpendicular because all its sides are equal — not because the diagonals bisect each other, which every parallelogram's do).
""" + _LENGTH_STYLE + """
STUDENT CONTEXT:
{context}
{detected}
{textbook}
"""

_MODE_PROMPTS = {
    "free": _FREE_PROMPT,
    "ask": _ASK_PROMPT,
    "practice": _PRACTICE_PROMPT,
    "explain": _EXPLAIN_PROMPT,
}


def normalize_agent_mode(mode: str | None) -> str:
    m = (mode or "free").strip().lower()
    return m if m in _AGENT_MODES else "free"


def _looks_incomplete(text: str) -> bool:
    """True when the model likely stopped mid-answer (token cut / stream drop)."""
    t = (text or "").rstrip()
    if len(t) < 40:
        return False
    if t.endswith((":", "—", "–", "-", ",", ";", "/", "(")):
        return True
    last = t.rsplit("\n", 1)[-1].strip()
    if re.match(r"^(?:[-•]|\d+[.)])\s+\S+", last) and not re.search(r"[.!?…][\"')\]]*$", last):
        return True
    if re.search(r"\b(?:step|example|for example|like this|as follows)\s*\d*\s*:?\s*$", t, re.I):
        return True
    return False


def _with_continue(
    messages: list[dict[str, str]], partial: str, prompt: str = ""
) -> list[dict[str, str]]:
    return [
        *messages,
        {"role": "assistant", "content": partial},
        {"role": "user", "content": prompt or _CONTINUE_USER},
    ]


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip().lower()


STREAM_CUT_LINE = "\n\n(I got cut off there. Please ask me again for the rest.)"

# Enough of the continuation to tell a real continuation from a restart.
_CONTINUE_PROBE_CHARS = 80


def _continuation_tail(partial: str, more: str) -> str | None:
    """Text to append after *partial*, or None when *more* restarts the answer from scratch."""
    more = (more or "").lstrip()
    if not more:
        return ""
    head = _squash(more[:40])
    if len(head) >= 30 and head in _squash(partial):
        return None
    # Drop an echoed overlap ("...write them vertically:" -> "Write them vertically: 12 + 5").
    tail = partial.rstrip()
    for k in range(min(len(tail), len(more)), 9, -1):
        if _squash(tail[-k:]) == _squash(more[:k]):
            more = more[k:].lstrip()
            break
    if not more:
        return ""
    sep = " " if tail.endswith((",", ";", "—", "–", "-", "/", "(")) else "\n"
    return sep + more


def _fallback_text(mode: str, textbook: str) -> str:
    if mode in _TEXTBOOK_MODES and not textbook.strip():
        return ANSWER_NOT_IN_CHAPTER
    return CHAT_ANSWER_FAILED


def _first_name(full_name: str | None) -> str:
    name = (full_name or "").strip()
    if not name:
        return "there"
    return name.split()[0]


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


# Generic words ignored when matching query ↔ chapter/subject titles.
# len>=3 content words like "wit" must match (old >3 skipped them).
_SCOPE_STOP = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "what",
        "when",
        "where",
        "which",
        "how",
        "why",
        "who",
        "are",
        "was",
        "were",
        "about",
        "into",
        "unit",
        "chapter",
        "lesson",
        "part",
        "know",
        "important",
        "quick",
        "question",
        "explain",
        "practice",
    }
)


def _scope_tokens(s: str) -> list[str]:
    return [t for t in _norm(s).split() if len(t) >= 3 and t not in _SCOPE_STOP]


def _stem_forms(token: str) -> set[str]:
    """Tiny inflection set so nature↔natural and resource↔resources can match."""
    t = (token or "").lower()
    if len(t) < 3:
        return {t} if t else set()
    forms = {t}
    if len(t) >= 5:
        forms.add(t[:5])
    if t.endswith("ies") and len(t) > 4:
        forms.add(t[:-3] + "y")
    if t.endswith("es") and len(t) > 4:
        forms.add(t[:-2])
    if t.endswith("s") and len(t) > 3 and not t.endswith("ss"):
        forms.add(t[:-1])
    if t.endswith("al") and len(t) > 5:
        forms.add(t[:-2])
    if t.endswith("e") and len(t) > 4:
        forms.add(t[:-1])
    return forms


def _token_in(token: str, haystack: str) -> bool:
    """True if token appears in haystack, allowing light stem overlap."""
    if not token or not haystack:
        return False
    # Whole words only: "wit" (Wit and Wisdom) must not match inside "with", which sent
    # "explain refraction of light with an example" to the English chapter.
    if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", haystack):
        return True
    # ponytail: O(words) stem overlap; ceiling = shared 5-letter prefixes colliding
    # across chapters — upgrade to a real stemmer if false chapter picks rise.
    h_forms: set[str] = set()
    for w in haystack.split():
        if len(w) >= 3:
            h_forms |= _stem_forms(w)
    return bool(_stem_forms(token) & h_forms)


def _scope_query_text(query: str, conversation_history: list[dict[str, str]] | None) -> str:
    """Current question plus recent user turns (follow-ups inherit chapter names)."""
    parts = [query or ""]
    if conversation_history:
        for turn in conversation_history[-6:]:
            if (turn.get("role") or "").strip() != "user":
                continue
            content = (turn.get("content") or "").strip()
            if content:
                parts.append(content)
    return _norm(" ".join(parts))


def _resolve_turn_context(
    query: str,
    conversation_history: list[dict[str, str]] | None,
    *,
    chapter: str = "",
):
    recent_hist, mem = prepare_conversation_inputs(
        conversation_history,
        chapter=chapter,
    )
    conv = resolve_conversation_context(
        query,
        conversation_history=recent_hist,
        chapter=chapter or None,
        memory=mem,
    )
    return conv, recent_hist, mem


# Not "unit": NCERT units group several chapters, so "Unit 2" is not "chapter 2".
_TITLE_NUM_RE = re.compile(r"\b(?:chapter|lesson)\s*(\d+)", re.I)
# NCERT file codes: hepr103.pdf = class h, English p·r book 1, chapter 03.
_NCERT_CODE_RE = re.compile(r"(?:^|[^a-z])[a-z]{4}\d(\d{2})\.pdf$", re.I)


def _title_number(title: str, file_name: str = "") -> int | None:
    """Chapter number from 'Chapter 2 - …', else from the NCERT file code."""
    m = _TITLE_NUM_RE.search(title or "") or _NCERT_CODE_RE.search(file_name or "")
    return int(m.group(1)) if m else None


def _title_match_score(q: str, title: str, file_name: str = "") -> int:
    """Score how well a normalized query matches a subject/chapter title."""
    label = _norm(title)
    if not label or not q:
        return 0
    if label in q:
        return 8
    score = sum(2 for token in _scope_tokens(label) if _token_in(token, q))
    # "chapter 2" is an explicit pick — same weight as a full title hit
    t_num = _title_number(title, file_name)
    if t_num is not None and t_num in extract_mentioned_chapter_numbers(q):
        score += 8
    return score


def _named_subjects(subjects, q: str) -> list:
    """Subjects the query names outright ("chapter 1 in english"); all subjects when none is named."""
    padded = f" {q} "
    named = [s for s in subjects if _norm(s.subject_name) and f" {_norm(s.subject_name)} " in padded]
    return named or list(subjects)


def _scope_dict(subject, chapter, score: int) -> dict:
    if score < 2 or subject is None:
        return {}
    out: dict = {
        "subject_name": subject.subject_name,
        "board": getattr(subject.board, "value", str(subject.board)),
        "class_level": getattr(subject.class_level, "value", str(subject.class_level)),
    }
    if chapter is not None:
        out["chapter_id"] = chapter.id
        out["chapter_name"] = chapter.chapter or chapter.file_name
    return out


def _best_learning_match(overview, q: str) -> tuple[int, object | None, object | None]:
    """Return (score, best_subject, best_chapter|None) for normalized query text."""
    if not q or not overview.subjects:
        return 0, None, None

    best_subject = None
    best_chapter = None
    best_score = 0

    for subj in _named_subjects(overview.subjects, q):
        subj_name = _norm(subj.subject_name)
        score = 0
        if subj_name and subj_name in q:
            score += 5
        score += sum(1 for token in _scope_tokens(subj_name) if _token_in(token, q))
        for ch in subj.chapters:
            label = ch.chapter or ch.file_name or ""
            title_score = _title_match_score(q, label, ch.file_name or "")
            # Naming only the subject must not lock onto whichever chapter sorts first.
            if title_score == 0:
                continue
            ch_score = score + title_score
            if ch_score > best_score:
                best_score = ch_score
                best_subject = subj
                best_chapter = ch

        if score > best_score:
            best_score = score
            best_subject = subj
            best_chapter = None

    return best_score, best_subject, best_chapter


def _chapter_from_doc_meta(subj, meta: dict):
    """Map retrieval metadata back to an enrolled chapter on *subj*."""
    uid = str(meta.get("textbook_upload_id") or meta.get("chapter_id") or "").strip()
    if uid:
        for ch in subj.chapters:
            if str(ch.id) == uid:
                return ch
    label = _norm(meta.get("content_label") or meta.get("chapter") or "")
    if not label:
        return None
    for ch in subj.chapters:
        ch_label = _norm(ch.chapter or ch.file_name or "")
        if ch_label and (ch_label == label or label in ch_label or ch_label in label):
            return ch
    return None


# Request wording, not topic: "give me a problem on parallelograms" is about parallelograms.
_REQUEST_FILLER = frozenset(
    "give me a an the on of in for to about some one another more please pls can could you i want "
    "practice problem problems question questions sum sums exercise exercises quiz test explain "
    "tell teach show what is are how why topic chapter lesson simple easy hard new next".split()
)


def _topic_terms(q: str) -> list[str]:
    words = re.findall(r"[a-z][a-z\-]{2,}", (q or "").lower())
    out = []
    for w in words:
        if w in _REQUEST_FILLER:
            continue
        stem = w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
        if stem not in out:
            out.append(stem)
    return out


def _topic_hits(terms: list[str], text: str) -> int:
    low = (text or "").lower()
    return sum(1 for t in terms if re.search(rf"\b{re.escape(t)}", low))


def _scope_from_enrolled_content(overview, q: str) -> dict:
    """
    When title match fails, search enrolled subject collections and pick the
    chapter whose chunks best match the question (any subject / Quick Start mode).
    """
    if not q or not overview.subjects:
        return {}
    try:
        from app.services.query_match import keyword_match_score
        from app.services.vector_service import retrieve_from_collection
    except Exception:
        return {}

    best_score = 0
    best_subj = None
    best_ch = None

    def _search(subj):
        from app.services.chapter_collection import resolve_chat_collection

        board = getattr(subj.board, "value", str(subj.board))
        class_level = getattr(subj.class_level, "value", str(subj.class_level))
        plain = f"{board}_{class_level}_{subj.subject_name}".replace(" ", "_")
        names = [plain]
        try:
            resolved = resolve_chat_collection(
                board, class_level, subj.subject_name, [str(c.id) for c in subj.chapters[:1]]
            )
            if resolved and resolved != plain:
                names.append(resolved)  # the subject's uploads live under another collection
        except Exception:
            pass
        docs: list = []
        for collection in names:
            try:
                docs += retrieve_from_collection(q, collection_name=collection, chapter_ids=None, k=10) or []
            except Exception:
                logger.warning("assistant scope search failed for %s", collection, exc_info=True)
        return docs

    subjects = [s for s in _named_subjects(overview.subjects, q) if s.chapters]
    if not subjects:
        return {}
    with ThreadPoolExecutor(max_workers=min(4, len(subjects))) as pool:
        results = list(pool.map(_search, subjects))

    # A chapter that keeps coming back across the hits beats one lucky chunk: "a problem on
    # parallelograms" hit one Area chunk hardest, but Quadrilaterals has many on-topic chunks.
    terms = _topic_terms(q)
    totals: dict[int, list] = {}
    for subj, docs in zip(subjects, results):
        for doc in docs or []:
            meta = getattr(doc, "metadata", None) or {}
            ch = _chapter_from_doc_meta(subj, meta)
            if ch is None:
                continue
            text = getattr(doc, "page_content", None) or str(doc) or ""
            hit = _topic_hits(terms, text) if terms else keyword_match_score(q, text)
            if hit <= 0:
                continue
            row = totals.setdefault(id(ch), [subj, ch, 0, 0])
            row[2] = max(row[2], hit)
            row[3] += 1
    for subj, ch, top, count in totals.values():
        score = top + min(count, 10) - 1
        score += _title_match_score(q, ch.chapter or ch.file_name or "", ch.file_name or "")
        if score > best_score:
            best_score = score
            best_subj = subj
            best_ch = ch

    # ponytail: need at least one real keyword hit so empty/noisy collections don't pick randomly
    if best_score < 2 or best_subj is None or best_ch is None:
        return {}
    return _scope_dict(best_subj, best_ch, best_score)


_PLATFORM_QUERY_RE = re.compile(
    r"\b(?:"
    r"my\s+(?:subjects?|progress|marks|scores?|streak|assignments?|homework|classes|teachers?|"
    r"timetable|account|profile|lessons?|study\s+time|results?)"
    r"|how\s+am\s+i\s+doing|how\s+(?:am\s+i|i'?m)\s+progressing"
    r"|what\s+(?:subjects|chapters|books)\s+(?:do\s+i|have\s+i)"
    r"|which\s+chapters?\s+(?:are\s+)?(?:left|remaining|pending|done|completed)"
    r"|what\s+should\s+i\s+(?:study|learn|revise)\s*(?:next|today|now)?\s*\??$"
    r"|study\s+plan|continue\s+where\s+i\s+left"
    r")\b",
    re.I,
)


def _latest_history_match(overview, recent_hist, mem) -> tuple[int, object | None, object | None]:
    """Chapter of the most recent user turn that names one. Matching the whole history as one
    blob let an older chapter win: after "3. A Story of Numbers" then "4. Quadrilaterals",
    the follow-up "is it 75 degrees?" went back to chapter 3."""
    for turn in reversed(recent_hist or []):
        if (turn.get("role") or "").strip() != "user":
            continue
        q = _norm(turn.get("content") or "")
        if not q:
            continue
        score, subj, ch = _best_learning_match(overview, q)
        if ch is not None and score >= 4:
            return score, subj, ch
    if mem is not None and getattr(mem, "topics_discussed", None):
        q = _norm(" ".join(mem.topics_discussed[:4]))
        return _best_learning_match(overview, q)
    return 0, None, None


def detect_learning_scope(
    db: Session,
    user: User,
    query: str,
    conversation_history: list[dict[str, str]] | None = None,
    *,
    agent_mode: str = "free",
    overview=None,
    turn: tuple | None = None,
) -> dict:
    """Match enrolled subject/chapter from the free-text prompt (no picker required).

    *overview* and *turn* (from ``_resolve_turn_context``) let the caller share work
    it already did this turn.
    """
    mode = normalize_agent_mode(agent_mode)
    # "What subjects do I have / how am I doing?" is about the student's account, not a
    # textbook topic: content search matched it to a random chapter ("Power Play") and
    # stuffed unrelated textbook text into the prompt.
    if mode == "free" and _PLATFORM_QUERY_RE.search(query or ""):
        return {}
    if overview is None:
        overview = learning_service.get_overview(db, user)
    if not overview.subjects:
        return {}

    conv, recent_hist, mem = turn or _resolve_turn_context(query, conversation_history)
    q_resolved = conv.retrieval_query or query
    q_full = _scope_query_text(q_resolved, recent_hist)
    full_score, full_subj, full_ch = _best_learning_match(overview, q_full)

    # ponytail: practice/ask/explain follow-ups keep the chapter from earlier turns
    # so a typo like "preposition" does not jump to an English grammar chapter.
    if mode in _TEXTBOOK_MODES and recent_hist:
        hist_score, hist_subj, hist_ch = _latest_history_match(overview, recent_hist, mem)
        if hist_ch is not None and hist_score >= 4:
            q_cur = _norm(query or "")
            cur_score, cur_subj, cur_ch = _best_learning_match(overview, q_cur)
            cur_label = (cur_ch.chapter or cur_ch.file_name or "") if cur_ch else ""
            explicit_switch = (
                cur_ch is not None
                and cur_ch.id != hist_ch.id
                and (
                    cur_score >= hist_score + 2
                    or _title_match_score(q_cur, cur_label, cur_ch.file_name or "") >= 8
                )
            )
            if explicit_switch:
                return _scope_dict(cur_subj, cur_ch, cur_score)
            named_now = _named_subjects(overview.subjects, q_cur)
            if len(named_now) < len(overview.subjects) and hist_subj not in named_now:
                # They named another subject ("now chapter 1 in english") — leave the old chapter.
                q_full = q_cur
                full_score, full_subj, full_ch = cur_score, cur_subj, cur_ch
            else:
                return _scope_dict(hist_subj, hist_ch, hist_score)

    scoped = _scope_dict(full_subj, full_ch, full_score)
    # If title match missed (any subject), fall back to content search across enrolled
    # textbooks so section headings still resolve — free mode too, so its academic answers
    # stay grounded in the student's book when it covers the topic.
    # A "chapter N" that matched nothing stays unresolved: guessing another chapter
    # is how "chapter 1 in english" got answered from Science.
    if (
        not scoped.get("chapter_id")
        and not extract_mentioned_chapter_numbers(q_full)
    ):
        content_scope = _scope_from_enrolled_content(overview, q_full)
        if content_scope.get("chapter_id"):
            return content_scope
    return scoped


def _format_detected(scope: dict) -> str:
    if not scope:
        return "DETECTED SCOPE:\n- None yet — infer topic from the student question and enrolled subjects."
    lines = ["DETECTED SCOPE:"]
    if scope.get("subject_name"):
        lines.append(f"- Subject: {scope['subject_name']}")
    if scope.get("chapter_name"):
        lines.append(f"- Chapter: {scope['chapter_name']}")
    if scope.get("board") or scope.get("class_level"):
        lines.append(f"- Board/class: {scope.get('board', '')} {scope.get('class_level', '')}".strip())
    return "\n".join(lines)


def _chapter_text_fallback(collection: str, chapter_id: str, chapter_name: str, query: str) -> list:
    """Semantic search came back empty (or the embedding model is down): read the chapter's
    stored chunks and keep the ones sharing the most words with the question."""
    try:
        from app.services.query_match import keyword_match_score
        from app.services.vector_service import fetch_chapter_chunks

        chunks = fetch_chapter_chunks(collection, [chapter_id], chapter_names=[chapter_name], limit=300)
    except Exception:
        logger.warning("assistant chapter-text fallback failed (chapter=%s)", chapter_id, exc_info=True)
        return []
    scored = []
    for i, doc in enumerate(chunks or []):
        text = getattr(doc, "page_content", None) or ""
        if len(text.strip()) < 80:
            continue
        scored.append((keyword_match_score(query, text), -i, doc))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    if scored and scored[0][0] <= 0:
        # Nothing matched ("give me a problem on this chapter"): the chapter's opening teaches its core idea.
        scored.sort(key=lambda x: x[1], reverse=True)
    return [d for _, _, d in scored[:ASSISTANT_RAG_CHUNKS]]


_WHOLE_CHAPTER_RE = re.compile(
    r"\b(?:step\s+by\s+step|main\s+ideas?|overview|whole\s+chapter|important\s+to\s+know|summar\w*|"
    r"key\s+points|what\s+is\s+(?:this\s+)?chapter\s+about|revise|revision)\b",
    re.I,
)
_SKIP_SECTION_RE = re.compile(r"^(?:figure\s+it\s+out|summary|page\s+no\.?.*|try\s+these|exercises?)$", re.I)


def _chapter_outline(collection: str, chapter_id: str, chapter_name: str) -> str:
    """Section titles in book order, for "explain the chapter"
    requests — search alone returned two sections, so the overview skipped rhombus, kite and
    trapezium."""
    try:
        from app.services.vector_service import fetch_chapter_chunks

        chunks = fetch_chapter_chunks(collection, [chapter_id], chapter_names=[chapter_name], limit=300)
    except Exception:
        logger.warning("assistant chapter outline failed (chapter=%s)", chapter_id, exc_info=True)
        return ""
    title_key = re.sub(r"[^a-z]", "", re.sub(r"^\s*\d+\.?\s*", "", chapter_name.lower()))
    sections: list[str] = []
    for doc in chunks or []:
        meta = getattr(doc, "metadata", None) or {}
        raw = re.sub(r"[\x00-\x1f]", "", str(meta.get("section_title") or meta.get("section") or "")).strip()
        words = raw.split()
        half = len(words) // 2
        if half and words[:half] == words[half:]:
            raw = " ".join(words[:half])  # "Figure it Out Figure it Out"
        key = re.sub(r"[^a-z]", "", raw.lower())
        if not raw or _SKIP_SECTION_RE.match(raw) or key == title_key or raw in sections:
            continue
        sections.append(raw)
    if not sections:
        return ""
    # The book's "Summary" pages can be true/false exercises ("Isosceles trapeziums are
    # parallelograms"), so only the section titles go in — never its statements as facts.
    return "CHAPTER OUTLINE (sections in book order — cover each main idea briefly): " + "; ".join(sections[:14])


def _textbook_snippets(
    scope: dict,
    query: str,
    *,
    agent_mode: str = "ask",
    conversation_history: list[dict[str, str]] | None = None,
) -> str:
    """Best-effort RAG snippets from the detected chapter; fail open."""
    chapter_id = scope.get("chapter_id")
    board = scope.get("board") or ""
    class_level = scope.get("class_level") or ""
    subject_name = scope.get("subject_name") or ""
    if not chapter_id or not subject_name:
        return ""
    mode = normalize_agent_mode(agent_mode)
    conv, recent_hist, mem = _resolve_turn_context(
        query,
        conversation_history,
        chapter=(scope.get("chapter_name") or ""),
    )
    rag_query = conv.retrieval_query or query
    if mode in _TEXTBOOK_MODES:
        chapter = (scope.get("chapter_name") or "").strip()
        context_q = _scope_query_text(rag_query, recent_hist)
        rag_query = f"{chapter} {context_q}".strip() if chapter else context_q
    try:
        from app.services.chapter_collection import resolve_chat_collection
        from app.services.section_retrieval import retrieve_for_tutor_query

        # The chapter's own collection (uploads can live under a differently named one than
        # "{board}_{class}_{subject}") — a wrong name silently returned nothing, and the
        # student got "I could not find the textbook content for Quadrilaterals".
        collection = resolve_chat_collection(board, class_level, subject_name, [str(chapter_id)])
        try:
            docs, _scope, _instr = retrieve_for_tutor_query(
                rag_query,
                collection_name=collection,
                chapter_ids=[str(chapter_id)],
                chapter_names=[scope.get("chapter_name") or ""],
            )
        except Exception:
            logger.warning("assistant semantic retrieval failed; using chapter text", exc_info=True)
            docs = []
        if not docs:
            docs = _chapter_text_fallback(collection, str(chapter_id), scope.get("chapter_name") or "", rag_query)
        if not docs:
            return ""
        bits: list[str] = []
        if mode in ("explain", "ask") and _WHOLE_CHAPTER_RE.search(query or ""):
            outline = _chapter_outline(collection, str(chapter_id), scope.get("chapter_name") or "")
            if outline:
                bits.append(outline)
        for doc in docs[:ASSISTANT_RAG_CHUNKS]:
            text = (getattr(doc, "page_content", None) or str(doc) or "").strip()
            if text:
                bits.append(text[:ASSISTANT_RAG_CHUNK_CHARS])
        if not bits:
            return ""
        if mode == "free":
            header = (
                "TEXTBOOK CONTEXT (prefer when relevant; still answer if the question "
                "is outside this material):\n"
            )
        else:
            header = (
                "TEXTBOOK CONTEXT (from the student's chapter — base problems and explanations on this material):\n"
            )
        return header + "\n---\n".join(bits)
    except Exception:
        logger.warning(
            "assistant textbook retrieval failed (chapter=%s, subject=%s)",
            chapter_id,
            subject_name,
            exc_info=True,
        )
        return ""


def _today() -> datetime:
    try:
        return datetime.now(ZoneInfo(os.environ.get("TUTOR_TIMEZONE", "Asia/Kolkata")))
    except Exception:
        return datetime.now()


def _date_block(mode: str, *, has_web: bool) -> str:
    """The model's knowledge stops at its training date; without today's date it talks as if it
    were still that year."""
    line = f"TODAY'S DATE: {_today().strftime('%A, %d %B %Y')}."
    if mode != "free" or has_web:
        return line
    return (
        line
        + " Your general knowledge comes from training and may be out of date. For anything that changes "
        "over time (news, who holds an office, sports results, prices, recent discoveries or launches), say "
        "that your information may not be the latest and suggest checking a trusted, up-to-date source."
    )


def _build_messages(
    *,
    context: str,
    student_name: str,
    query: str,
    conversation_history: list[dict[str, str]] | None,
    agent_mode: str,
    detected: str,
    textbook: str,
    conversation_memory: str = "",
    image_understanding_block: str = "",
    math_prompt_block: str = "",
    web_block: str = "",
    web_toggle_hint: str = "",
) -> list[dict[str, str]]:
    mode = normalize_agent_mode(agent_mode)
    template = _MODE_PROMPTS[mode]
    if textbook.strip():
        textbook_block = textbook
    elif mode == "free":
        textbook_block = (
            "TEXTBOOK CONTEXT:\n- None for this turn. "
            "Answer from general knowledge at their grade level, even if the topic is not one of their subjects."
        )
    else:
        textbook_block = (
            "TEXTBOOK CONTEXT:\n- None retrieved for this turn. "
            "If DETECTED SCOPE names a chapter, still help with that chapter's topic using standard "
            "grade-level knowledge of it (problems and explanations stay on that chapter), and never "
            "mention retrieval, loading or anything technical. "
            "Do not invent textbook page or figure details, and never answer from a different subject. "
            "If DETECTED SCOPE names a subject but no chapter, say you couldn't find that "
            "chapter in their book for that subject and list its chapter titles from STUDENT CONTEXT "
            "so they can pick one. Otherwise tell the student to use Ask Learn Mastro (free chat) "
            "for general or out-of-book questions."
        )
    system = template.format(
        student_name=_first_name(student_name),
        context=context,
        detected=detected,
        textbook=textbook_block,
    )
    from app.services.answer_clarity import CHILD_SIMPLE

    system = system + "\n\n" + CHILD_SIMPLE
    if not image_understanding_block.strip():  # the same length and order of explaining as the chapter chat
        from app.services.chat_brain import notes_for

        system = system + "\n\nFOR THIS MESSAGE (goes before the length rules above):\n" + "\n".join(notes_for(query or ""))
    system = system + "\n\n" + _date_block(mode, has_web=bool(web_block.strip()))
    if web_block.strip():
        system = system + f"\n\n{web_block.strip()}"
    if web_toggle_hint.strip():
        system = system + f"\n\n{web_toggle_hint.strip()}"
    if conversation_memory.strip():
        system = system + f"\n\n{conversation_memory}"
    if image_understanding_block.strip():
        system = system + f"\n\n{image_understanding_block.strip()}"
    if math_prompt_block.strip():
        system = system + f"\n\n{math_prompt_block.strip()}"
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    if conversation_history:
        for turn in conversation_history[-8:]:
            role = (turn.get("role") or "").strip()
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})
    user_q = (query or "").strip() or "Please help me with the attached image."
    messages.append({"role": "user", "content": user_q})
    return messages


def build_greeting(user: User) -> str:
    # ponytail: no auto greeting bubble — chat starts empty with suggestion chips
    return ""


def mode_suggested_prompts(db: Session, user: User, agent_mode: str, *, overview=None) -> list[str]:
    mode = normalize_agent_mode(agent_mode)
    if mode == "free":
        return build_suggested_prompts(db, user, overview=overview)
    if overview is None:
        overview = learning_service.get_overview(db, user)
    # The chips must name a chapter together with ITS subject: "What does English - Poorvi say
    # about this chapter?" sat next to a Quadrilaterals chip because the first subject was used.
    cl = overview.continue_learning
    subject = cl.subject_name if cl else (overview.subjects[0].subject_name if overview.subjects else "")
    chapter = (cl.chapter_name or cl.file_name) if cl else None
    if not chapter:
        for subj in overview.subjects:
            if subj.chapters:
                subject = subj.subject_name
                chapter = subj.chapters[0].chapter or subj.chapters[0].file_name
                break
    topic = chapter or subject or "your textbook"
    # A second chapter from another subject, so the chips show the mode covers every book.
    other = ""
    for subj in overview.subjects:
        if subj.subject_name != subject and subj.chapters:
            other_ch = subj.chapters[0].chapter or subj.chapters[0].file_name
            other = f"{other_ch} ({subj.subject_name})" if other_ch else ""
            break
    if mode == "ask":
        return [p for p in (
            f"What is important to know about {topic}?",
            f"What is {other} about?" if other else "",
            f"Quick question about {topic}",
        ) if p][:6]
    if mode == "practice":
        return [p for p in (
            f"Give me a practice problem on {topic}",
            "Give me an easy problem first",
            f"Quiz me on {other}" if other else "",
        ) if p][:6]
    return [
        f"Explain {topic} step by step",
        f"Explain the main ideas of {other}" if other else f"Explain the key terms in {topic}",
        "Explain with a simple example",
    ][:6]


@dataclass
class _Turn:
    query: str
    messages: list[dict[str, str]]
    overview: object
    fallback: str
    plan: ListTurnPlan = field(default_factory=ListTurnPlan)
    sources: list[dict] = field(default_factory=list)
    web_images: list[dict] = field(default_factory=list)

    def incomplete(self, answer: str) -> bool:
        if self.plan.expected_items:
            return self.plan.list_incomplete(answer)
        return _looks_incomplete(answer)


async def _understand_images_for_turn(user: User, overview, query: str, image_ids: list[str]):
    from app.modules.image_understanding.service import understand as understand_images

    class_level = str(getattr(overview, "class_level", "") or "")
    return await understand_images(
        image_ids,
        query,
        user_id=int(user.id),
        class_level=class_level,
    )


def _prepare_turn(
    db: Session,
    user: User,
    *,
    overview,
    query: str,
    retrieval_query: str,
    conversation_history: list[dict[str, str]] | None,
    mode: str,
    image_unclear: bool,
    image_block: str,
    math_block: str,
    voice_mode: bool = False,
    force_web: bool = False,
    show_web_toggle_hint: bool = False,
) -> tuple[list[dict[str, str]], str, list[dict], list[dict]]:
    """Blocking turn setup (DB, embeddings, vector search, SymPy) — run in a worker thread.

    Returns the LLM messages, fallback text, web sources, and optional web images.
    """
    context = build_student_context(db, user, overview=overview)
    turn = _resolve_turn_context(query, conversation_history)
    _conv, recent_hist, mem = turn
    scope_q = retrieval_query or query
    # Unreadable image: the tutor must ask for a clearer photo, so don't fetch unrelated textbook text.
    scope = {} if image_unclear else detect_learning_scope(
        db,
        user,
        scope_q,
        recent_hist,
        agent_mode=mode,
        overview=overview,
        turn=turn if scope_q == query else None,
    )
    textbook = (
        _textbook_snippets(
            scope,
            scope_q,
            agent_mode=mode,
            conversation_history=recent_hist,
        )
        if scope
        else ""
    )
    math_block = math_block or _prepare_math_engine_block(
        query,
        subject_name=scope.get("subject_name", ""),
        class_level="",
        context=textbook,
        conversation_history=recent_hist,
    )
    # Practice: check the student's number against an exactly computed answer before the
    # model grades it (it marked 85° correct for 360 − (80 + 95 + 110) = 75°).
    if mode == "practice":
        from app.services.practice_check import answer_check_block

        check = answer_check_block(query, recent_hist)
        if check:
            math_block = f"{math_block}\n\n{check}".strip()
    # Free mode only: recent / changing facts come from a live web search (off without a key).
    # Factual "who/what/when" questions also get encyclopedia notes (free, no key): the model's
    # memory got "Who was Gandhi's guru?" wrong, and the textbook never says "guru".
    # Explicit "show me a picture of…" also fetches safe web images for the UI.
    # The student's "Web search" toggle forces a lookup in any mode.
    web_block, sources, web_images = "", [], []
    if force_web or (mode == "free" and not image_block):
        from app.services import reference_lookup, web_search

        factual = reference_lookup.needs_reference(query)
        image_ask = web_search.wants_images(query)
        with ThreadPoolExecutor(max_workers=2) as pool:
            web_f = pool.submit(
                web_search.search,
                query,
                today=_today(),
                factual=factual,
                want_images=image_ask,
                force=force_web,
            )
            ref_f = pool.submit(reference_lookup.lookup, query) if factual else None
            found = web_f.result()
            notes = ref_f.result() if ref_f is not None else None
        blocks = []
        if notes:
            blocks.append(reference_lookup.prompt_block(notes))
        if found:
            blocks.append(web_search.prompt_block(found))
            sources = web_search.sources_payload(found)
            if image_ask:
                web_images = web_search.images_payload(found)
        if image_ask and not web_images and not voice_mode and web_search.enabled():
            blocks.append(web_search.IMAGES_UNAVAILABLE_BLOCK)
        if notes and not found:
            sources = [
                {"n": i, "title": t, "url": "https://en.wikipedia.org/wiki/" + t.replace(" ", "_"), "site": "wikipedia.org"}
                for i, t in enumerate(notes.titles[:3], 1)
            ]
        web_block = "\n\n".join(blocks)
        if web_block and voice_mode:
            web_block += "\nThis answer is spoken: don't read out citation numbers or links — name the source once if useful."
    web_toggle_hint = ""
    if show_web_toggle_hint and not force_web and not voice_mode and not image_block and not sources and not web_images:
        from app.services.web_search import WEB_SEARCH_TOGGLE_HINT

        web_toggle_hint = WEB_SEARCH_TOGGLE_HINT
    messages = _build_messages(
        context=context,
        student_name=user.full_name,
        query=query,
        conversation_history=recent_hist,
        agent_mode=mode,
        detected=_format_detected(scope),
        textbook=textbook,
        conversation_memory=format_memory_for_prompt(mem),
        image_understanding_block=image_block,
        math_prompt_block=math_block,
        web_block=web_block,
        web_toggle_hint=web_toggle_hint,
    )
    return messages, _fallback_text(mode, textbook), sources, web_images


async def _start_turn(
    db: Session,
    user: User,
    *,
    query: str,
    conversation_history: list[dict[str, str]] | None,
    mode: str,
    image_ids: list[str] | None,
    on_image_status=None,
    voice_mode: bool = False,
    web_search: bool = False,
    web_search_available: bool = False,
) -> _Turn:
    overview = await asyncio.to_thread(learning_service.get_overview, db, user)
    image_block = ""
    math_block = ""
    retrieval_query = query
    image_unclear = False
    if image_ids:
        bundle = await _understand_images_for_turn(user, overview, query, image_ids)
        if bundle:
            image_unclear = bundle.result.status == "unclear"
            image_block = bundle.tutor_prompt_block
            math_block = bundle.math_prompt_block
            if bundle.retrieval_query:
                retrieval_query = bundle.retrieval_query
            if not (query or "").strip():
                query = bundle.retrieval_query or "Please help me with the attached image."
            if on_image_status:
                await on_image_status(
                    "\0STATUS:image_understood:"
                    f"{bundle.result.image_type}:{bundle.intent}:{bundle.result.confidence}"
                )
    messages, fallback, sources, web_images = await asyncio.to_thread(
        _prepare_turn,
        db,
        user,
        overview=overview,
        query=query,
        retrieval_query=retrieval_query,
        conversation_history=conversation_history,
        mode=mode,
        image_unclear=image_unclear,
        image_block=image_block,
        math_block=math_block,
        voice_mode=voice_mode,
        force_web=web_search,
        show_web_toggle_hint=web_search_available,
    )
    plan = plan_list_turn(query, conversation_history, voice_mode=voice_mode)
    if plan.prompt_block:
        messages[0]["content"] += f"\n\n{plan.prompt_block}"
    return _Turn(
        query=query,
        messages=messages,
        overview=overview,
        fallback=fallback,
        plan=plan,
        sources=sources,
        web_images=web_images,
    )


async def chat(
    db: Session,
    user: User,
    *,
    query: str,
    conversation_history: list[dict[str, str]] | None = None,
    agent_mode: str = "free",
    image_ids: list[str] | None = None,
    voice_mode: bool = False,
    web_search: bool = False,
    web_search_available: bool = False,
) -> tuple[str, list[str]]:
    mode = normalize_agent_mode(agent_mode)
    try:
        from app.modules.monitoring.activity import bind_request_surface

        bind_request_surface(
            agent_mode=mode,
            voice_mode=False,
            feature="assistant",
        )
    except Exception:
        pass
    turn = await _start_turn(
        db,
        user,
        query=query,
        conversation_history=conversation_history,
        mode=mode,
        image_ids=image_ids,
        voice_mode=voice_mode,
        web_search=web_search,
        web_search_available=web_search_available,
    )
    messages = turn.messages
    answer = (
        await _call_mistral_async(
            messages,
            max_tokens=turn.plan.max_tokens,
            feature="assistant",
            empty_fallback=turn.fallback,
        )
        or ""
    ).strip() or turn.fallback
    if answer != turn.fallback and turn.incomplete(answer):
        more = (
            await _call_mistral_async(
                _with_continue(messages, answer, turn.plan.continue_prompt),
                max_tokens=turn.plan.max_tokens,
                feature="assistant",
                empty_fallback="",
            )
            or ""
        ).strip()
        tail = _continuation_tail(answer, more)
        if tail is None:
            # Model restarted instead of continuing; keep the restart if it is the complete one.
            if not turn.incomplete(more):
                answer = more
        elif tail:
            answer = (answer.rstrip() + tail).strip()
    prompts = await asyncio.to_thread(mode_suggested_prompts, db, user, mode, overview=turn.overview)
    return answer, prompts


async def _checked_stream(messages: list[dict[str, str]], query: str, max_tokens: int | None) -> AsyncIterator[str]:
    """The typed reply with the same supplies and the same checks as the chapter chat.

    The Ask window had neither (2027-01-01): a Telugu reply came with Chinese letters, a first word took
    up to 15 s, and nothing looked at the sums.
    """
    from app.services import chat_brain
    from app.services.chat_service.llm import fit_prompt_budget
    from app.services.chat_service.qa import _answer_policy, _continue_correctly, _StockCheckinTail, _verified_answer
    from app.services.exact_sum import ResultLast
    from app.services.live_check import LiveCheck

    messages = fit_prompt_budget(messages)
    limit = max_tokens or 1200
    whole, result_last, live = _StockCheckinTail(), ResultLast(), LiveCheck(query=query)
    async for token in chat_brain.stream_answer(
        # The free backup takes about 8,000 tokens a minute, and Telugu letters cost several each.
        messages, small=fit_prompt_budget(messages, 9000), max_tokens=limit, mode="fast", indic=bool(chat_brain.INDIC_LETTERS.search(query))
    ):
        token = result_last.feed(whole.feed(token))
        token = await live.feed(token) if token else ""
        if token:
            yield token
    tail = result_last.feed(whole.flush()) + result_last.flush()
    tail = await live.feed(tail) if tail else ""
    if tail:
        yield tail

    async def put_right(sent: str, held: str) -> str:
        policy = _answer_policy(query, "Mathematics", "explanation", "", voice=False)
        if sent.strip():
            return await _continue_correctly(messages, sent, held, policy, limit)
        return await _verified_answer(messages, held, policy, limit, "Mathematics")

    rest = await live.finish(put_right)
    if rest:
        yield rest


async def chat_stream(
    db: Session,
    user: User,
    *,
    query: str,
    conversation_history: list[dict[str, str]] | None = None,
    agent_mode: str = "free",
    image_ids: list[str] | None = None,
    voice_mode: bool = False,
    web_search: bool = False,
    web_search_available: bool = False,
) -> AsyncIterator[str]:
    mode = normalize_agent_mode(agent_mode)
    try:
        from app.modules.monitoring.activity import bind_request_surface

        # Voice using Ask/Practice/Explain/Free still counts as that product surface.
        bind_request_surface(agent_mode=mode, voice_mode=False, feature="assistant")
    except Exception:
        pass
    # Sent before any setup so the client (and proxies) get bytes immediately.
    yield "\0STATUS:searching"
    if image_ids:
        yield "\0STATUS:image_processing"
    statuses: list[str] = []

    async def _queue_status(s: str) -> None:
        statuses.append(s)

    # Vision can take up to IMAGE_ANALYSIS_TIMEOUT (~45s). Voice clients abort
    # after ~20s of silence, so keep sending status lines while _start_turn runs.
    turn_task = asyncio.create_task(
        _start_turn(
            db,
            user,
            query=query,
            conversation_history=conversation_history,
            mode=mode,
            image_ids=image_ids,
            on_image_status=_queue_status,
            voice_mode=voice_mode,
            web_search=web_search,
            web_search_available=web_search_available,
        )
    )
    while not turn_task.done():
        try:
            await asyncio.wait_for(asyncio.shield(turn_task), timeout=5.0)
        except asyncio.TimeoutError:
            if image_ids:
                yield "\0STATUS:image_processing"
    turn = turn_task.result()
    # Everything needed is loaded: don't hold a database connection while the AI writes.
    await asyncio.to_thread(db.close)
    for s in statuses:
        yield s
    if turn.sources or turn.web_images:
        import json as _json

        if turn.sources:
            yield "\0SOURCES:" + _json.dumps(turn.sources, ensure_ascii=False)
        if turn.web_images:
            yield "\0IMAGES:" + _json.dumps(turn.web_images, ensure_ascii=False)
    messages = turn.messages
    parts: list[str] = []
    try:
        async for token in (
            _stream_mistral_async(messages, max_tokens=turn.plan.max_tokens, feature="assistant")
            if voice_mode
            else _checked_stream(messages, query, turn.plan.max_tokens)
        ):
            parts.append(token)
            yield token
    except Exception:
        # Every provider rate-limited or down: end the turn with a reply, not a broken stream.
        logger.warning("assistant LLM stream failed", exc_info=True)
        # Never leave half an answer looking like a whole one.
        yield STREAM_CUT_LINE if "".join(parts).strip() else turn.fallback
        return
    answer = "".join(parts).strip()
    if not answer:
        yield turn.fallback
        return
    if not turn.incomplete(answer):
        return
    # One continuation pass — buffer its start so an echoed overlap or a full restart
    # never gets streamed on top of what the student already sees.
    probe = ""
    checked = False
    try:
        async for token in _stream_mistral_async(
            _with_continue(messages, answer, turn.plan.continue_prompt),
            max_tokens=turn.plan.max_tokens,
            feature="assistant",
        ):
            if checked:
                yield token
                continue
            probe += token
            if len(probe.lstrip()) < _CONTINUE_PROBE_CHARS:
                continue
            checked = True
            tail = _continuation_tail(answer, probe)
            if tail is None:
                return
            if tail:
                yield tail
    except Exception:
        logger.warning("assistant continuation stream failed", exc_info=True)
        return
    if not checked:
        tail = _continuation_tail(answer, probe)
        if tail:
            yield tail


if __name__ == "__main__":
    assert _first_name("Alex Kumar") == "Alex"
    assert normalize_agent_mode("ASK") == "ask"
    assert normalize_agent_mode("nope") == "free"
    # Modes stay distinct: free = out-of-book OK; quick-start = textbook-only redirect.
    assert "outside their uploaded textbook" in _FREE_PROMPT
    assert "SHORT, direct answer" in _ASK_PROMPT
    assert "SMALL or MEDIUM" in _LENGTH_STYLE
    assert "40 to 120 words" in _FREE_PROMPT
    assert "Always finish completely" in _FREE_PROMPT
    assert _looks_incomplete("Step 2: Add Single-Digit Numbers. Write them vertically:")
    assert not _looks_incomplete("Adding is combining groups. 4 + 7 = 11.")
    assert "ANY enrolled textbook chapter" in _ASK_PROMPT
    assert "do not need to say \"switch\"" in _ASK_PROMPT
    assert "ONE practice problem" in _PRACTICE_PROMPT
    assert "Answer the exact question" in _PRACTICE_PROMPT
    assert "ONE short follow-up question" in _PRACTICE_PROMPT
    assert "Chapter stickiness" in _PRACTICE_PROMPT
    assert "step-by-step explanation" in _EXPLAIN_PROMPT or "mini-explanation" in _EXPLAIN_PROMPT
    for prompt in (_ASK_PROMPT, _PRACTICE_PROMPT, _EXPLAIN_PROMPT):
        assert "Ask Learn Mastro" in prompt
        assert "TEXTBOOK CONTEXT" in prompt
    # Cold-start: short in-book words like "wit" must hit chapter titles.
    assert _title_match_score(_norm("What is wit?"), "Unit 1 - Wit and Wisdom") >= 2
    assert _title_match_score(_norm("What is wit?"), "Photosynthesis") == 0
    # Stem overlap works across subjects (not Social-only).
    assert (
        _title_match_score(
            _norm("when does Nature becomes A resource?"),
            "Chapter 1 - Natural Resources and Their Use",
        )
        >= 2
    )
    assert _title_match_score(_norm("fraction problems"), "Chapter 2 - Fractions and Decimals") >= 2
    assert (
        _title_match_score(
            _norm("how do plants photosynthesize"),
            "Chapter 5 - Photosynthesis in Plants",
        )
        >= 2
    )
    # Chapter number in the question is an explicit title hit.
    assert (
        _title_match_score(
            _norm("explain me social chapter 2"),
            "Chapter 2 - Reshaping India's Political Map",
        )
        >= 8
    )
    assert (
        _title_match_score(
            _norm("explain me social chapter 2"),
            "Chapter 1 - Natural Resources and Their Use",
        )
        < 8
    )
    assert _TEXTBOOK_MODES == frozenset({"ask", "practice", "explain"})
    # Follow-up inherits prior user turn that named the chapter.
    q2 = _scope_query_text(
        "What is wit?",
        [{"role": "user", "content": "What is important to know about Unit 1 - Wit and Wisdom?"}],
    )
    assert "wit" in q2 and "wisdom" in q2
    # "chapter 1 in english" must stay in English even though only Science titles say "Chapter 1".
    from types import SimpleNamespace as NS

    sci1 = NS(id=1, chapter="Chapter 1: Exploring the Investigative World of Science", file_name="hecu101.pdf")
    eng_a = NS(id=2, chapter="A Tale of Two Birds", file_name="hepr101.pdf")
    eng_b = NS(id=3, chapter="The Wit that Won Hearts", file_name="hepr103.pdf")
    eng_untagged = NS(id=4, chapter="Somebody's Mother", file_name="x.pdf")
    ov = NS(
        subjects=[
            NS(subject_name="Science", chapters=[sci1]),
            NS(subject_name="English", chapters=[eng_b, eng_a, eng_untagged]),
        ]
    )
    _, subj, ch = _best_learning_match(ov, _norm("any way explain chapter 1 in english"))
    assert subj.subject_name == "English" and ch is eng_a, (subj, ch)
    _, subj, ch = _best_learning_match(ov, _norm("explain chapter 1"))
    assert ch in (sci1, eng_a)
    # Subject named, no chapter matched → subject only, never the alphabetically-first chapter.
    _, subj, ch = _best_learning_match(ov, _norm("explain chapter 7 in english"))
    assert subj.subject_name == "English" and ch is None
    assert _title_number("Unit 2 - Values and Dispositions", "unit2.pdf") is None
    assert _title_number("Somebody's Mother", "9eaddd2923_hepr103.pdf") == 3
    assert _title_number("Somebody's Mother", "notes.pdf") is None
    print("student_assistant service self-check ok")
