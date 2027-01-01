"""
Chapter Awareness Mode — programmatic coverage assessment and student choice handling.

Detects when a question is fully, partially, or not covered by the selected chapter
using retrieval evidence (not prompt-only instructions).
"""

from __future__ import annotations

import asyncio
import difflib
import logging
import os
import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

logger = logging.getLogger(__name__)

_CHAPTER_NUM_RE = re.compile(r"chapter\s*(\d+)", re.I)

_TOPIC_STOPWORDS = frozenset({
    "the", "a", "an", "is", "are", "was", "were", "in", "on", "at", "of",
    "and", "or", "to", "for", "with", "by", "from", "this", "that", "it",
    "its", "as", "be", "been", "being", "have", "has", "had", "not", "no",
    "explain", "describe", "what", "how", "why", "when", "where", "about",
    "who", "whom", "whose", "which", "did", "does", "do",  # question words carry no topic

    "tell", "give", "can", "you", "me", "please", "define", "meaning",
    "summarize", "summarise", "summary", "overview",
    "some", "any", "another", "other",  # quantifiers — "give me some/another X" carries no topic on its own
    "chapter",  # meta — "tell about this chapter" is about the session, not a topic term
    "lesson", "topic",  # meta — "the lesson" refers to current session, not a search term
})

# Tutoring meta-language: never a curriculum topic on its own ("explain in deep").
# Excluded only from chapter-wall scoring — chapter titles and math concept matching
# still use the full vocabulary ("Simple Equations", "Understanding Quadrilaterals").
_META_TUTORING_WORDS = frozenset({
    "deep", "deeper", "deeply", "understand", "understanding", "understood",
    "telling", "detail", "details", "detailed", "want", "more",
    "easier", "again", "confused", "clear",
    "say", "saying", "told", "asking", "asked",
    # "give me additional examples" carries no topic identity of its own — it's
    # a request to keep expanding on whatever the student is already on, same
    # as "detail"/"more" above. Without these, "examples" alone was scored as
    # a substantive search term, sending retrieval hunting across the whole
    # subject index and occasionally landing a spurious top-hit in an
    # unrelated chapter — which then triggered a false "switch chapter?" ask.
    "example", "examples", "additional", "instance", "instances",
})

_CHAPTER_META_QUERY_RE = re.compile(
    r"(?:"
    r"(?:tell(?:\s+me)?|explain|describe|summarize|summarise|summary|overview|introduce|introduction)\s+"
    r"(?:(?:me|us)\s+)?(?:about\s+)?(?:(?:this|the|current)\s+)?chapter\b"
    r"|(?:(?:this|the|current)\s+chapter)\s+(?:is\s+)?about\b"
    r"|what(?:'s|\s+(?:is|does|will|are))\s+(?:in|this|the)\s+chapter\b"
    r"|topics?\s+(?:in|of|from|covered\s+in)\s+(?:(?:this|the|current)\s+)?chapter\b"
    # "What topics are present/covered in this chapter?"
    r"|topics?\s+(?:are\s+)?(?:present|covered|included|there)\s+in\s+(?:(?:this|the|current)\s+)?chapter\b"
    r"|what\s+topics?\s+(?:are\s+)?(?:present|covered|there|included|in)\b"
    r"|(?:list|name|give)\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?topics?\b"
    r"|table\s+of\s+contents|chapter\s+contents?\b"
    r")",
    re.I,
)

# Current-lesson requests — "the lesson" means the selected chapter session, not a topic term.
_CURRENT_LESSON_QUERY_RE = re.compile(
    r"(?:"
    r"(?:tell(?:\s+me)?|explain|describe|summarize|summarise|summary|overview|introduce|introduction|teach(?:\s+me)?)\s+"
    r"(?:(?:me|us)\s+)?(?:about\s+)?(?:(?:this|the|current)\s+)?(?:lesson|topic)\b"
    r"|(?:(?:this|the|current)\s+(?:lesson|topic))\s+(?:is\s+)?about\b"
    r"|what(?:'s|\s+(?:is|does|will|are))\s+(?:in|this|the)\s+(?:lesson|topic)\b"
    r"|(?:what\s+(?:is|are)\s+)?(?:(?:this|the|current)\s+)?(?:lesson|topic)\s+about\b"
    r"|(?:the\s+)?(?:lesson|topic)\s+(?:we(?:'re|\s+are)\s+(?:learning|studying|covering))\b"
    # "what is the main message / theme / moral of this lesson|story|poem" — about the lesson itself.
    r"|(?:main|central|key|big|overall)?\s*(?:message|idea|ideas|theme|themes|moral|point|points|summary|gist)\s+"
    r"(?:of|in|from)\s+(?:this|the|current)\s+(?:lesson|chapter|story|poem|unit|text|play|essay)\b"
    r"|(?:this|the)\s+(?:story|poem|unit|play|essay)\s+(?:is\s+)?about\b"
    r")",
    re.I,
)

_SKIP_TOPIC_SCOPE_RE = re.compile(
    r"^(hi|hello|hey|hii|"
    # A friendly aside, not a topic: "tell me a joke" got "That's not in this book".
    r"(?:(?:can|could|will)\s+you\s+)?(?:please\s+)?tell\s+(?:me\s+|us\s+)?(?:a|one|another|some)\s+(?:\w+\s+)?(?:jokes?|riddles?)|"
    r"i(?:'?m|\s+am)\s+(?:\w+\s+)?(?:bored|tired|sleepy|sad|hungry|happy|nervous|stressed)|"
    r"thanks|thank you|yes|yeah|yep|no|ok|okay|sure|"
    r"continue|go on|tell me more|explain more|simplify|summarize|summarise|"
    r"i\s+(?:did\s+not|don'?t)\s+understand|i\s+am\s+confused|"
    # Uncertainty responses ("I don't know") carry no topic content, same
    # class as "confused"/"what do you mean" above — without this they were
    # scored on the leftover words ("know"/"sure") and could spuriously
    # match content in an unrelated chapter, triggering a false switch-ask.
    r"i'?m\s+not\s+sure|i\s+am\s+not\s+sure|not\s+sure|no\s+clue|idk|"
    r"i\s+(?:do\s+not|don'?t|dont)\s+know|"
    r"what\s+do\s+you\s+mean|explain\s+again|"
    r"how\s+many\s+(?:maps?|figures?|figs?)\b|"
    r"(?:can\s+you\s+)?explain(?:\s+\w+){0,6}\s+(?:in\s+)?(?:deep(?:ly)?|detail)|"
    r"explain\s+this\s+deeply|explain\s+that\s+deeply)\b",
    re.I,
)

# Deepen / clarify follow-ups — continue current lesson, not a new chapter topic.
_DEEPEN_FOLLOWUP_RE = re.compile(
    r"(?:"
    r"\b(?:explain|tell)(?:\s+\w+){0,8}\s+(?:in\s+)?(?:deep(?:ly)?|more\s+detail|detail)\b"
    r"|\b(?:in\s+)?deep(?:ly)?\b"
    r"|\bmore\s+deep\b"
    r"|\bdeep\s+telling\b"
    r"|\b(?:want|need)\s+to\s+understand\b"
    r"|\bexplain\s+(?:this|that|it|what\s+you)\b"
    r"|\bhow\s+did\s+you\s+get\b"
    r"|\bmake\s+it\s+(?:simple|easier)\b"
    r"|\bsay\s+it\s+again\b"
    r")",
    re.I,
)

# Session follow-ups — summary, clarification, pronouns; not new chapter topics.
_SESSION_CONTINUATION_RE = re.compile(
    r"\b(?:"
    r"summarize|summarise|summary|key points?|main points?|recap|overview|"
    r"explain again|in simple words?|simpler|another example|one more example|"
    r"why|how come|what happened next|tell me more|go on|continue|"
    r"deeply|in deep|more deep|more detail|in detail|elaborate|"
    r"understand|understood|confused|"
    r"that|this|it|those|these|he|she|they|him|her|them|"
    r"previous|earlier|second point|first point|again"
    r")\b",
    re.I,
)
# Affirm/continue tokens only — not every ≤4-word STT fragment.
_SHORT_SESSION_CONTINUE_RE = re.compile(
    r"^(why|how|ok|okay|yes|yeah|yep|yup|sure|and|then|next|more|"
    r"go\s+on|continue|right|correct|exactly)\s*[.!?]*$",
    re.I,
)

# Explicit chapter switch — only these should trigger chapter-change flows.
_EXPLICIT_CHAPTER_SWITCH_RE = re.compile(
    r"\b(?:"
    r"(?:teach|learn|study|open|switch\s+to|move\s+to|go\s+to)\s+(?:me\s+)?chapter\s*\d+"
    r"|chapter\s*\d+\s+(?:please|now|next)"
    r"|(?:next|another)\s+chapter"
    r")\b",
    re.I,
)

# Teaching moves — not out-of-chapter topics (e.g. "conduct quiz", "give me a problem")
_PEDAGOGICAL_INTENT_RE = re.compile(
    r"(?:"
    r"\b(?:conduct|start|give|do|run|make)\s+(?:a\s+|me\s+a\s+|an?\s+)?(?:quiz|test|exam)\b"
    r"|\b(?:quiz|test)\s+me\b"
    r"|\bask\s+me\s+(?:a\s+)?(?:question|questions|quiz)\b"
    r"|\bgive\s+me\s+(?:a\s+|an?\s+)?(?:practice\s+)?(?:problem|question|exercise|quiz)\b"
    r"|\bpractice\s+(?:problem|problems|questions?)\b"
    r"|\b(?:real[- ]?life\s+example|quick\s+quiz|measure\s+weather)\b"
    r")",
    re.I,
)

# Student wants a textbook figure — not asking about the word "image" as a topic.
_IMAGE_REQUEST_RE = re.compile(
    r"\b("
    r"with\s+(?:an?\s+)?(?:images?|diagrams?|pictures?|figures?|maps?|illustrations?)|"
    r"(?:show|bring|get|fetch|display|open)\s+(?:me\s+)?(?:an?\s+|the\s+|any\s+|some\s+)?(?:\w+\s+){0,3}"
    r"(?:images?|diagrams?|pictures?|figures?|maps?|illustrations?)|"
    r"include\s+(?:an?\s+)?images?|"
    r"(?:see|want|need)\s+(?:an?\s+|the\s+|any\s+)?(?:images?|diagrams?|pictures?|figures?|maps?)|"
    r"(?:list|name)\s+(?:the\s+|all\s+)?(?:figures?|figs?|diagrams?|images?|maps?)|"
    r"(?:images?|figures?|diagrams?)\s+from\s+(?:the\s+|this\s+)?(?:textbook|chapter|book)|"
    r"textbook\s+(?:diagram|figure|image)s?"
    r")\b",
    re.I,
)

# Numeric / solve intents — student may bring a problem that uses chapter concepts
# but is not copied from the textbook.
_MATH_PROBLEM_RE = re.compile(
    r"(?:"
    r"\b(?:solve|calculate|compute|evaluate|simplify|prove|derive|work\s+out)\b"
    r"|\bfind\s+(?:the\s+)?(?:value|area|volume|perimeter|surface|side|length|"
    r"breadth|height|cube|square|root|product|sum|difference|quotient)\b"
    r"|\bwhat\s+is\s+(?:the\s+)?(?:area|volume|perimeter|surface\s+area|cube|square)\b"
    r"|\bhow\s+(?:many|much|long|far)\b"
    r"|\d"
    r")",
    re.I,
)

_MATH_SUBJECT_RE = re.compile(
    r"math|algebra|geometry|calculus|arithmetic|trigonometry|mensuration",
    re.I,
)

_AWARENESS_MARKER = "How would you like to continue?"

_STAY_CHOICE_RE = re.compile(
    r"^(?:a\b|option\s*a\b|"
    r"stay(?:\s+(?:in|within|with))?(?:\s+the)?\s+(?:current\s+)?chapter|"
    r"current\s+chapter\s+only|within\s+this\s+chapter|chapter\s+only)\b",
    re.I,
)
_SWITCH_CHOICE_RE = re.compile(
    r"^(?:b\b|option\s*b\b|switch(?:\s+chapter)?|other\s+chapter|"
    r"relevant\s+chapter|change\s+chapter)\b",
    re.I,
)
_GENERAL_CHOICE_RE = re.compile(
    r"^(?:c\b|option\s*c\b|general(?:\s+explanation)?|full\s+explanation|"
    r"explain\s+anyway|beyond\s+(?:this\s+)?chapter)\b",
    re.I,
)


class ChapterCoverageLevel(str, Enum):
    FULL = "full"
    PARTIAL = "partial"
    NONE = "none"


class ChapterScopeChoice(str, Enum):
    STAY = "stay"
    SWITCH = "switch"
    GENERAL = "general"


@dataclass
class ChapterCoverageAssessment:
    level: ChapterCoverageLevel
    topic_label: str
    current_chapter_label: str
    other_chapter_label: str | None = None
    other_chapter_id: str | None = None
    selected_hits: int = 0
    required_hits: int = 1
    selected_coverage: int = 0


def chapter_number_from_name(name: str) -> int | None:
    """Extract chapter number from labels like 'Chapter 2 - Understanding the Weather'."""
    m = _CHAPTER_NUM_RE.search(name or "")
    return int(m.group(1)) if m else None


def extract_mentioned_chapter_numbers(query: str) -> set[int]:
    return {int(m.group(1)) for m in _CHAPTER_NUM_RE.finditer(query or "")}


def selected_chapter_numbers(chapter_names: list[str]) -> set[int]:
    nums: set[int] = set()
    for name in chapter_names:
        n = chapter_number_from_name(name)
        if n is not None:
            nums.add(n)
    return nums


def substantive_query_terms(query: str) -> set[str]:
    terms = set(re.findall(r"\w+", (query or "").lower()))
    return {t for t in terms if len(t) >= 3 and t not in _TOPIC_STOPWORDS}


def content_substantive_terms(query: str) -> set[str]:
    """Topic terms for chapter-wall scoring — drops tutoring meta words."""
    return {t for t in substantive_query_terms(query) if t not in _META_TUTORING_WORDS}


def is_meta_only_follow_up(query: str) -> bool:
    """True when the utterance has no curriculum content terms (deepen/clarify only)."""
    q = (query or "").strip()
    if not q:
        return True
    if _DEEPEN_FOLLOWUP_RE.search(q):
        return not content_substantive_terms(q)
    if _SKIP_TOPIC_SCOPE_RE.match(q):
        return True
    terms = content_substantive_terms(q)
    return not terms and bool(_SESSION_CONTINUATION_RE.search(q) or len(q.split()) <= 6)


_GAP_CHECK_RE = re.compile(
    r"\b("
    r"(?:did|do)\s+(?:you|u)\s+miss|"
    r"miss(?:ed)?\s+anything|"
    r"anything\s+(?:missing|left\s+out)|"
    r"(?:leave|left)\s+(?:anything|something)\s+out|"
    r"what\s+did\s+you\s+(?:miss|leave\s+out|skip)|"
    r"is\s+(?:there\s+)?anything\s+missing"
    r")\b",
    re.I,
)


def is_gap_check_query(query: str) -> bool:
    """True when the student asks whether the last answer left chapter topics out."""
    return bool(_GAP_CHECK_RE.search(query or ""))


def is_current_lesson_query(query: str) -> bool:
    """True when the student refers to the current lesson/topic session, not a new search term."""
    q = (query or "").strip()
    if not q:
        return False
    if _CHAPTER_META_QUERY_RE.search(q):
        return True
    return bool(_CURRENT_LESSON_QUERY_RE.search(q))


def current_lesson_retrieval_query(chapter_label: str) -> str:
    """RAG query for overview/introduction of the active chapter."""
    label = (chapter_label or "").strip()
    focus = _chapter_focus_hint(label)
    parts = ["main concepts", "key ideas", "introduction", "overview"]
    if label:
        parts.append(label)
    if focus and focus.lower() not in label.lower():
        parts.append(focus)
    return " ".join(parts)


def is_chapter_awareness_prompt(text: str) -> bool:
    return _AWARENESS_MARKER in (text or "")


def _format_chapter_list(names: list[str]) -> str:
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return f"{names[0]}, {names[1]}, and {len(names) - 2} more"


def _current_chapter_label(chapter_names: list[str] | None) -> str:
    names = [n.strip() for n in (chapter_names or []) if n and str(n).strip()]
    if not names:
        return "your selected chapter"
    return _format_chapter_list(names)


def _chapter_focus_hint(chapter_label: str) -> str:
    """Short focus line from chapter title after the dash."""
    label = (chapter_label or "").strip()
    if " - " in label:
        return label.split(" - ", 1)[1].strip()
    return label


def build_chapter_awareness_message(
    assessment: ChapterCoverageAssessment, *, spoken: bool = False
) -> str:
    """One-line redirect for a question this chapter can't answer — no menu, no echo of the question.

    Unrelated questions are not answered: the student is told where the topic lives
    (when another chapter of this book owns it) and brought back to the lesson.
    """
    current = assessment.current_chapter_label
    focus = _chapter_focus_hint(current) or current
    bold = (lambda s: s) if spoken else (lambda s: f"**{s}**")

    if assessment.other_chapter_label:
        other = assessment.other_chapter_label
        return (
            f"That's covered in {bold(other)}, not in {bold(current)}. "
            f"You can open that chapter in AI Tutor to learn it. "
            f"For now, let's get back to {bold(focus)}."
        )
    return (
        "That's not in this book, so I'll leave it for now. "
        f"Let's get back to {bold(focus)}. Ask me anything about it!"
    )


def build_stay_in_chapter_message(current_chapter_label: str) -> str:
    return (
        f"Sure — let's stay with **{current_chapter_label}**.\n\n"
        f"Ask me any question about the topics covered in this chapter, "
        f"and I'll answer using the textbook first."
    )


def build_switch_chapter_message(
    *,
    other_chapter_label: str | None,
    current_chapter_label: str,
) -> str:
    if other_chapter_label:
        return (
            f"To learn about that topic from the textbook, open **Learning Studio**, "
            f"select **{other_chapter_label}**, and start a new session.\n\n"
            f"When you're ready, you can return to **{current_chapter_label}** anytime."
        )
    return (
        "Open **Learning Studio**, select the chapter that covers this topic, "
        "and start a new session there.\n\n"
        f"You can return to **{current_chapter_label}** whenever you like."
    )


def build_partial_coverage_guidance(
    assessment: ChapterCoverageAssessment, *, spoken: bool = False
) -> str:
    extra = ""
    if assessment.other_chapter_label:
        extra = (
            f" Additional details on **{assessment.topic_label}** appear in "
            f"**{assessment.other_chapter_label}**."
        )
    if spoken:
        return (
            "CHAPTER COVERAGE: PARTIAL. "
            "Answer first with what the chapter context supports. "
            "If the student's question is about something the chapter does not cover "
            "(for example a modern event while the chapter is about an earlier period), you must "
            "still answer that part: one or two short sentences of accurate general knowledge that start "
            "with 'This isn't in your chapter, but', then link it back to the chapter in one line. "
            "Do not just say the chapter doesn't cover it. "
            "Never invent chapter facts, page numbers or figure names."
            + extra.replace("**", "")
        )
    return (
        "CHAPTER COVERAGE ASSESSMENT: PARTIAL\n"
        f"The question is only partially covered by **{assessment.current_chapter_label}**.\n"
        "- First answer the portion supported by the chapter context below.\n"
        f"- Then briefly cover any missing related piece with "
        f"\"Beyond this chapter...\" (keep it short and age-appropriate).{extra}\n"
        "- Do NOT invent textbook-only facts (page numbers, figure names).\n"
        "- Do NOT force an a/b/c menu. Optionally offer a deeper chapter switch at the end."
    )


def build_gap_check_guidance(chapter_label: str) -> str:
    label = (chapter_label or "this chapter").strip()
    return (
        "CHAPTER COVERAGE: GAP CHECK\n"
        f"The student is asking whether your previous answer missed topics from {label}.\n"
        "- Compare that previous answer with the CHAPTER TOPICS list in the context.\n"
        "- Teach only topics that answer did not already explain. "
        "One short heading and 1–2 sentences each, in list order.\n"
        "- If every listed topic is already in your previous answer, say you did not miss anything and stop.\n"
        "- Do not repeat topics you already taught.\n"
        "- Do not invent topics that are not on the list.\n"
        "- Do not offer a simulation, quiz, or menu."
    )


def build_current_lesson_guidance(chapter_label: str) -> str:
    focus = _chapter_focus_hint(chapter_label) or chapter_label
    return (
        "CHAPTER COVERAGE: CURRENT LESSON\n"
        f"The student is asking about the current lesson ({chapter_label}).\n"
        f"- Introduce and explain the main ideas of **{focus}** using the chapter text.\n"
        "- Do NOT treat 'lesson' or 'topic' as an uncovered keyword.\n"
        "- Do NOT show an a/b/c choice menu.\n"
        "- Answer warmly as a teacher explaining what this chapter covers."
    )


def build_general_explanation_guidance(topic_label: str, *, spoken: bool = False) -> str:
    if spoken:
        return (
            "The student asked for an explanation outside this chapter. "
            f"You may give a brief general explanation of '{(topic_label or 'this')[:80]}', "
            "Answer naturally — do not announce that it is beyond the textbook or chapter. "
            "Keep it short. Do not invent page numbers or figure names."
        )
    return (
        "CHAPTER COVERAGE: GENERAL EXPLANATION (beyond current chapter)\n"
        f"Give a clear general explanation of **{topic_label}** beyond the current chapter.\n"
        "- Begin with **Beyond this chapter...** or **Additional context...**\n"
        "- You may use accurate general educational knowledge.\n"
        "- Briefly remind them which chapter they are studying, then answer clearly.\n"
        "- Do NOT show an a/b/c choice menu."
    )


_NOT_A_STATEMENT_RE = re.compile(
    r"^\s*(?:who|whom|whose|what|which|when|where|why|how|is|are|was|were|do|does|did|can|could|will|"
    r"would|should|shall|may|tell|explain|give|show|teach|describe|define|list|name|ask|let'?s|please|"
    r"hi|hello|hey|thanks?|ok(?:ay)?|yes|no|i\s+(?:want|need|would|wanna|don'?t\s+(?:know|understand)))\b",
    re.I,
)


def is_student_statement(query: str) -> bool:
    """A declarative claim ("States and districts are exactly the same"), not a question or request."""
    q = (query or "").strip()
    return len(q.split()) >= 3 and "?" not in q and not _NOT_A_STATEMENT_RE.match(q)


def build_statement_guidance(chapter_label: str, *, spoken: bool = False) -> str:
    focus = _chapter_focus_hint(chapter_label) or chapter_label or "this chapter"
    return (
        "STUDENT STATEMENT: the student stated something as a fact. If it is false, correct it kindly in one "
        "line with the right fact and one short reason (accurate school-level general knowledge is fine here), "
        f"then link back to {focus} in one line. If it is true, confirm it briefly. Never refuse, never say it "
        "is not in the book, never treat it as a quiz answer, and don't claim the chapter covers the fact "
        "unless the chapter context shows it."
        + (" At most three short spoken sentences." if spoken else "")
    )


def in_context_guidance(query: str, docs: list, *, spoken: bool = False) -> str:
    """One retrieved passage names every key word of the question: say so, or the model may still
    open with "This isn't in your chapter" — it did for "the history of square numbers" while the
    passage on varga and Baudhayana sat mid-page with no heading (live voice test 2026-12-21)."""
    terms = {t for t in content_substantive_terms(query) if t not in _GENERIC_QUESTION_WORDS}
    if len(terms) < 2 or not docs or _docs_with_all_terms(terms, docs) < 1:
        return ""
    words = ", ".join(sorted(terms))
    where = ""
    texts = [getattr(d, "page_content", "") or "" for d in docs[:10]]
    # The rarest key word ("history" among "square", "numbers") is where the answer is.
    rare = min(sorted(terms), key=lambda t: sum(len(_term_pattern(t).findall(x.lower())) for x in texts))
    for text in texts:
        if _term_hits_in_text(terms, text) == len(terms):
            # Point at the passage itself: told only "a passage mentions history", the model still
            # answered from the first page instead of the textbook's own history section.
            m = _term_pattern(rare).search(text.lower())
            idx = m.start() if m else 0
            snippet = " ".join(text[max(0, idx - 20): idx + 160].split())
            where = f' (around: "…{snippet}…")' if snippet else ""
            break
    return (
        f"CHAPTER CONTEXT COVERS THIS: a passage below mentions {words}{where}. Answer from that "
        "passage and the text right after it (it may run on without a heading). Use its facts, names "
        "and dates. Do not say this isn't in the chapter."
        + (" Keep it to a few short spoken sentences." if spoken else "")
    )


def build_bridge_guidance(
    topic_label: str, chapter_label: str, *, spoken: bool = False
) -> str:
    """Related but off-chapter question: clarify the chapter's meaning, short labeled answer, link back."""
    focus = _chapter_focus_hint(chapter_label) or chapter_label or "this chapter"
    topic = (topic_label or "this")[:80]
    if spoken:
        return (
            "CHAPTER COVERAGE: RELATED, NOT IN CHAPTER. "
            f"The student asked about '{topic}', which is close to the chapter '{focus}' but not covered in it. "
            "Reply in this order, in at most four short spoken sentences: "
            "(1) if the chapter uses a similar word in a different sense, say what the chapter means by it in one line; "
            "(2) one or two sentences of accurate general knowledge that start with 'This isn't in your chapter, but'; "
            "(3) one line linking back to what the chapter teaches. "
            "No menu, no page numbers, no figure names, and do not refuse."
        )
    return (
        "CHAPTER COVERAGE: RELATED, NOT IN CHAPTER\n"
        f"The student asked about **{topic}**, which is close to **{focus}** but not covered in it.\n"
        "- If the chapter uses a similar word in a different sense, say what the chapter means by it in one line.\n"
        "- Then give one or two sentences of accurate general knowledge starting with "
        "**This isn't in your chapter, but...**\n"
        "- End with one line linking back to what the chapter teaches.\n"
        "- Keep it short. Do NOT refuse, do NOT show a choice menu, do NOT invent page numbers or figure names."
    )


def build_session_followup_guidance(prior_topic: str) -> str:
    return (
        "SESSION FOLLOW-UP: continue the same topic "
        f"({(prior_topic or '')[:120]}). "
        "Use the chapter context as the source of facts. "
        "Do not add unsupported names, dates, or events, and never claim the chapter covers something "
        "the context doesn't show. If the chapter doesn't answer this but it is close to the chapter's "
        "subject, give one or two accurate sentences starting with \"This isn't in your chapter, but\", "
        "then link back to the chapter in one line."
    )


_IMAGE_REQUEST_WORDS = frozenset({
    "show", "see", "image", "images", "picture", "pictures", "figure", "figures", "fig",
    "diagram", "diagrams", "illustration", "illustrations", "photo", "photos", "display",
    "bring", "fetch", "open", "textbook", "book", "chapter", "with", "also", "one",
})


def _image_request_topic_terms(query: str) -> set[str]:
    """Topic words in an image request beyond the request itself ("political", "map")."""
    return {
        t for t in content_substantive_terms(query)
        if t not in _IMAGE_REQUEST_WORDS and t not in _GENERIC_QUESTION_WORDS
    }


def build_visual_follow_up_guidance() -> str:
    return (
        "CHAPTER VISUAL REQUEST\n"
        "The student asked for a textbook diagram or image for the topic you just discussed.\n"
        "- Answer briefly using the chapter; related figures are shown separately in the UI.\n"
        "- Say the textbook picture is shown, and explain the idea it illustrates. Do NOT repeat "
        "your previous answer.\n"
        "- You cannot see the picture: describe people, objects or labels in it only when the "
        "chapter text itself describes them. Never invent what it shows.\n"
        "- Do NOT treat 'image' or 'diagram' as an out-of-chapter topic.\n"
        "- Do NOT show an a/b/c choice menu."
    )


def is_image_follow_up_request(query: str) -> bool:
    return bool(_IMAGE_REQUEST_RE.search(query or ""))


_REFUSAL_ECHO_RE = re.compile(
    r"(?:doesn'?t|does\s+not|do\s+not|don't)\s+"
    r"(?:mention|teach|cover|include|deal\s+with|talk\s+about)|"
    r"not\s+(?:part\s+of|in)\s+this\s+(?:chapter|unit)|"
    r"this\s+(?:chapter|unit)\s+doesn'?t",
    re.I,
)


# Words naming a part of the book, not a topic: "Figure 2.7 is not in this chapter" must keep "Figure".
_BOOK_PART_WORDS = frozenset(
    {"figure", "figures", "image", "images", "diagram", "diagrams", "picture", "pictures",
     "photo", "photos", "table", "tables", "page", "pages", "chart", "graph", "activity",
     "exercise", "example", "section", "check", "show"}
)


def scrub_wrong_premise_echo(
    answer: str,
    query: str,
    *,
    docs: list | None = None,
    chapter_names: list[str] | None = None,
) -> str:
    """When refusing an off-chapter claim, drop query-only terms the student planted.

    Only the refusal sentences are touched: the rest of the answer (a "Beyond this
    chapter" explanation, a correction, the real chapter content) keeps its terms.
    """
    text = answer or ""
    if not text or not _REFUSAL_ECHO_RE.search(text):
        return text
    if _GENERAL_EXPLANATION_RE.search(text):
        return text
    vocab = _chapter_vocabulary(docs or [], chapter_names)
    planted = [
        t
        for t in substantive_query_terms(query)
        if len(t) >= 4
        and t not in vocab
        and t not in _TOPIC_STOPWORDS
        and t not in _META_TUTORING_WORDS
        and t not in _MISHEARD_SKIP_TERMS
        and t not in _BOOK_PART_WORDS
    ]
    if not planted:
        return text

    def _scrub(sentence: str) -> str:
        if not _REFUSAL_ECHO_RE.search(sentence):
            return sentence
        for term in sorted(planted, key=len, reverse=True):
            sentence = re.sub(rf"\b{re.escape(term)}\b", "that topic", sentence, flags=re.I)
        sentence = re.sub(r"(?:that topic\s*){2,}", "that topic ", sentence, flags=re.I)
        return re.sub(r"^(\W*)that topic", r"\1That topic", sentence)

    return "".join(_scrub(s) for s in _SENTENCE_SPLIT_RE.split(text)).strip()


_GENERAL_EXPLANATION_RE = re.compile(r"\b(?:beyond this chapter|additional context)\b", re.I)
# Keeps the delimiter attached so joining the pieces restores the original text.
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?\n])(?=\s)")


def prior_user_question(conversation_history: list[dict] | None) -> str | None:
    """Most recent real question before an image-only follow-up."""
    if not conversation_history:
        return None
    for turn in reversed(conversation_history):
        if (turn.get("role") or "").lower() != "user":
            continue
        content = (turn.get("content") or "").strip()
        if content and not is_image_follow_up_request(content):
            return content
    return None


def build_related_math_solve_guidance(chapter_label: str) -> str:
    """Student brought a practice problem that uses this chapter's concepts."""
    return (
        "CHAPTER COVERAGE: RELATED MATH PRACTICE (concept match, not a textbook copy)\n"
        f"The student asked to solve a mathematics problem related to **{chapter_label}**.\n"
        "- Answer the student's exact question first (same numbers/conditions — do not change them).\n"
        "- Explain briefly how the answer was obtained; show step-by-step math when appropriate.\n"
        "- SOLVE even if these exact numbers/wording are not in the textbook.\n"
        "- Use the chapter's concepts, definitions, and methods from the context when available.\n"
        "- You may apply standard mathematics for this grade to finish the calculation.\n"
        "- STOP after the answer and explanation only if a follow-up does not fit; otherwise end with ONE short "
        "follow-up question to check understanding. Do NOT lead with a different problem instead of answering.\n"
        "- Optionally note briefly that this is practice using the chapter idea, not a printed exercise.\n"
        "- Do NOT refuse, do NOT say the problem is missing from the book, and do NOT show an a/b/c menu."
    )


def _is_mathematics_subject(subject_name: str) -> bool:
    return bool(_MATH_SUBJECT_RE.search(subject_name or ""))


def chapter_concept_terms(chapter_names: list[str] | None) -> set[str]:
    """Content words from chapter titles (e.g. square, cube from 'A Square and A Cube')."""
    terms: set[str] = set()
    for name in chapter_names or []:
        focus = _chapter_focus_hint(name or "")
        terms |= substantive_query_terms(focus)
        terms |= substantive_query_terms(name or "")
    terms.discard("chapter")
    return terms


_MISHEARD_TERM_MIN_LEN = 4
# Only applied to non-English / ASR-exception tokens (known words never enter this path).
_MISHEARD_MATCH_CUTOFF = 0.6
_MISHEARD_SHORT_CUTOFF = 0.86
# Voice: a spoken "did you mean X?" costs the student a whole turn, so only near-certain
# sound-alikes qualify (muggles→mughals 0.71 passes; postgrease→stress 0.62 does not).
_MISHEARD_SPOKEN_CUTOFF = 0.7
_MISHEARD_SKIP_TERMS = frozenset({
    "name", "your", "mine", "same", "some", "come", "have", "will",
    "just", "like", "said", "know", "want", "need", "make", "they",
    "them", "then", "than", "also", "only", "into", "over", "more",
    "most", "such", "very", "been", "were", "this", "that", "with",
    "from", "when", "what", "which",
})
# Rare dict words that still look like ASR of curriculum terms (Harry Potter → Mughals).
_MISHEARD_DICT_EXCEPTIONS = frozenset({"muggles", "muggle"})
_ENGLISH_WORD_PATHS = (
    "/usr/share/dict/words",
    "/usr/dict/words",
    "/usr/share/dict/american-english",
    "/usr/share/dict/british-english",
)
_IDENTITY_QUERY_RE = re.compile(
    r"\b(?:"
    r"what(?:'s| is)\s+(?:your|my)\s+name|"
    r"who are you|what are you(?: called)?|"
    r"who\s+(?:built|created|made|developed|designed)\s+you|"
    r"who\s+(?:is|are)\s+your\s+(?:creator|maker|builder|developer)|"
    r"which\s+company\s+(?:built|created|made)\s+you"
    r")\b",
    re.I,
)
# "I am Seyun, D-E-L-H-I" / "my name is …" — self-intro, not a curriculum topic.
_PERSONAL_INTRO_RE = re.compile(
    r"^(?:(?:hi|hello|hey)[,!]?\s+)?"
    r"(?:i(?:'m|\s+am)|my\s+name\s+is|this\s+is)\s+"
    r".{1,80}$",
    re.I,
)
_MISHEARD_MARKER = "did you mean"
_MISHEARD_CONFIRM_RE = re.compile(r"did you mean\s+\*\*(.+?)\*\*\?", re.I)
_MISHEARD_YES_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|correct|right|that'?s\s+(?:right|it|correct)|exactly)\b", re.I
)
_MISHEARD_NO_RE = re.compile(r"^(?:no|nope|nah|not\s+(?:really|quite))\b", re.I)


def _chapter_vocabulary(docs: list, chapter_names: list[str] | None) -> set[str]:
    """Real terms this chapter actually uses — retrieval is chapter-scoped, so even
    a weak/no-match query still returns passages from within the right chapter."""
    vocab: set[str] = set()
    for doc in (docs or [])[:10]:
        text = getattr(doc, "page_content", "") or ""
        vocab |= substantive_query_terms(text)
    vocab |= chapter_concept_terms(chapter_names)
    return {t for t in vocab if len(t) >= _MISHEARD_TERM_MIN_LEN}


@lru_cache(maxsize=1)
def _english_word_set() -> frozenset[str]:
    """System word list so real English isn't treated as ASR garble.
    Empty set if no dict file (fail open → morphology + cutoff still apply)."""
    for path in _ENGLISH_WORD_PATHS:
        try:
            with open(path, encoding="utf-8", errors="ignore") as f:
                return frozenset(line.strip().lower() for line in f if line.strip())
        except OSError:
            continue
    return frozenset()


def _is_known_english_word(term: str) -> bool:
    t = (term or "").lower()
    if not t or t in _MISHEARD_DICT_EXCEPTIONS:
        return False
    words = _english_word_set()
    if not words:
        return False
    if t in words:
        return True
    # macOS /usr/share/dict/words has no plurals: "words" read as ASR garble and
    # became "did you mean Workers?". Accept regular plurals of listed words.
    if t.endswith("ies") and t[:-3] + "y" in words:
        return True
    if t.endswith("es") and t[:-2] in words:
        return True
    return t.endswith("s") and not t.endswith("ss") and t[:-1] in words


def _morphological_variant(a: str, b: str) -> bool:
    """True when a/b look like the same lemma (story/stories, cube/cubed)."""
    x, y = (a or "").lower(), (b or "").lower()
    if not x or not y or x == y:
        return True
    shorter, longer = (x, y) if len(x) <= len(y) else (y, x)
    if longer.startswith(shorter) and len(longer) - len(shorter) <= 3:
        return True
    if shorter.endswith("y") and longer == shorter[:-1] + "ies":
        return True
    if longer.endswith("y") and shorter == longer[:-1] + "ies":
        return True
    for suf in ("ing", "tion", "sion", "ness", "ment", "ed", "es", "ly", "er", "est", "s"):
        if longer.endswith(suf) and longer[: -len(suf)] == shorter and len(shorter) >= 4:
            return True
    return False


def misheard_term_guess(
    query: str,
    *,
    docs: list,
    chapter_names: list[str] | None,
    spoken: bool = False,
    student_text: str | None = None,
) -> str | None:
    """Best-effort ASR mishearing check: does an unrecognized word in the query
    sound close to a real term from this chapter ('muggles' -> 'mughals')?
    Only garbled/typo tokens qualify — real English (story, useful, cubed) must
    never trigger 'did you mean …?'.
    ponytail: edit-distance via difflib, not true phonetics — good enough for
    ASR-style near-misses; swap for a soundex/metaphone lib if false negatives
    on longer terms show up in practice."""
    q = (query or "").strip()
    if not q or len(q.split()) < 2:
        return None
    # No word list means every ordinary word ("poetry", "grades") looks garbled and
    # gets fuzzy-matched to a chapter term ("Tapestry"). Fail closed instead.
    if not _english_word_set():
        return None
    q_terms = [
        t
        for t in substantive_query_terms(query)
        if len(t) >= _MISHEARD_TERM_MIN_LEN and t not in _MISHEARD_SKIP_TERMS
    ]
    # Only the student's own words can be misheard — never text the pipeline added
    # ("1+2+3=? (explain in simpler words)" asked "did you mean Workers?").
    if student_text is not None:
        own = substantive_query_terms(student_text)
        q_terms = [t for t in q_terms if t in own]
    if not q_terms:
        return None
    vocab = _chapter_vocabulary(docs, chapter_names) - set(q_terms) - _MISHEARD_SKIP_TERMS
    if not vocab:
        return None
    for term in q_terms:
        # Known English words are not ASR errors (story→Stories, useful→Careful).
        if _is_known_english_word(term):
            continue
        cutoff = _MISHEARD_SHORT_CUTOFF if len(term) <= 4 else _MISHEARD_MATCH_CUTOFF
        if spoken:
            cutoff = max(cutoff, _MISHEARD_SPOKEN_CUTOFF)
        match = difflib.get_close_matches(term, vocab, n=1, cutoff=cutoff)
        if match and not _morphological_variant(term, match[0]):
            return match[0]
    return None


def build_misheard_confirmation_message(candidate_term: str) -> str:
    return f"I think I may have misheard — did you mean **{candidate_term.title()}**?"


def is_misheard_confirmation_prompt(text: str) -> bool:
    return _MISHEARD_MARKER in (text or "").lower()


def misheard_candidate_from_prompt(text: str) -> str | None:
    m = _MISHEARD_CONFIRM_RE.search(text or "")
    return m.group(1).strip() if m else None


def is_misheard_confirmation_reply(query: str, conversation_history: list[dict] | None) -> bool:
    """'yes' / 'no' to our 'did you mean X?' — must reach chapter awareness, not the ack path."""
    q = (query or "").strip()
    if not (_MISHEARD_YES_RE.match(q) or _MISHEARD_NO_RE.match(q)):
        return False
    for turn in reversed(conversation_history or []):
        if (turn.get("role") or "").lower() == "assistant":
            return bool(misheard_candidate_from_prompt(turn.get("content") or ""))
    return False


def looks_like_math_problem(query: str) -> bool:
    return bool(_MATH_PROBLEM_RE.search(query or ""))


def is_concept_related_math_problem(
    query: str,
    *,
    subject_name: str,
    chapter_names: list[str] | None,
    docs: list | None = None,
) -> bool:
    """True when a math solve/practice prompt uses this chapter's concept words."""
    if not _is_mathematics_subject(subject_name):
        return False
    if not looks_like_math_problem(query):
        return False
    concepts = chapter_concept_terms(chapter_names)
    if not concepts:
        return False
    q_lower = (query or "").lower()
    q_terms = substantive_query_terms(query)
    if q_terms & concepts:
        return True
    if any(c in q_lower for c in concepts):
        return True
    # Soft: retrieved chapter text shares a concept word with the problem
    if docs:
        for doc in docs[:8]:
            text = (getattr(doc, "page_content", "") or "").lower()
            if any(c in text for c in concepts) and (
                looks_like_math_problem(query) and _max_term_hits(q_terms, [doc]) > 0
            ):
                return True
    return False


_CHOICE_LETTER_RE = re.compile(
    r"(?:^|[\s,;])(?:i(?:'ll| will)?\s+)?"
    r"(?:go with|choose|pick|take|select|want|prefer|option|letter)\s*"
    r"(?:option\s*)?['\"]?\s*([abc])\b",
    re.I,
)


def _extract_awareness_choice_letter(query: str) -> str | None:
    """Return a/b/c when the student is picking from a chapter-awareness menu."""
    q = (query or "").strip()
    if not q:
        return None
    if _STAY_CHOICE_RE.match(q):
        return "a"
    if _SWITCH_CHOICE_RE.match(q):
        return "b"
    if _GENERAL_CHOICE_RE.match(q):
        return "c"
    m = _CHOICE_LETTER_RE.search(q)
    if m:
        return m.group(1).lower()
    if re.fullmatch(r"[abc]", q, re.I):
        return q.lower()
    return None


def detect_chapter_scope_choice(
    query: str,
    conversation_history: list[dict] | None,
) -> ChapterScopeChoice | None:
    """Parse a/b/c (or phrases) after a chapter-awareness prompt."""
    q = (query or "").strip()
    if not q or not conversation_history:
        return None
    last_asst = ""
    for turn in reversed(conversation_history):
        if (turn.get("role") or "").lower() == "assistant":
            last_asst = (turn.get("content") or "").strip()
            break
    if not is_chapter_awareness_prompt(last_asst):
        return None
    letter = _extract_awareness_choice_letter(q)
    if letter == "a":
        return ChapterScopeChoice.STAY
    if letter == "b":
        return ChapterScopeChoice.SWITCH
    if letter == "c":
        return ChapterScopeChoice.GENERAL
    return None


def original_question_before_awareness(
    conversation_history: list[dict] | None,
) -> str | None:
    """User question that triggered the chapter-awareness prompt."""
    if not conversation_history:
        return None
    seen_awareness = False
    for turn in reversed(conversation_history):
        role = (turn.get("role") or "").lower()
        content = (turn.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant" and is_chapter_awareness_prompt(content):
            seen_awareness = True
            continue
        if seen_awareness and role == "user":
            return content
    return None


def other_chapter_from_awareness_prompt(text: str) -> str | None:
    m = re.search(r"Switch to (.+?) — open (?:Learning Studio|AI Tutor)", text or "", re.I)
    if m:
        label = m.group(1).strip()
        if label.lower().startswith("the right chapter"):
            return None
        return label
    return None


def chapter_scope_mismatch_message(
    query: str,
    chapter_names: list[str] | None,
) -> str | None:
    """Redirect when the query explicitly names a chapter outside the selection."""
    names = [n.strip() for n in (chapter_names or []) if n and str(n).strip()]
    if not names:
        return None

    mentioned = extract_mentioned_chapter_numbers(query)
    if not mentioned:
        return None

    selected_nums = selected_chapter_numbers(names)
    if not selected_nums:
        return None

    out_of_scope = mentioned - selected_nums
    if not out_of_scope:
        return None

    current_label = _format_chapter_list(names)
    wrong_labels = [f"Chapter {n}" for n in sorted(out_of_scope)]
    wrong_label = wrong_labels[0] if len(wrong_labels) == 1 else ", ".join(wrong_labels)
    topic_nums = " ".join(f"chapter {n}" for n in sorted(out_of_scope))
    assessment = ChapterCoverageAssessment(
        level=ChapterCoverageLevel.NONE,
        topic_label=topic_nums,
        current_chapter_label=current_label,
        other_chapter_label=wrong_label,
    )
    return build_chapter_awareness_message(assessment)


def _should_skip_topic_scope_check(
    query: str,
    conversation_history: list[dict] | None = None,
) -> bool:
    q = (query or "").strip()
    if not q:
        return True
    if _CHAPTER_META_QUERY_RE.search(q):
        return True
    if _IDENTITY_QUERY_RE.search(q):
        return True
    if _PERSONAL_INTRO_RE.match(q):
        return True
    if is_current_lesson_query(q):
        return True
    if _PEDAGOGICAL_INTENT_RE.search(q):
        return True
    if is_image_follow_up_request(q):
        return True
    if len(q.split()) <= 2 and _SKIP_TOPIC_SCOPE_RE.match(q):
        return True
    if _RECALL_QUERY_RE.search(q):
        return True
    from app.services.chat_service.turn_rules import (
        asks_for_short_answers,
        is_complaint,
        is_student_posed_question,
    )

    # Talk about the conversation itself ("stop giving long answers", "you're confusing me"),
    # or the student's own MCQ — never a topic to scope-check.
    if asks_for_short_answers(q) or is_complaint(q) or is_student_posed_question(q):
        return True
    # "I don't understand why India needed state reorganization, explain it" names a topic of its
    # own — the follow-up phrasing must not wave it past the scope check.
    if _names_new_topic(q, conversation_history):
        return False
    if _DEEPEN_FOLLOWUP_RE.search(q):
        return True
    if conversation_history and is_session_continuation_follow_up(q, conversation_history):
        return True
    return bool(_SKIP_TOPIC_SCOPE_RE.match(q))


_RECALL_QUERY_RE = re.compile(
    r"\b(?:what\s+(?:were|was|did|have)\s+(?:we|you|i)\s+(?:discuss|talk|cover|learn|said|say|ask)\w*"
    r"|our\s+(?:discussion|conversation|chat)|so\s+far|just\s+now|you\s+(?:just\s+)?(?:said|told|mentioned)"
    r"|(?:the\s+)?(?:previous|last|earlier|second|first|third)\s+(?:point|topic|answer|example|question))\b",
    re.I,
)


def _names_new_topic(query: str, conversation_history: list[dict] | None) -> bool:
    """Two or more content words that the recent conversation hasn't mentioned."""
    terms = content_substantive_terms(query)
    if len(terms) < 2:
        return False
    recent = " ".join(
        (t.get("content") or "") for t in (conversation_history or [])[-4:]
    ).lower()
    return sum(1 for t in terms if not _term_pattern(t).search(recent)) >= 2


def is_explicit_chapter_switch_request(query: str) -> bool:
    """True only when the student clearly asks to change/open another chapter."""
    return bool(_EXPLICIT_CHAPTER_SWITCH_RE.search((query or "").strip()))


def is_session_continuation_follow_up(
    query: str,
    conversation_history: list[dict] | None,
) -> bool:
    """
    True when the student is continuing the current lesson (not starting a new topic).
    Length does not matter — a long follow-up can still be a continuation.
    """
    q = (query or "").strip()
    if not q or not conversation_history:
        if is_current_lesson_query(q):
            return True
        return False
    if is_explicit_chapter_switch_request(q):
        return False
    if _CHAPTER_META_QUERY_RE.search(q):
        return True
    if is_current_lesson_query(q):
        return True
    if _PEDAGOGICAL_INTENT_RE.search(q):
        return True
    if is_image_follow_up_request(q):
        return True
    if _DEEPEN_FOLLOWUP_RE.search(q):
        return True
    if _SESSION_CONTINUATION_RE.search(q):
        return True
    if is_related_chapter_follow_up(q, conversation_history):
        return True
    # Known short continues only — never "any ≤4 words" (STT noise ≠ prior topic).
    if _SHORT_SESSION_CONTINUE_RE.match(q) and _recent_assistant_terms(conversation_history):
        return True
    return False


def _recent_assistant_terms(conversation_history: list[dict] | None) -> set[str]:
    if not conversation_history:
        return set()
    for turn in reversed(conversation_history):
        if (turn.get("role") or "").lower() != "assistant":
            continue
        content = (turn.get("content") or "").strip()
        if not content or is_chapter_awareness_prompt(content):
            continue
        return substantive_query_terms(content)
    return set()


def is_related_chapter_follow_up(
    query: str,
    conversation_history: list[dict] | None,
    *,
    min_overlap: int = 1,
) -> bool:
    """True when the new question continues a topic the tutor just taught."""
    q = (query or "").strip()
    if not conversation_history:
        return False
    prev = _recent_assistant_terms(conversation_history)
    if not prev:
        return False
    q_terms = substantive_query_terms(q)
    if not q_terms:
        # Stopword-only shorts: treat as follow-up only for known continue tokens
        # ("why?", "how?", "yes") — not STT noise ("is", "same").
        return bool(
            _SHORT_SESSION_CONTINUE_RE.match(q) or _SESSION_CONTINUATION_RE.search(q)
        )
    return len(q_terms & prev) >= min_overlap


def _terms_match_chapter_titles(terms: set[str], chapter_names: list[str] | None) -> bool:
    """True when every query term appears in the selected chapter title(s)."""
    if not terms or not chapter_names:
        return False
    title_parts: list[str] = []
    for name in chapter_names:
        label = (name or "").strip()
        if label:
            title_parts.append(label.lower())
            title_parts.append(_chapter_focus_hint(label).lower())
    title_text = " ".join(title_parts)
    return bool(title_text) and all(term in title_text for term in terms)


def _term_stem(term: str) -> str:
    """Plural query words match singular textbook words ("mughals" -> "mughal")."""
    t = term
    if len(t) > 4 and t.endswith("ies"):
        return t[:-3] + "y"
    if len(t) > 4 and t.endswith("es") and t[-3] in "sxz":
        return t[:-2]
    if len(t) > 4 and t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


_GENERIC_QUESTION_WORDS = frozenset({
    "important", "importance", "matter", "matters", "mean", "means", "meant", "happen",
    "happens", "happened", "thing", "things", "one", "easy", "simple", "simply", "words",
    "word", "really", "actually", "like", "kind", "way", "ways", "keep", "lol", "pls",
    "plz", "anyway", "even", "called", "call", "different", "difference", "same",
    "show", "know", "good", "bad", "first", "next", "last", "slowly", "quick", "quickly",
    # pronouns / chat filler that survive the stopword list
    "they", "them", "their", "theirs", "we", "our", "ours", "you", "your", "yours", "he",
    "she", "his", "her", "him", "its", "there", "then", "also", "just", "okay", "yeah",
    "wait", "hey", "hmm", "please", "thanks",
})


def _any_term_in_chapter_titles(terms: set[str], chapter_names: list[str] | None) -> bool:
    """True when a (non-generic) query term is the selected chapter's own title topic."""
    if not terms or not chapter_names:
        return False
    title = " ".join(_chapter_focus_hint(n or "").lower() for n in chapter_names)
    return any(len(t) >= 4 and _term_pattern(t).search(title) for t in terms)


def _terms_in_chapter_captions(terms: set[str], chapter_ids: list[str] | None) -> bool:
    """True when every term appears in this chapter's figure captions (DB, no vector search)."""
    if not terms or not chapter_ids:
        return False
    try:
        from app.services.image_service.textbook_image_retrieval import chapter_caption_text

        text = chapter_caption_text(chapter_ids)
    except Exception as exc:
        logger.debug("caption scope check unavailable: %s", exc)
        return False
    return bool(text) and _term_hits_in_text(terms, text) == len(terms)


def _non_title_terms_in_docs(
    terms: set[str], chapter_names: list[str] | None, docs: list
) -> bool:
    title = " ".join(_chapter_focus_hint(n or "").lower() for n in (chapter_names or []))
    rest = {t for t in terms if not _term_pattern(t).search(title)}
    # "how do cube numbers work" in A Square and a Cube: "numbers" is in the text, "work" is
    # just phrasing — at least half of the non-title words must be in the chapter.
    return not rest or _max_term_hits(rest, docs) >= -(-len(rest) // 2)


@lru_cache(maxsize=4096)
def _term_pattern(term: str) -> re.Pattern[str]:
    # Whole word plus common inflections ("desert" -> "deserts"), so "who" never matches "whole".
    stem = _term_stem(term)
    alts = re.escape(term) if stem == term else f"(?:{re.escape(term)}|{re.escape(stem)})"
    return re.compile(rf"\b{alts}(?:s|es|ed|d|ing|al|n|ns)?\b")


# Typo tolerance ("squre" -> "square", "fotosyntesis" -> "photosynthesis"): only for
# longer tokens that aren't real English words, so "cube" never fuzzy-matches "tube".
_FUZZY_TERM_MIN_LEN = 5
_FUZZY_TERM_CUTOFF = 0.8


def _fuzzy_term_in_words(term: str, words: set[str]) -> bool:
    if len(term) < _FUZZY_TERM_MIN_LEN or _is_known_english_word(term):
        return False
    cands = [w for w in words if abs(len(w) - len(term)) <= 2]
    return bool(difflib.get_close_matches(term, cands, n=1, cutoff=_FUZZY_TERM_CUTOFF))


def _term_hits_in_text(terms: set[str], text: str) -> int:
    if not terms:
        return 0
    lowered = (text or "").lower()
    hits = 0
    words: set[str] | None = None
    for term in terms:
        if _term_pattern(term).search(lowered):
            hits += 1
            continue
        if words is None:
            words = set(re.findall(r"[a-z]{4,}", lowered))
        if _fuzzy_term_in_words(term, words):
            hits += 1
    return hits


def _docs_with_all_terms(terms: set[str], docs: list) -> int:
    if not terms or not docs:
        return 0
    count = 0
    for doc in docs[:10]:
        if _term_hits_in_text(terms, getattr(doc, "page_content", "") or "") == len(terms):
            count += 1
    return count


def _max_term_hits(terms: set[str], docs: list) -> int:
    if not terms or not docs:
        return 0
    # Look past the top-10 ranked passages: a chapter that names the topic further down
    # (the Mughals in a Sultanate-heavy chapter) must not be called "not in your chapter".
    return max(
        _term_hits_in_text(terms, getattr(doc, "page_content", "") or "")
        for doc in docs[:_TERM_SCAN_DOCS]
    )


_TERM_SCAN_DOCS = int(os.environ.get("CHAPTER_SCOPE_TERM_SCAN_DOCS", "40"))


def _upload_id_from_doc(doc) -> str:
    meta = getattr(doc, "metadata", None) or {}
    return str(meta.get("textbook_upload_id") or "")


@lru_cache(maxsize=64)
def _subject_upload_labels(board: str, class_level: str, subject_name: str) -> dict[str, str]:
    """Map textbook upload IDs to human chapter labels for a subject."""
    try:
        from sqlalchemy import select

        from app.core.database import SessionLocal
        from app.modules.catalog.models import BoardEnum, ClassEnum, ProcessingStatusEnum, TextbookUpload

        board_enum = BoardEnum(board)
        class_enum = ClassEnum(class_level)
    except ValueError:
        return {}

    try:
        with SessionLocal() as db:
            rows = list(
                db.scalars(
                    select(TextbookUpload)
                    .where(
                        TextbookUpload.board == board_enum,
                        TextbookUpload.class_level == class_enum,
                        TextbookUpload.subject_name == subject_name,
                        TextbookUpload.embedding_status == ProcessingStatusEnum.EMBEDDED,
                    )
                    .order_by(TextbookUpload.chapter)
                )
            )
    except Exception as exc:
        logger.warning("Failed to load subject uploads for topic scope: %s", exc)
        return {}

    labels: dict[str, str] = {}
    for row in rows:
        label = (row.chapter or "").strip() or row.file_name
        labels[str(row.id)] = label
    return labels


def _same_book_only(per_upload: dict[str, list], selected_set: set[str]) -> dict[str, list]:
    """Drop chapters from other publishers' books than the selected chapters' book."""
    ids = [int(u) for u in (*per_upload, *selected_set) if str(u).isdigit()]
    if not per_upload or not ids:
        return per_upload
    try:
        from app.core.database import SessionLocal
        from app.modules.catalog.publisher_books import publisher_book_of

        with SessionLocal() as db:
            book_of = publisher_book_of(db, ids)
    except Exception as exc:
        logger.warning("Publisher book lookup failed; not filtering other-chapter hint: %s", exc)
        return per_upload
    selected_books = {book_of.get(int(s)) for s in selected_set if str(s).isdigit()}
    return {
        uid: docs
        for uid, docs in per_upload.items()
        if str(uid).isdigit() and book_of.get(int(uid)) in selected_books
    }


def _best_other_chapter(
    terms: set[str],
    *,
    collection_name: str,
    query: str,
    selected_set: set[str],
) -> tuple[str, int, int]:
    if not terms:
        return "", 0, 0
    from app.services.vector_service import retrieve_from_collection

    cross_docs = retrieve_from_collection(
        query,
        collection_name=collection_name,
        chapter_ids=None,
        k=15,
    )
    per_upload: dict[str, list] = {}
    for doc in cross_docs:
        uid = _upload_id_from_doc(doc)
        if not uid or uid in selected_set:
            continue
        per_upload.setdefault(uid, []).append(doc)
    per_upload = _same_book_only(per_upload, selected_set)

    best_id = ""
    best_hits = 0
    best_coverage = 0
    for uid, upload_docs in per_upload.items():
        hits = _max_term_hits(terms, upload_docs)
        coverage = _docs_with_all_terms(terms, upload_docs)
        if hits > best_hits or (hits == best_hits and coverage > best_coverage):
            best_hits = hits
            best_coverage = coverage
            best_id = uid
    return best_id, best_hits, best_coverage


def assess_chapter_coverage(
    query: str,
    *,
    docs: list,
    collection_name: str,
    chapter_ids: list[str] | None,
    chapter_names: list[str] | None,
    board: str,
    class_level: str,
    subject_name: str,
) -> ChapterCoverageAssessment:
    """
  Assess whether the selected chapter fully, partially, or does not cover the question.
    """
    current_label = _current_chapter_label(chapter_names)
    terms = content_substantive_terms(query)
    # Student-facing label: keep the original phrase order. `terms` (used below
    # for scope matching) is an unordered set — joining it alphabetically turned
    # this into word salad when read back to the student ("is not covered in...").
    topic_label = (query or "").strip()[:80]

    if not chapter_ids:
        return ChapterCoverageAssessment(
            level=ChapterCoverageLevel.FULL,
            topic_label=topic_label,
            current_chapter_label=current_label,
        )
    if _should_skip_topic_scope_check(query):
        return ChapterCoverageAssessment(
            level=ChapterCoverageLevel.FULL,
            topic_label=topic_label,
            current_chapter_label=current_label,
        )
    if not terms:
        return ChapterCoverageAssessment(
            level=ChapterCoverageLevel.FULL,
            topic_label=topic_label or "your question",
            current_chapter_label=current_label,
        )
    if _terms_match_chapter_titles(terms, chapter_names):
        return ChapterCoverageAssessment(
            level=ChapterCoverageLevel.FULL,
            topic_label=topic_label,
            current_chapter_label=current_label,
        )
    # "why are the marathas important?" — question filler ("important", "matter") isn't a
    # topic; requiring it made another chapter that happens to use the word "own" the question.
    core_terms = {t for t in terms if t not in _GENERIC_QUESTION_WORDS}
    if core_terms:
        terms = core_terms
    # The chapter's own title topic ("Marathas" in "The Rise of the Marathas") is in scope
    # when every other topic word is in the chapter text too ("shivaji"). Math practice keeps
    # its own path below so it still gets the solve-it guidance.
    if (
        _any_term_in_chapter_titles(terms, chapter_names)
        and not looks_like_math_problem(query)
        and _non_title_terms_in_docs(terms, chapter_names, docs)
    ):
        return ChapterCoverageAssessment(
            level=ChapterCoverageLevel.FULL,
            topic_label=topic_label,
            current_chapter_label=current_label,
        )

    selected_hits = _max_term_hits(terms, docs)
    selected_coverage = _docs_with_all_terms(terms, docs)
    required_hits = max(1, len(terms))
    selected_set = {str(cid) for cid in chapter_ids}

    # Every term is already in one of this chapter's passages. Hits count distinct terms,
    # so no other chapter can score higher — the cross-chapter search can't change FULL.
    if selected_hits >= required_hits and selected_coverage >= 1:
        return ChapterCoverageAssessment(
            level=ChapterCoverageLevel.FULL,
            topic_label=topic_label,
            current_chapter_label=current_label,
            selected_hits=selected_hits,
            required_hits=required_hits,
            selected_coverage=selected_coverage,
        )

    other_id, other_hits, _other_coverage = _best_other_chapter(
        terms,
        collection_name=collection_name,
        query=query,
        selected_set=selected_set,
    )
    # Name another chapter only when it matches every term — one shared common word
    # sent "Who invented the telephone?" to an unrelated civics chapter.
    if other_hits < required_hits:
        other_id = ""
    labels = _subject_upload_labels(board, class_level, subject_name)
    other_label = labels.get(other_id) if other_id else None

    base = ChapterCoverageAssessment(
        level=ChapterCoverageLevel.FULL,
        topic_label=topic_label,
        current_chapter_label=current_label,
        other_chapter_label=other_label,
        other_chapter_id=other_id or None,
        selected_hits=selected_hits,
        required_hits=required_hits,
        selected_coverage=selected_coverage,
    )

    # Another chapter clearly owns the topic
    if other_id and other_hits >= required_hits and other_hits > selected_hits:
        base.level = ChapterCoverageLevel.NONE
        return base

    # Weak or no match in selected chapter
    if selected_hits == 0:
        # Retrieval can miss a topic the chapter plainly has — "Fig. 2.16 The Mughals and the
        # rise of regional powers". Figure captions are the chapter's own words, so they count.
        if not (other_id and other_hits > 0) and _terms_in_chapter_captions(terms, chapter_ids):
            base.level = ChapterCoverageLevel.FULL
            return base
        base.level = ChapterCoverageLevel.NONE
        return base

    if selected_hits < required_hits:
        base.level = ChapterCoverageLevel.PARTIAL
        return base

    base.level = ChapterCoverageLevel.FULL
    return base


def topic_chapter_mismatch_message(
    query: str,
    *,
    docs: list,
    collection_name: str,
    chapter_ids: list[str] | None,
    chapter_names: list[str] | None,
    board: str,
    class_level: str,
    subject_name: str,
) -> str | None:
    """Legacy entry point — returns awareness message when coverage is NONE."""
    assessment = assess_chapter_coverage(
        query,
        docs=docs,
        collection_name=collection_name,
        chapter_ids=chapter_ids,
        chapter_names=chapter_names,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
    )
    if assessment.level == ChapterCoverageLevel.NONE:
        return build_chapter_awareness_message(assessment)
    return None


def resolve_chapter_scope_message(
    query: str,
    *,
    docs: list | None = None,
    collection_name: str = "",
    chapter_ids: list[str] | None = None,
    chapter_names: list[str] | None = None,
    board: str = "",
    class_level: str = "",
    subject_name: str = "",
) -> str | None:
    """Run explicit and topic-based chapter scope checks."""
    explicit = chapter_scope_mismatch_message(query, chapter_names)
    if explicit:
        return explicit
    if docs is None:
        return None
    return topic_chapter_mismatch_message(
        query,
        docs=docs,
        collection_name=collection_name,
        chapter_ids=chapter_ids,
        chapter_names=chapter_names,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
    )


# This call sits on the critical path before the AI starts answering at all
# (see resolve_chapter_awareness_turn) — a slow LLM response here means the
# student sits in silence, not just a slower "second opinion." Kept short:
# it's a 6-token completion that should return well under a second normally;
# on any real slowness, fail fast and fall back to the existing (instant,
# heuristic) behavior rather than make the student wait for it.
_TOPIC_MISMATCH_LLM_TIMEOUT_SEC = float(os.environ.get("TOPIC_MISMATCH_LLM_TIMEOUT_SEC", "6.0"))
_TOPIC_MISMATCH_LLM_SYSTEM_PROMPT = (
    "A student is in a live tutoring session on the chapter '{chapter}'. "
    "A keyword search found nothing in that chapter matching their latest "
    "message, which usually means they've asked about a different topic — "
    "but sometimes it's a generic follow-up (\"give me more examples\", "
    "\"I don't get it\", \"go on\", \"what about the other one\") that a "
    "keyword search can't match to anything. Read the recent conversation "
    "and their latest message, then decide which case this is.\n"
    "Reply with ONLY one word:\n"
    "FOLLOWUP if it reads like a continuation of what's already being discussed;\n"
    "RELATED if it is a new question close to this chapter's subject — the same field "
    "(for example modern state reorganisation while studying medieval kingdoms and "
    "political maps, or a nearby civics or geography idea) — that a teacher would briefly answer;\n"
    "UNRELATED if it belongs to a different subject altogether (an inventor, a science fact "
    "in a history chapter, sports, films, celebrities, personal trivia).\n"
    "The subject is {subject}. Any question a {subject} teacher would answer in class "
    "(for example basic arithmetic like squares, cubes or powers in Mathematics; a ruler, dynasty, "
    "empire, war or place in Social Science or History; a body process or disease in Science) "
    "is RELATED, never UNRELATED. Students misspell words — "
    "judge the intended meaning, not the spelling."
)

OffChapterVerdict = str  # "followup" | "related" | "unrelated"

# "who were the mughals in this chapter?" — the scope phrase is the student's framing, not
# evidence; left in, it pushed the model to answer UNRELATED for in-chapter topics.
_SCOPE_PHRASE_RE = re.compile(
    r"\s*\b(?:in|from|of)\s+(?:this|the|our|my)\s+(?:chapter|unit|lesson|book|textbook)\b", re.I
)


def _strip_scope_phrase(query: str) -> str:
    return _SCOPE_PHRASE_RE.sub("", query or "").strip() or (query or "")


def _format_recent_turns(conversation_history: list[dict] | None, limit: int = 4) -> str:
    turns = [
        f"{(t.get('role') or '?').strip()}: {(t.get('content') or '').strip()[:220]}"
        for t in (conversation_history or [])[-limit:]
        if (t.get('content') or '').strip()
    ]
    return "\n".join(turns) if turns else "(no prior turns)"


async def _llm_confirms_topic_mismatch(
    query: str,
    conversation_history: list[dict] | None,
    chapter_label: str,
    subject_name: str = "",
) -> OffChapterVerdict | None:
    """Second opinion before redirecting the student away from their question.

    Only called on the rare branch where every regex/keyword heuristic above
    already failed to recognize a follow-up. Returns "followup", "related" or
    "unrelated", and None when the model couldn't decide (error, timeout, other reply).
    """
    from app.services import llm_client

    try:
        messages = [
            {
                "role": "system",
                "content": _TOPIC_MISMATCH_LLM_SYSTEM_PROMPT.format(
                    chapter=chapter_label or "the current chapter",
                    subject=subject_name or "this subject",
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Recent conversation:\n{_format_recent_turns(conversation_history)}\n\n"
                    f"Student's latest message: {_strip_scope_phrase(query)}"
                ),
            },
        ]
        raw = await asyncio.wait_for(
            llm_client.complete(messages, feature="chat", max_tokens=6),
            timeout=_TOPIC_MISMATCH_LLM_TIMEOUT_SEC,
        )
    except Exception as exc:
        logger.info("Topic-mismatch second opinion unavailable: %s", exc)
        return None

    verdict = (raw or "").strip().upper()
    if "FOLLOWUP" in verdict:
        return "followup"
    if "UNRELATED" in verdict or "NEWTOPIC" in verdict:
        return "unrelated"
    if "RELATED" in verdict:
        return "related"
    return None


async def resolve_chapter_awareness_turn(
    query: str,
    *,
    docs: list,
    conversation_history: list[dict] | None,
    collection_name: str,
    chapter_ids: list[str] | None,
    chapter_names: list[str] | None,
    board: str,
    class_level: str,
    subject_name: str,
    scope_query: str | None = None,
    spoken: bool = False,
) -> tuple[str | None, str, ChapterCoverageAssessment | None, str]:
    """
    Handle chapter-awareness for one student turn.

    Returns:
        early_response — if set, return this to the student (no LLM call)
        effective_query — query to answer (may be the original question after option c)
        assessment — coverage assessment when applicable
        coverage_guidance — extra system-prompt block for the LLM
    """
    last_asst = ""
    if conversation_history:
        for turn in reversed(conversation_history):
            if (turn.get("role") or "").lower() == "assistant":
                last_asst = (turn.get("content") or "").strip()
                break
    if is_misheard_confirmation_prompt(last_asst):
        candidate = misheard_candidate_from_prompt(last_asst)
        if candidate and _MISHEARD_YES_RE.match((query or "").strip()):
            return None, candidate, None, build_general_explanation_guidance(
                candidate, spoken=spoken
            )
        if candidate and _MISHEARD_NO_RE.match((query or "").strip()):
            # Rule 2: declined the guess — proceed with the literal term they
            # actually said, not the throwaway "no" itself.
            original = prior_user_question(conversation_history)
            if original:
                query = original
                scope_query = original

    explicit = chapter_scope_mismatch_message(query, chapter_names)
    if explicit:
        return explicit, query, None, ""

    scope_q = (scope_query or query).strip()
    session_follow_up = is_session_continuation_follow_up(query, conversation_history)

    choice = detect_chapter_scope_choice(query, conversation_history)
    current_label = _current_chapter_label(chapter_names)

    if choice == ChapterScopeChoice.STAY:
        return build_stay_in_chapter_message(current_label), query, None, ""

    if choice == ChapterScopeChoice.SWITCH:
        last_asst = ""
        if conversation_history:
            for turn in reversed(conversation_history):
                if (turn.get("role") or "").lower() == "assistant":
                    last_asst = turn.get("content") or ""
                    break
        other = other_chapter_from_awareness_prompt(last_asst)
        return (
            build_switch_chapter_message(
                other_chapter_label=other,
                current_chapter_label=current_label,
            ),
            query,
            None,
            "",
        )

    effective_query = query
    coverage_guidance = ""

    if choice == ChapterScopeChoice.GENERAL:
        original = original_question_before_awareness(conversation_history)
        if original:
            effective_query = original
            coverage_guidance = build_general_explanation_guidance(
                original, spoken=spoken
            )
            return None, effective_query, None, coverage_guidance

    # "Show me Fig. 2.12" / "Activity 9.10" names its own subject: the image lookup
    # grounds the answer, so no prior-question swap and no coverage check that could
    # call it off-chapter.
    from app.services.image_service.image_intent_extractor import (
        activity_numbers_cited_in_text,
        figure_numbers_cited_in_text,
    )

    if figure_numbers_cited_in_text(effective_query) or activity_numbers_cited_in_text(
        effective_query
    ):
        return None, effective_query, None, build_visual_follow_up_guidance()

    # "with an image" / "show me a diagram" — reuse prior question, fetch figures.
    # "show the political map figure" names its own topic: keep the student's words, or the
    # model just re-answers the previous question word for word (Suneel QA So3).
    if is_image_follow_up_request(effective_query):
        if not _image_request_topic_terms(effective_query):
            prior = prior_user_question(conversation_history)
            if prior:
                # Keep the topic words for search, but still ask for the picture: with the bare
                # prior question the model re-answered it word for word (live audit 2026-12-14).
                effective_query = f"Show and describe the textbook picture for: {prior}"
        return None, effective_query, None, build_visual_follow_up_guidance()

    # Conversational identity — not a chapter topic. Don't fuzzy-match "name"→"same".
    if (
        _IDENTITY_QUERY_RE.search(query)
        or _IDENTITY_QUERY_RE.search(scope_q)
        or _PERSONAL_INTRO_RE.match((query or "").strip())
        or _PERSONAL_INTRO_RE.match((scope_q or "").strip())
    ):
        return None, query, None, ""

    # "Do you miss anything?" reviews the last answer against this chapter.
    # Keep the student's words so the gap-check prompt and topic list attach.
    if is_gap_check_query(query):
        return None, query, None, build_gap_check_guidance(current_label)

    # Current lesson / chapter meta — teach the selected chapter, never a/b/c wall.
    if is_current_lesson_query(query) or is_current_lesson_query(scope_q):
        from app.services.voice_chapter_vocab import is_whole_chapter_explain

        # Whole-chapter asks must stay in the student's words. Replacing them with
        # the retrieval phrase drops the walk-every-topic prompt and the topic list.
        if is_whole_chapter_explain(query):
            return None, query, None, build_current_lesson_guidance(current_label)
        lesson_q = current_lesson_retrieval_query(current_label)
        return (
            None,
            lesson_q or effective_query,
            None,
            build_current_lesson_guidance(current_label),
        )

    # Session continuation — answer in current lesson; never show a/b/c wall.
    # Keep the student's actual words as effective_query; prior is guidance only.
    if session_follow_up:
        prior = prior_user_question(conversation_history) or scope_q or effective_query
        return None, effective_query, None, build_session_followup_guidance(prior)

    # Related follow-up on a topic just taught → answer beyond chapter, no a/b/c wall
    if is_related_chapter_follow_up(scope_q, conversation_history) or is_related_chapter_follow_up(
        effective_query, conversation_history
    ):
        topic = scope_q or effective_query
        if spoken:
            return None, effective_query, None, build_session_followup_guidance(topic)
        return None, effective_query, None, build_general_explanation_guidance(topic)

    # Thread: runs a cross-chapter vector search plus DB lookups.
    assessment = await asyncio.to_thread(
        assess_chapter_coverage,
        scope_q,
        docs=docs,
        collection_name=collection_name,
        chapter_ids=chapter_ids,
        chapter_names=chapter_names,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
    )

    if assessment.level == ChapterCoverageLevel.NONE:
        # Rule 2: before treating this as off-topic, check for an ASR-style
        # mishearing of a real chapter term ("muggles" -> "Mughals") — ask for
        # confirmation instead of guessing or bluntly redirecting.
        guess = misheard_term_guess(
            scope_q, docs=docs, chapter_names=chapter_names, spoken=spoken, student_text=query
        )
        if guess:
            return build_misheard_confirmation_message(guess), effective_query, assessment, ""
        # Math practice using this chapter's concepts → solve even if not a textbook copy
        if is_concept_related_math_problem(
            scope_q,
            subject_name=subject_name,
            chapter_names=chapter_names,
            docs=docs,
        ):
            return (
                None,
                effective_query,
                assessment,
                build_related_math_solve_guidance(assessment.current_chapter_label),
            )
        # "India became independent in 1956": a claim to check, not a topic request — never refuse it.
        if is_student_statement(scope_q):
            return (
                None,
                effective_query,
                assessment,
                build_statement_guidance(current_label, spoken=spoken),
            )
        # Soft miss with some chapter signal, or adjacent topic → short labeled answer, link back
        if assessment.selected_hits > 0:
            return (
                None,
                effective_query,
                assessment,
                build_bridge_guidance(assessment.topic_label, current_label, spoken=spoken),
            )
        # About to interrupt the conversation with the disruptive "a) stay /
        # b) switch chapter" wall — every regex/keyword guard above (session
        # continuation, current-lesson, related-follow-up, meta-only terms)
        # already had a chance to catch this and didn't. Before committing to
        # that wall, spend one small LLM call asking the one question none of
        # those heuristics can actually answer: does this *read* like a
        # follow-up in context, even though the keyword search found nothing?
        # Only ever runs on this rare, high-disruption branch — normal
        # in-scope turns never pay this cost. Errors/unclear replies fall back to a bridged answer
        # so retrieval misses never slip through silently.
        verdict = await _llm_confirms_topic_mismatch(
            scope_q, conversation_history, current_label, subject_name
        )
        # No verdict (timeout/error under load): a short bridged answer is far less harmful
        # than wrongly telling the student their in-subject question "is not in this book".
        if verdict is None:
            verdict = "related"
        # Nothing to follow up on: the model's FOLLOWUP is a guess.
        if verdict == "followup" and not conversation_history:
            verdict = "related"
        # "did the marathas invent the steam engine?" in The Rise of the Marathas: a false
        # premise about the chapter's own topic is corrected, not walled off as "not in this book".
        if verdict == "unrelated" and _any_term_in_chapter_titles(
            content_substantive_terms(scope_q) - _GENERIC_QUESTION_WORDS, chapter_names
        ):
            return (
                None,
                effective_query,
                assessment,
                build_statement_guidance(current_label, spoken=spoken),
            )
        if verdict != "followup" and assessment.other_chapter_label:
            # Another chapter of this book teaches it — point there instead of answering here.
            return (
                build_chapter_awareness_message(assessment, spoken=spoken),
                effective_query,
                assessment,
                "",
            )
        if verdict == "followup":
            # Keep the student's actual words as effective_query; prior is guidance only.
            prior = prior_user_question(conversation_history) or scope_q
            return None, effective_query, assessment, build_session_followup_guidance(prior)
        if verdict == "related":
            return (
                None,
                effective_query,
                assessment,
                build_bridge_guidance(assessment.topic_label, current_label, spoken=spoken),
            )
        return (
            build_chapter_awareness_message(assessment, spoken=spoken),
            effective_query,
            assessment,
            "",
        )

    if assessment.level == ChapterCoverageLevel.PARTIAL:
        # Still solve related math practice; don't under-answer as "only partial theory"
        if is_concept_related_math_problem(
            scope_q,
            subject_name=subject_name,
            chapter_names=chapter_names,
            docs=docs,
        ):
            coverage_guidance = build_related_math_solve_guidance(
                assessment.current_chapter_label
            )
        else:
            coverage_guidance = build_partial_coverage_guidance(assessment, spoken=spoken)

    return None, effective_query, assessment, coverage_guidance


def resolve_chapter_scope_with_retrieval(
    query: str,
    *,
    collection_name: str,
    chapter_ids: list[str] | None,
    chapter_names: list[str] | None,
    board: str,
    class_level: str,
    subject_name: str,
    retrieval_query: str | None = None,
    conversation_history: list[dict] | None = None,
) -> str | None:
    """Explicit + topic scope checks using a fresh retrieval pass.

    Returns an early awareness message only for hard out-of-scope topics.
    Pedagogical intents, related follow-ups, and soft misses return None so the
    tutor can answer (with Beyond this chapter… when needed).
    """
    explicit = chapter_scope_mismatch_message(query, chapter_names)
    if explicit:
        return explicit
    if not chapter_ids:
        return None
    scope_q = (retrieval_query or query).strip()
    if _should_skip_topic_scope_check(scope_q, conversation_history):
        return None
    if _should_skip_topic_scope_check(query, conversation_history):
        return None
    if is_session_continuation_follow_up(query, conversation_history):
        return None
    if is_related_chapter_follow_up(scope_q, conversation_history):
        return None
    if is_related_chapter_follow_up(query, conversation_history):
        return None
    if is_image_follow_up_request(query):
        return None
    if is_student_statement(query):
        return None
    if is_concept_related_math_problem(
        scope_q, subject_name=subject_name, chapter_names=chapter_names
    ):
        return None

    from app.services.section_retrieval import retrieve_for_tutor_query

    docs, _, _ = retrieve_for_tutor_query(
        scope_q,
        collection_name=collection_name,
        chapter_ids=chapter_ids,
        chapter_names=chapter_names,
    )
    assessment = assess_chapter_coverage(
        scope_q,
        docs=docs,
        collection_name=collection_name,
        chapter_ids=chapter_ids,
        chapter_names=chapter_names,
        board=board,
        class_level=class_level,
        subject_name=subject_name,
    )
    if is_concept_related_math_problem(
        scope_q,
        subject_name=subject_name,
        chapter_names=chapter_names,
        docs=docs,
    ):
        return None
    # Voice/HTTP early gate: only a hard NONE that another chapter of this book owns.
    # Related and unrelated topics are decided later, where the LLM second opinion runs.
    if (
        assessment.level == ChapterCoverageLevel.NONE
        and assessment.selected_hits == 0
        and assessment.other_chapter_label
    ):
        return build_chapter_awareness_message(assessment, spoken=True)
    return None
