"""Answer layout and length by question type (Phase 2, items 7, 8 and 11).

Before: one 100-word cap for every "direct" answer, no fixed shape for concept or
science explanations, and a rule that even maths *methods* must come from the
retrieved passage. This module gives each kind of question a predictable shape and
a length that fits it, and separates facts (textbook only) from methods (general
knowledge allowed when it matches the NCERT way for that class).

Chat (text) layouts may use short bold labels; voice layouts are spoken order only.
Maths problem solving keeps its own eight-section template in prompts.py.
"""

from __future__ import annotations

import re
from contextvars import ContextVar

# (difficulty 1–5, correct streak, wrong streak) for this request, from the voice tutor.
learner_level_var: ContextVar[tuple[int, int, int] | None] = ContextVar("learner_level_var", default=None)

_WHY_HOW_RE = re.compile(
    r"\b(why|how (?:does|do|is|are|can|did|come)|explain|what happens|difference between|compare|"
    r"reason|step by step|steps|method|derive|prove)\b",
    re.I,
)
_SCIENCE_RE = re.compile(r"scien|physics|chemistry|biology|evs|environment", re.I)
_MATH_RE = re.compile(r"math|ganit", re.I)

# Words: facts (60), explanations (160), deep why/how in chat (220). Voice uses its own caps.
FACT_WORDS = 90
EXPLAIN_WORDS = 170
FACT_TOKENS = 260
EXPLAIN_TOKENS = 520


def wants_explanation(query: str) -> bool:
    return bool(_WHY_HOW_RE.search(query or ""))


def direct_word_cap(query: str) -> int:
    """Hard word cap for a 'direct' answer: short for facts, room to reason for why/how."""
    return EXPLAIN_WORDS if wants_explanation(query) else FACT_WORDS


def direct_token_cap(query: str) -> int:
    return EXPLAIN_TOKENS if wants_explanation(query) else FACT_TOKENS


def layout_block(
    query: str, *, subject_name: str = "", question_type: str = "", voice: bool = False, prose: bool = False
) -> str:
    """The shape this answer should follow, or "" when the existing template already covers it.

    ``prose``: a short chat answer — same order as the spoken shape, no bold labels.
    """
    if prose and not voice:
        shape = layout_block(query, subject_name=subject_name, question_type=question_type, voice=True)
        return shape.replace("(spoken ", "(").replace("spoken ", "")
    is_math = bool(_MATH_RE.search(subject_name or ""))
    if is_math and question_type == "problem-solving":
        return ""  # the maths problem template (Given → Find → Steps → Answer) already applies
    science = bool(_SCIENCE_RE.search(subject_name or ""))
    explain = wants_explanation(query) or question_type in ("conceptual", "analytical")
    if not explain and question_type == "factual":
        return (
            "ANSWER SHAPE (fact): answer in the first sentence, then one sentence of context "
            "and, if it helps, one example. Nothing else."
        )
    if voice:
        if science:
            return (
                "ANSWER SHAPE (spoken science): what happens → why it happens → one everyday example. "
                "Each part one or two short sentences, in that order."
            )
        if is_math:
            return (
                "ANSWER SHAPE (spoken maths idea): the idea in one line → a tiny worked example with "
                "real numbers → the common mistake to avoid."
            )
        return (
            "ANSWER SHAPE (spoken explanation): the main point first → why → one example. "
            "One idea per sentence."
        )
    if science:
        return (
            "ANSWER SHAPE (science explanation) — keep this order, short bold labels allowed:\n"
            "**What happens** (1–2 sentences) → **Why** (the reason, step by step) → "
            "**Example** (one everyday example) → **Remember** (one line, the key idea or a common mistake)."
        )
    if is_math:
        return (
            "ANSWER SHAPE (maths concept) — keep this order:\n"
            "**Idea** (one-line definition) → **Example** (a small worked example with real numbers, "
            "every step shown) → **Why it works** → **Common mistake** (one line)."
        )
    return (
        "ANSWER SHAPE (explanation) — keep this order:\n"
        "the main point in the first sentence → the reason or the events in order → "
        "one example or piece of evidence from the chapter → one line on why it matters."
    )


def grounding_block(subject_name: str = "") -> str:
    """Facts from the book; methods and examples may come from general knowledge (item 11)."""
    if _MATH_RE.search(subject_name or ""):
        return (
            "FACTS vs METHODS: definitions, formulas and the method must match the NCERT chapter for "
            "this class. You MAY use your own correct knowledge to explain HOW and WHY a method works, "
            "to give extra worked examples with new numbers, and to show a second way to check the "
            "answer — even when the retrieved passage is short. Never say a standard method is 'not "
            "in your chapter' just because the passage didn't spell it out."
        )
    if _SCIENCE_RE.search(subject_name or ""):
        return (
            "FACTS vs EXPLANATIONS: scientific facts, names and values come from the chapter. You MAY "
            "use correct general knowledge to explain WHY something happens and to give everyday "
            "examples, as long as nothing contradicts the chapter."
        )
    return ""


# Phase 2 item 13: the prompts carry 100+ rules and some pull against each other
# ("be brief" vs "cover every step"). A small model needs to be told which one wins.
RULE_PRIORITY = (
    "RULE PRIORITY (when two rules below conflict, the earlier one wins):\n"
    "1. Be mathematically and factually correct — every number and equation must be true.\n"
    "2. Answer what the student actually asked, completely enough to be understood.\n"
    "3. Facts come from the chapter; methods and explanations may use correct general knowledge.\n"
    "4. Length limits.\n"
    "5. Style and tone rules."
)


def level_block() -> str:
    """Phase 4 #20: pitch the next check question at the student's current level."""
    level = learner_level_var.get()
    if not level:
        return ""
    difficulty, right, wrong = level
    if wrong >= 2 or difficulty <= 2:
        pitch = (
            "The student is finding this hard: if you ask a check question, make it a small, "
            "one-step question with easy numbers, and build up from there."
        )
    elif right >= 3 or difficulty >= 4:
        pitch = (
            "The student is getting these right: if you ask a check question, make it a step "
            "harder — two steps, bigger numbers, or a 'why' question."
        )
    else:
        pitch = "If you ask a check question, keep it at the same level as the last one."
    return f"STUDENT LEVEL: difficulty {difficulty} of 5, {right} right in a row. {pitch}"
