"""Grade a student's reply to the tutor's last check question in code (Phase 1, item 4).

The tutor asks "Let's add 4 plus 5 plus 6. What do you get?" and the student says
"14". Before this, the reply went to the LLM, which sometimes said "That's correct!".
Now:

1. the expected answer is computed exactly from the tutor's last message,
2. the student's reply is compared exactly (answer_match),
3. the verdict goes into the prompt as a fact, and
4. after generation, praise that contradicts an INCORRECT verdict is removed —
   the tutor can never call a wrong answer correct, whatever the model writes.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

logger = logging.getLogger(__name__)

_ATTEMPT_RE = re.compile(
    r"\d|\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|"
    r"fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
    r"seventy|eighty|ninety|hundred|half|third|fourth|quarter)\b",
    re.I,
)
_NOT_ATTEMPT_RE = re.compile(
    r"\b(?:explain|why|how (?:do|to|did)|hint|help|another|next|more|harder|easier|"
    r"new question|repeat|again|what is|what's|tell me|show me|find|calculate|compute|solve)\b",
    re.I,
)
# "1+2+3+4+5=?" / "1 + 2 + 3 = ?" — the student is asking a sum, not answering the last check.
_NEW_MATH_QUESTION_RE = re.compile(
    r"(?:=\s*\?\s*$)|(?:^\s*-?\d+(?:\.\d+)?(?:\s*[+\-−–*/×÷x]\s*-?\d+(?:\.\d+)?)+\s*\?\s*$)",
    re.I,
)


def looks_like_new_math_question(query: str) -> bool:
    """True when the student poses their own arithmetic ("1+2+3+4+5=?"), not a check answer."""
    t = (query or "").strip()
    if not t or len(t) > 80:
        return False
    if _NEW_MATH_QUESTION_RE.search(t):
        return True
    # Unanswered expression with a question mark ("what do you get for 4+5+6?")
    if "?" in t:
        try:
            from app.services.spoken_arithmetic import asked_expression

            if asked_expression(t):
                return True
        except Exception:
            pass
    return False
_PRAISE_RE = re.compile(
    r"\b(?:that'?s|that is|you'?re|you are|is|absolutely|exactly|yes|yep)\s+(?:absolutely\s+|exactly\s+|totally\s+|completely\s+)?"
    r"(?:correct|right|spot on|perfect)\b|\b(?:well done|great job|good job|nice work|excellent|perfect|"
    r"bingo|you got it|you nailed it|correct!|right!)",
    re.I,
)
_SENTENCE_RE = re.compile(r"[^.!?]*[.!?]+\s*|[^.!?]+$")


@dataclass(frozen=True)
class CheckVerdict:
    verdict: str  # CORRECT | INCORRECT
    expected: str
    question: str
    student: str = ""
    context: str = ""  # the tutor's whole last message (the sum may be stated before the "?")


def _last_assistant(history: list[dict] | None) -> str:
    for turn in reversed(history or []):
        if (turn.get("role") or "") == "assistant" and (turn.get("content") or "").strip():
            return turn["content"]
    return ""


def check_in_verdict(query: str, history: list[dict] | None, *, class_level: str = "") -> CheckVerdict | None:
    """Exact verdict on the student's answer to the tutor's last question, or None."""
    q = (query or "").strip()
    if (
        not q
        or len(q.split()) > 25
        or not _ATTEMPT_RE.search(q)
        or _NOT_ATTEMPT_RE.search(q)
        or looks_like_new_math_question(q)
    ):
        return None
    prev = _last_assistant(history)
    if "?" not in prev:
        return None
    try:
        from app.services.answer_match import exact_verdict
        from app.services.voice_tutor import check_question_answer, pending_question

        asked = pending_question(prev)
        if not asked:
            return None
        expected = check_question_answer(asked, class_level=class_level, context=prev)
        if not expected:
            return None
        verdict = exact_verdict(expected, q)
    except Exception as exc:
        logger.info("check_in_verdict failed: %s", exc)
        return None
    if verdict is None:
        return None
    logger.info("[ANSWER_GUARD] asked=%r expected=%r student=%r -> %s", asked, expected, q, verdict)
    return CheckVerdict(verdict, expected.replace("*", "").strip(), asked, q, prev)


def verdict_block(v: CheckVerdict) -> str:
    if v.verdict == "CORRECT":
        return (
            "ANSWER CHECK (computed exactly — trust it, never contradict it):\n"
            f"- Your last question: {v.question}\n"
            f"- The correct answer is {v.expected}. The student's answer is CORRECT.\n"
            "- Confirm it in a few words and say briefly why it works. Then continue."
        )
    slip = ""
    if v.student:
        from app.services.mistake_diagnosis import diagnose_mistake

        found = diagnose_mistake(v.context or v.question, v.expected, v.student)
        if found:
            slip = f"\n- The likely slip (say this kindly, in your own words): {found}"
    return (
        "ANSWER CHECK (computed exactly — trust it, never contradict it):\n"
        f"- Your last question: {v.question}\n"
        f"- The correct answer is {v.expected}. The student's answer is WRONG.\n"
        "- Never say 'correct', 'right' or 'well done' about it. Say kindly that it's not quite right, "
        "point to the step to recheck, and give one hint without stating the answer."
        f"{slip}"
    )


def _wrong_result_re(student: str) -> re.Pattern[str] | None:
    """Sentences that state the student's wrong number as the result ("9 plus 6 gives 14")."""
    from app.services.answer_match import words_to_number

    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", words_to_number(student or ""))
    if not nums:
        return None
    alts = "|".join(re.escape(n) for n in dict.fromkeys(nums))
    return re.compile(
        rf"(?:=|\bis\b|\bgives\b|\bmakes\b|\bequals\b|\bget\b|\bgot\b|\bcomes to\b)\s*(?:{alts})(?!\d|\.\d)",
        re.I,
    )


def scrub_false_praise(answer: str, v: CheckVerdict | None, student: str = "", *, lead: bool = True) -> str:
    """Remove sentences that praise a wrong answer or restate it as the result.

    ``lead=False``: a later piece of an answer that already said "Not quite".
    """
    if v is None or v.verdict != "INCORRECT" or not answer:
        return answer
    wrong = _wrong_result_re(student)
    if not _PRAISE_RE.search(answer) and not (wrong and wrong.search(answer)):
        return answer
    kept: list[str] = []
    dropped = False
    for sentence in _SENTENCE_RE.findall(answer):
        if _PRAISE_RE.search(sentence) or (wrong and wrong.search(sentence)):
            dropped = True
            continue
        kept.append(sentence)
    out = "".join(kept).strip()
    if not dropped:
        return answer
    logger.warning("[ANSWER_GUARD] removed praise for a wrong answer")
    if not lead:
        return out
    opening = "Not quite — let's check that again."
    return f"{opening} {out}".strip() if out else f"{opening} Work it out once more, step by step."
