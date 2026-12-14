"""How much thinking one answer gets: fast, reason, or hard (Phase 1, items 1–2).

ChatGPT / Claude work a maths or "why" question out before they answer; our tutor
used to answer every turn with reasoning off. This picks a mode per turn:

* ``fast``   — greetings, okay/thanks, short facts. Reasoning off, first word fast.
* ``reason`` — maths, problem solving, why/how explanations. The model thinks first
  (hidden), temperature 0 for maths, and gets extra tokens for that thinking.
* ``hard``   — proofs/justifications and multi-step problems the maths engine could
  not solve. Reasoning on and the stronger secondary provider is tried first.

The mode lives in ``app.config.ANSWER_MODE`` (a ContextVar) so every LLM call made
while answering — including provider failover — sees it.
"""

from __future__ import annotations

import os
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

from app.config import ANSWER_MODE

FAST, REASON, HARD = "fast", "reason", "hard"

_DIALOGUE_TYPES = frozenset(
    {"greeting", "affirmation", "personal-response", "clarification", "one-word", "closing"}
)

_HARD_RE = re.compile(
    r"\b(prove|proof|show that|justify|derive|verify that|why (?:is|does|do|are|can't|cannot) .{0,40}"
    r"(?:always|never|true|equal|same)|how many ways|in how many)\b",
    re.I,
)
_WHY_HOW_RE = re.compile(
    r"\b(why|how (?:does|do|is|are|can|did|come)|explain|what happens|difference between|"
    r"compare|reason|logic|step by step|steps|method)\b",
    re.I,
)
_MATH_CUE_RE = re.compile(
    r"\d|\b(solve|calculate|find|simplify|evaluate|factori[sz]e|expand|equation|fraction|"
    r"percent|ratio|proportion|area|perimeter|volume|angle|square|cube|root|power|exponent|"
    r"interest|profit|loss|discount|average|mean|median|mode|probability|graph|identity|"
    r"polynomial|algebra|variable|plus|minus|times|divided)\b",
    re.I,
)
# Several numbers + a story ("A shop… 3 pens… how much…") = multi-step word problem.
_WORD_PROBLEM_RE = re.compile(r"\b(how (?:much|many|far|long)|left|remaining|each|total|altogether)\b", re.I)


def _on(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "no", "off")


def _is_math(subject_name: str) -> bool:
    s = (subject_name or "").lower()
    return "math" in s or "ganit" in s


# Subjects whose questions are often numericals (physics, chemistry, accounts, economics…).
_QUANT_SUBJECT_RE = re.compile(
    r"math|ganit|science|physics|chemistry|biology|account|economic|statistic|geography|computer",
    re.I,
)
# Units and calculation words that mark a science / commerce numerical.
_UNIT_RE = re.compile(
    r"\d\s*(?:%|km|m|cm|mm|kg|g|mg|s|sec|min|h|hr|hours?|minutes?|seconds?|n|j|w|v|a|ohms?|"
    r"mol|l|ml|°c|°|k|pa|rs\.?|₹|\$)\b|\b(speed|velocity|acceleration|force|pressure|density|"
    r"current|resistance|voltage|power|energy|work done|momentum|molar|moles?|concentration|"
    r"mass|weight|wavelength|frequency|focal length|magnification|interest|depreciation)\b",
    re.I,
)


def _always_reason(voice: bool) -> bool:
    """ChatGPT / Claude think before every real question; so do we (default on)."""
    if voice:
        return _on("VOICE_ANSWER_REASONING_ALWAYS", os.environ.get("ANSWER_REASONING_ALWAYS", "1"))
    return _on("ANSWER_REASONING_ALWAYS")


def is_quantitative(query: str, subject_name: str = "", question_type: str = "") -> bool:
    """A question that needs exact calculation, in any subject (maths, physics, chemistry…)."""
    q = query or ""
    numbers = len(re.findall(r"\d+(?:\.\d+)?", q))
    if _is_math(subject_name):
        return bool(_MATH_CUE_RE.search(q)) or question_type == "problem-solving"
    if question_type == "problem-solving" and numbers:
        return True
    if numbers >= 2 and (_UNIT_RE.search(q) or _MATH_CUE_RE.search(q)):
        return True
    return bool(numbers and _QUANT_SUBJECT_RE.search(subject_name or "") and _UNIT_RE.search(q))


@dataclass(frozen=True)
class AnswerPolicy:
    mode: str
    temperature: float | None  # None = keep the caller's temperature
    extra_tokens: int  # added to max_tokens: hidden reasoning counts against the limit

    @property
    def thinks(self) -> bool:
        return self.mode in (REASON, HARD)


def choose_policy(
    query: str,
    *,
    subject_name: str = "",
    answer_type: str = "",
    question_type: str = "",
    math_solved: bool = False,
    voice: bool = False,
) -> AnswerPolicy:
    """Pick the answer mode for one student turn.

    Every academic question is thought through first (hidden reasoning), like ChatGPT /
    Claude. Only social turns (hi, ok, thanks, bye) answer instantly. Set
    ANSWER_REASONING_ALWAYS=0 to go back to keyword-gated reasoning.
    """
    q = (query or "").strip()
    fast = AnswerPolicy(FAST, None, 0)
    if not q or not _on("ANSWER_REASONING") or answer_type in _DIALOGUE_TYPES:
        return fast
    if voice and not _on("VOICE_ANSWER_REASONING"):
        return fast
    quant = is_quantitative(q, subject_name, question_type)
    numbers = len(re.findall(r"\d+(?:\.\d+)?", q))
    hard = bool(_HARD_RE.search(q)) or (
        quant and not math_solved and numbers >= 3 and bool(_WORD_PROBLEM_RE.search(q))
    )
    reason = (
        _always_reason(voice)
        or hard
        or quant
        or question_type in ("problem-solving", "analytical")
        or answer_type == "stepwise"
        or bool(_WHY_HOW_RE.search(q))
    )
    if not reason:
        return fast
    # Exact work gets temperature 0; explanations keep the caller's (warmer) temperature.
    temperature = 0.0 if (quant or question_type == "problem-solving" or _is_math(subject_name)) else None
    if voice:
        budget = int(os.environ.get("VOICE_ANSWER_REASONING_TOKENS", "1024"))
    elif quant or hard:
        budget = int(os.environ.get("ANSWER_REASONING_TOKENS", "1536"))
    else:
        # Concept / fact questions think less but still plan the answer before writing it.
        budget = int(os.environ.get("ANSWER_REASONING_TOKENS_LIGHT", "1024"))
    # Voice keeps hard questions on the primary model unless asked: a different provider
    # mid-call changes the voice's style and adds a second of delay.
    if hard and (not voice or _on("VOICE_HARD_ROUTING", "0")):
        return _apply_budget(AnswerPolicy(HARD, temperature, budget))
    return _apply_budget(AnswerPolicy(REASON, temperature, budget))


# --- Phase 5 #25: cost guard -------------------------------------------------------------
# Thinking costs tokens from the same daily quota every student shares (Groq free tier:
# ~200k tokens/day per key). Past a daily budget, hard → reason and reason → fast, so
# reasoning can never starve ordinary answers. 0 = no limit.
_spent_lock = threading.Lock()
_spent: dict[str, object] = {"day": "", "reason": 0, "hard": 0}


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def record_tokens(mode: str, tokens: int) -> None:
    """Called by the LLM client for every response made in reason / hard mode."""
    if mode not in (REASON, HARD) or tokens <= 0:
        return
    with _spent_lock:
        if _spent["day"] != _today():
            _spent.update(day=_today(), reason=0, hard=0)
        _spent[mode] = int(_spent[mode]) + tokens  # type: ignore[arg-type]


def tokens_spent_today() -> dict[str, int]:
    with _spent_lock:
        if _spent["day"] != _today():
            return {"reason": 0, "hard": 0}
        return {"reason": int(_spent["reason"]), "hard": int(_spent["hard"])}  # type: ignore[arg-type]


def _within_budget(mode: str) -> bool:
    spent = tokens_spent_today()
    if mode == HARD:
        cap = int(os.environ.get("ANSWER_HARD_DAILY_TOKENS", "0") or 0)
        return not cap or spent["hard"] < cap
    cap = int(os.environ.get("ANSWER_REASONING_DAILY_TOKENS", "0") or 0)
    return not cap or (spent["reason"] + spent["hard"]) < cap


def _apply_budget(policy: "AnswerPolicy") -> "AnswerPolicy":
    if policy.mode == HARD and not _within_budget(HARD):
        policy = AnswerPolicy(REASON, policy.temperature, policy.extra_tokens)
    if policy.mode == REASON and not _within_budget(REASON):
        return AnswerPolicy(FAST, policy.temperature, 0)
    return policy


@contextmanager
def answer_mode(mode: str) -> Iterator[None]:
    """Every LLM call inside the block uses ``mode`` (thinking + routing)."""
    token = ANSWER_MODE.set(mode)
    try:
        yield
    finally:
        ANSWER_MODE.reset(token)


def current_mode() -> str:
    return ANSWER_MODE.get()
