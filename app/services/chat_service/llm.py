"""Mistral / LLM client wrappers used by chat."""
from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import AsyncIterator
from typing import Any

from app.core.student_messages import ANSWER_NOT_IN_CHAPTER
from app.services import llm_client

logger = logging.getLogger(__name__)

_STREAM_ATTEMPTS = int(os.environ.get("LLM_STREAM_ATTEMPTS", "2"))
# Whole prompt (system + history + chapter context), in characters (~4 chars per token).
# Groq rejects oversize requests with 413 for this plan's per-request token limit, and the
# turn then fell through to the backup provider (which may have no credit) -> "Sorry, I
# couldn't finish". Trim the chapter excerpts instead so the request always fits.
_PROMPT_CHAR_BUDGET = int(os.environ.get("LLM_PROMPT_CHAR_BUDGET", "18000"))
_CONTEXT_MARKERS = ("CHAPTER CONTEXT", "LEARNING MATERIAL", "TEXTBOOK EXCERPTS")


def _trim_excerpts(out: list[dict[str, Any]], over: int, floor: int) -> int:
    """Cut the chapter-excerpt block of user messages down (never below *floor* chars)."""
    order = sorted(range(len(out)), key=lambda i: -len(str(out[i].get("content") or "")))
    for i in order:
        if over <= 0:
            break
        content = str(out[i].get("content") or "")
        if out[i].get("role") != "user" or not isinstance(out[i].get("content"), str):
            continue
        # Only the excerpt block that opens the message ("CHAPTER CONTEXT ...:\n") — the
        # system prompt also *mentions* these words in its rules and must never be cut.
        heads = [content.find(mk) for mk in _CONTEXT_MARKERS if content.find(mk) != -1 and content.find(mk) < 200]
        tail_at = content.find("STUDENT'S QUESTION")
        if tail_at < 0:
            # Voice puts the question first and its last instructions after the excerpts.
            tail_at = content.find("Speak your reply now")
        if heads:
            start = min(heads)
        elif tail_at > 0:
            start = 0  # scope notes + excerpts with no header, best-ranked first: keep the top
        else:
            continue
        if tail_at < start:
            tail_at = len(content)
        excerpt = content[start:tail_at]
        keep = max(floor, len(excerpt) - over)
        if keep >= len(excerpt):
            continue
        cut = excerpt[:keep]
        end = max(cut.rfind("\n\n"), cut.rfind(". "))
        if end > keep // 2:
            cut = cut[: end + 1]
        trimmed = cut.rstrip() + "\n[...more of the chapter omitted...]\n\n"
        out[i]["content"] = content[:start] + trimmed + content[tail_at:]
        over -= len(excerpt) - len(trimmed)
    return over


# The latest turns carry the problem being worked on ("A square garden has a side of 7 m…");
# dropping them made "explain it with the formula" get answered about a different exercise.
_KEEP_RECENT_TURNS = 4


def fit_prompt_budget(messages: list[dict[str, Any]], budget: int | None = None) -> list[dict[str, Any]]:
    """Shrink the textbook excerpts (never the question, the instructions or the latest turns)."""
    budget = _PROMPT_CHAR_BUDGET if budget is None else budget
    if budget <= 0:
        return messages
    total = sum(len(str(m.get("content") or "")) for m in messages)
    if total <= budget:
        return messages
    out = [dict(m) for m in messages]
    over = _trim_excerpts(out, total - budget, 1200)
    if over > 0:
        # Older history next — but always keep the last few turns and the current question.
        while over > 0 and len(out) - 2 > _KEEP_RECENT_TURNS and out[1].get("role") != "system":
            dropped = out.pop(1)
            over -= len(str(dropped.get("content") or ""))
    if over > 0:
        over = _trim_excerpts(out, over, 400)
    kept = len(str(out[-1].get("content") or "")) / max(1, len(str(messages[-1].get("content") or "")))
    if kept < 0.6:
        # Rules crowding out the book is how "Person 2 opens even lockers" got said.
        logger.warning("[PROMPT] only %d%% of the chapter passages fit: the rules are too long", int(kept * 100))
    logger.info("[PROMPT] trimmed %d -> %d chars to fit budget %d", total, sum(len(str(m.get("content") or "")) for m in out), budget)
    return out
_STREAM_RETRY_DELAY_SEC = float(os.environ.get("LLM_STREAM_RETRY_DELAY_SEC", "0.6"))


def _ensure_mistral_config() -> None:
    llm_client.ensure_llm_config()


async def _call_mistral_async(
    messages: list[dict[str, str]],
    *,
    max_tokens: int | None = None,
    feature: str = "chat",
    empty_fallback: str = ANSWER_NOT_IN_CHAPTER,
    temperature: float | None = None,
    mode: str | None = None,
) -> str:
    """Non-blocking OpenAI-compatible chat completion (legacy name kept).

    An empty completion is retried once before falling back — otherwise a transient
    provider hiccup reaches the student as "I couldn't find this in your chapter".
    """
    attempts = max(1, _STREAM_ATTEMPTS)
    for attempt in range(1, attempts + 1):
        try:
            text = await llm_client.complete(
                fit_prompt_budget(messages),
                feature=feature,
                max_tokens=max_tokens,
                empty_fallback="",
                temperature=temperature,
                mode=mode,
            )
        except FileNotFoundError:
            raise
        except Exception as exc:
            if attempt >= attempts:
                raise
            logger.warning(
                "LLM completion failed (attempt %s/%s, feature=%s): %s: %s",
                attempt, attempts, feature, type(exc).__name__, exc,
            )
            await asyncio.sleep(_STREAM_RETRY_DELAY_SEC * attempt)
            continue
        if (text or "").strip():
            return text
        if attempt < attempts:
            logger.warning("LLM returned empty completion (attempt %s/%s); retrying", attempt, attempts)
            await asyncio.sleep(_STREAM_RETRY_DELAY_SEC * attempt)
    return empty_fallback


async def _stream_mistral_async(
    messages: list[dict[str, str]],
    *,
    max_tokens: int | None = None,
    feature: str = "chat",
    temperature: float | None = None,
    mode: str | None = None,
    finish: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """Yield tokens from OpenAI-compatible SSE stream (legacy name kept).

    An empty stream or an error before the first token is retried once — those are
    transient (rate limit, key rotation, provider hiccup) and otherwise surface to the
    student as "I lost my train of thought" (voice) or a raw textbook paste (chat).
    Once any token has been yielded the stream is never restarted (no duplicate text).
    """
    attempts = max(1, _STREAM_ATTEMPTS)
    for attempt in range(1, attempts + 1):
        produced = False
        try:
            async for token in llm_client.stream(
                fit_prompt_budget(messages),
                feature=feature,
                max_tokens=max_tokens,
                temperature=temperature,
                mode=mode,
                finish=finish,
            ):
                if token:
                    produced = True
                yield token
        except Exception as exc:
            if produced or attempt >= attempts:
                raise
            logger.warning(
                "LLM stream failed before first token (attempt %s/%s, feature=%s): %s: %s",
                attempt, attempts, feature, type(exc).__name__, exc,
            )
            await asyncio.sleep(_STREAM_RETRY_DELAY_SEC * attempt)
            continue
        if produced or attempt >= attempts:
            return
        logger.warning(
            "LLM stream returned no content (attempt %s/%s, feature=%s); retrying",
            attempt, attempts, feature,
        )
        await asyncio.sleep(_STREAM_RETRY_DELAY_SEC * attempt)

