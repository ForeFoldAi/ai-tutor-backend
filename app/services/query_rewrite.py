"""Rewrite a context-dependent follow-up into a standalone textbook search query.

"why it bends tho??" after an answer about refraction should search for
"why light bends when it passes from air into glass", not for the student's literal
words glued to the previous question. The regex resolver in conversation_context stays
the fallback; this runs only for short follow-ups that lean on the conversation, with a
tight timeout, so it never blocks the answer for long.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import re
from collections import OrderedDict

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("LLM_QUERY_REWRITE", "true").lower() not in ("0", "false", "no")
TIMEOUT_SEC = float(os.environ.get("LLM_QUERY_REWRITE_TIMEOUT_SEC", "1.8"))

_ANAPHOR_RE = re.compile(
    r"\b(it|its|this|that|these|those|they|them|their|he|she|him|her|there|why|how come|"
    r"more|again|another|same|so|then|what about|and|example|instead|which one|the other)\b",
    re.I,
)
_SKIP_RE = re.compile(
    r"^\s*(hi|hello|hey|thanks?|thank you|ok(ay)?|yes|no|yeah|yep|nope|sure|bye|got it|cool)\W*$",
    re.I,
)
_cache: "OrderedDict[str, str]" = OrderedDict()


def needs_rewrite(query: str, history: list[dict] | None) -> bool:
    if not ENABLED or not history:
        return False
    q = (query or "").strip()
    if not q or _SKIP_RE.match(q):
        return False
    words = q.split()
    if len(words) > 14:
        return False
    if not any((t.get("role") or "").lower() == "assistant" and (t.get("content") or "").strip() for t in history):
        return False
    return bool(_ANAPHOR_RE.search(q)) or len(words) <= 4


def _history_block(history: list[dict], max_turns: int = 4, max_chars: int = 500) -> str:
    lines = []
    for t in history[-max_turns:]:
        role = "Student" if (t.get("role") or "").lower() == "user" else "Tutor"
        text = re.sub(r"\s+", " ", (t.get("content") or "")).strip()[:max_chars]
        if text:
            lines.append(f"{role}: {text}")
    return "\n".join(lines)


async def rewrite_followup(
    query: str, history: list[dict] | None, chapter: str = "", *, timeout: float = TIMEOUT_SEC
) -> str | None:
    """Standalone search query, or None to keep the heuristic one."""
    if not needs_rewrite(query, history):
        return None
    convo = _history_block(history or [])
    key = hashlib.sha1(f"{chapter}|{convo}|{query}".encode("utf-8", "ignore")).hexdigest()
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    messages = [
        {
            "role": "system",
            "content": (
                "You turn a student's follow-up message into ONE standalone search query for "
                "their school textbook. Resolve words like it/this/that/they from the conversation. "
                "Keep the student's intent (why / how / example / difference / definition). "
                "Use textbook vocabulary. Output only the query, max 20 words, no quotes, no answer."
            ),
        },
        {
            "role": "user",
            "content": f"Chapter: {chapter or 'unknown'}\n\nConversation:\n{convo}\n\nFollow-up: {query.strip()}\n\nSearch query:",
        },
    ]
    try:
        from app.services import llm_client

        text = await asyncio.wait_for(
            llm_client.complete(messages, feature="chat", max_tokens=48, temperature=0.0, timeout=timeout),
            timeout=timeout,
        )
    except Exception as exc:
        logger.debug("[REWRITE] skipped: %s", exc)
        return None
    line = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip().splitlines()
    out = (line[0] if line else "").strip().strip('"').strip()
    if not out or len(out) > 200 or len(out.split()) > 30:
        return None
    _cache[key] = out
    while len(_cache) > 2000:
        _cache.popitem(last=False)
    logger.info("[REWRITE] %r -> %r", query[:80], out[:120])
    return out
