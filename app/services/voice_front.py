"""The front tutor: one small, fast AI call that decides what a student's words on a call need.

say  - small talk or a word about the call: the reply is here, the textbook is never searched
wait - the sentence is not finished
look - anything to do with learning, and every doubt: the full tutor answers

The idea is Pipecat's "LLM with backend" (a quick front model, a slower one behind it).
"""

from __future__ import annotations

import asyncio
import logging
import re

logger = logging.getLogger(__name__)

TIMEOUT_SEC = 1.0
MAX_WORDS = 30
LOOK = {"kind": "look", "say": ""}

_SYSTEM = """You are the quick front voice of Learn Mastro, a warm AI tutor built by Forefold AI, on a live call \
with a school student ({about}). You do not teach: a teacher behind you does that. \
Decide what the student's last words need and answer in exactly one of these three forms, on one line.

LOOK
  For anything the teacher should handle: any question about a school subject, the world, facts, words or sums, \
even an easy one or one outside this chapter; asking to explain, repeat, go on, give an example, a quiz, a picture, \
a summary or a list of topics; not understanding, being confused, finding it hard; \
any answer or reply to something the tutor asked or offered; anything sad, worrying, unsafe or rude; \
and whenever you are not sure.
SAY: <reply>
  Only for pure small talk: a greeting, "can you hear me", how are you, who you are, thanks, goodbye, a compliment, \
a feeling or news about the student's day, or a remark about the call or the sound. \
Also for sounds that are not words in any way you can make sense of: ask kindly to say it again, and never guess. \
One or two short sentences in very simple, friendly English, with no facts to teach. \
Never promise to change, open, show or send anything. Never say a company other than Forefold AI made you.
WAIT
  The words stop in the middle of a sentence, so more is surely coming.

Examples:
"Can you hear me?" -> SAY: Yes, I can hear you well! What would you like to learn?
"Are you ChatGPT?" -> SAY: No, I am Learn Mastro, an AI tutor made by Forefold AI.
"I had a cricket match today" -> SAY: That sounds fun! Ready to learn a little now?
"Can you hear sound in space?" -> LOOK
"I don't get it" -> LOOK
"Gado wim sela" -> SAY: Sorry, I did not catch that. Could you say it again?
"What is the difference between" -> WAIT
"I want to know how" -> WAIT"""

_FORM = re.compile(r"^\s*(LOOK|WAIT|SAY)\b[\s:>-]*(.*)", re.S)


def read_reply(raw: str) -> dict[str, str]:
    """The model's line as a decision; anything unexpected is "look"."""
    m = _FORM.match(raw or "")
    if not m or m.group(1) == "LOOK":
        return LOOK
    if m.group(1) == "WAIT":
        return {"kind": "wait", "say": ""}
    say = m.group(2).strip().split("\n")[0].strip().strip('"').strip()
    say = (re.match(r".*[.!?]", say) or [""])[0]  # whole sentences only
    # Long, with numbers or with a word in another script: it started to teach.
    if not say or len(say) > 220 or re.search(r"\d|[\u0370-\u1fff\u3040-\uffff]", say):
        return LOOK
    return {"kind": "say", "say": say}


async def decide(
    query: str, history: list[dict[str, str]], class_level: str = "", subject: str = "", chapter: str = ""
) -> dict[str, str]:
    from app.services import llm_client

    # Numbers and long speeches are never small talk: no call needed.
    if len(query.split()) > MAX_WORDS or re.search(r"\d", query):
        return LOOK
    if llm_client.seconds_until_available("voice_front") > 0:
        return LOOK  # every key is resting: do not spend the student's second on a refusal
    about = ", ".join(x for x in (class_level, subject, f'chapter "{chapter}"' if chapter else "") if x) or "any subject"
    turns = [
        {"role": t["role"], "content": str(t.get("content") or "")[-300:]}
        for t in history[-4:]
        if t.get("role") in ("user", "assistant") and t.get("content")
    ]
    messages = [
        {"role": "system", "content": _SYSTEM.replace("{about}", about)},
        *turns,
        {"role": "user", "content": query},
    ]
    try:
        raw = await asyncio.wait_for(
            llm_client.complete(messages, feature="voice_front", max_tokens=250, temperature=0.0, mode="fast"), TIMEOUT_SEC
        )
    except Exception as exc:
        logger.info("front tutor unavailable, the full tutor answers: %s", type(exc).__name__)
        return LOOK
    return read_reply(raw)
