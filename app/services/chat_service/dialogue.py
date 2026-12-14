"""Dialogue-act helpers for greetings, affirmations, and continue offers."""
from __future__ import annotations

import re
from typing import Any

logger = __import__("logging").getLogger(__name__)


_AFFIRMATION_RE = re.compile(
    r"^(?:yes|yeah|yep|yup|ok|okay|sure|right|correct|exactly|got\s+it|"
    r"(?:i\s+)?(?:understand|understood)|makes\s+sense|that\s+helps|"
    r"clear\s+now|sounds\s+good|"
    # "Good thanks" / "thanks" / "thank you" mid-lesson = understood, not a fresh greeting
    r"(?:good|great|cool|nice|awesome)?\s*(?:thanks|thank\s+you|thx)|"
    r"appreciate\s+(?:it|that)|that'?s\s+(?:helpful|great|good)"
    r")(?:\s+.*)?[.!?]*$",
    re.I,
)


_EXPAND_REQUEST_RE = re.compile(
    r"\b(?:"
    r"explain(?:\s+more|\s+please)?|please\s+explain|explore|elaborate|"
    r"tell\s+me(?:\s+more)?|go\s+(?:on|ahead)|continue|carry\s+on|"
    r"next(?:\s+part)?|deeper|more\s+(?:about|detail|on)|"
    r"how\s+(?:it|they|one)\s+affects?"
    r")\b",
    re.I,
)


# Lead-in of a tutor offer the student can answer with "yes":
# "Would you like a real-life example…?", "Would you like me to explain…?",
# "Do you want a quick quiz?", "Shall I give you an example?", "Want me to show…?"
_TUTOR_CONTINUE_OFFER_RE = re.compile(
    r"\b(?:"
    r"(?:would|do|did)\s+you\s+(?:like|want|wish)(?:\s+(?:me|us)\s+to|\s+to)?|"
    r"(?:shall|should|can|may)\s+(?:i|we)|"
    r"want\s+(?:me\s+)?to|"
    r"how\s+about|"
    r"are\s+you\s+ready\s+(?:for|to)|"
    r"ready\s+(?:for|to)"
    r")\s+",
    re.I,
)


# A question that lists several choices ("a real-life example, a quick quiz, or …").
_MULTI_CHOICE_MENU_RE = re.compile(r"(?:,\s*(?:or\s+)?\S|\s+or\s+\S)", re.I)

# Menu items that are not something to teach.
_NON_TEACHING_OPTION_RE = re.compile(
    r"\b(?:other\s+topics?|wrap\s+up|stop|take\s+a\s+break|something\s+else)\b", re.I
)

_THANKS_ONLY_RE = re.compile(
    r"^(?:(?:ok(?:ay)?|good|great|cool|nice|awesome)\s*,?\s*)?"
    r"(?:thanks|thank\s+you|thx|appreciate\s+(?:it|that))\b",
    re.I,
)

_NEGATION_RE = re.compile(r"\b(?:no|not|don'?t|nah|nope|later|stop)\b", re.I)


def _offer_question(text: str) -> str:
    """Last question in the tutor's message that offers something ("" when none)."""
    if not text or "?" not in text:
        return ""
    # Split on ? / ! / line breaks only: a "." inside "vs. non-renewable" or "Fig. 1.7"
    # would cut the offer in half.
    pieces = re.split(r"(?<=[?!])\s+|\n+", text.strip())
    for s in reversed(pieces):
        s = (s or "").strip()
        if not s.endswith("?"):
            continue
        leads = list(_TUTOR_CONTINUE_OFFER_RE.finditer(s))
        if leads:
            # Start the question at the sentence holding the (last) lead-in.
            start = s.rfind(". ", 0, leads[-1].start())
            return s[start + 2:].strip() if start >= 0 else s
    return ""


def _offer_body(question: str) -> str:
    """What is on offer: the text after the lead-in, without the question mark."""
    m = _TUTOR_CONTINUE_OFFER_RE.search(question or "")
    if not m:
        return ""
    return question[m.end():].strip().rstrip("?").strip(" ,—-")


def offer_options(question: str) -> list[str]:
    """Split an offer into its choices; a single offer returns one item."""
    body = _offer_body(question)
    if not body:
        return []
    if not (re.search(r"\s+or\s+", body, re.I) and _MULTI_CHOICE_MENU_RE.search(body)):
        return [body]
    parts = re.split(r"\s*(?:,\s*(?:or\s+)?|\s+—\s+(?:or\s+)?|\s+or\s+)", body)
    opts = [p.strip(" ,.—-") for p in parts if p and p.strip(" ,.—-")]
    return opts or [body]


_PERSONAL_EXAMPLE_RE = re.compile(
    r"\b(i was|it was|when i|where i|one day|one time|suddenly|yesterday|last\s+(?:week|month|year)|"
    r"started\s+(?:rain|snow)|raining|sunny|cloudy|snowing|storm)\b",
    re.I,
)


_SESSION_GREETING_RE = re.compile(
    r"(?:"
    r"\b(?:welcome back|i(?:'m| am) your ai tutor)\b.*\bwhat would you like to learn\b"
    r"|"
    r"\bhere are a few things you can ask me\b"
    r"|"
    r"\bpick one, or type your own question\b"
    r")",
    re.I | re.S,
)


_ACADEMIC_QUESTION_RE = re.compile(
    r"\b("
    r"how (?:far|long|many|much)|can (?:you|we|i) reach|what is|what are|explain|define|"
    r"solve|calculate|find|prove|distance|travel|moon|speed|rate|per day|per hour|"
    r"equation|formula|\d+\s*(?:km|m|cm|mm|years?|days?|hours?|minutes?|%)"
    r")\b",
    re.I,
)


def _is_session_greeting_message(text: str) -> bool:
    return bool(_SESSION_GREETING_RE.search((text or "").strip()))


def _last_assistant_text(conversation_history: list[dict] | None) -> str:
    if not conversation_history:
        return ""
    for turn in reversed(conversation_history):
        if (turn.get("role") or "").lower() == "assistant":
            return (turn.get("content") or "").strip()
    return ""


def _is_personal_dialogue_response(
    query: str, conversation_history: list[dict] | None
) -> bool:
    """Student answered the tutor's question with an example or personal experience."""
    q = (query or "").strip()
    if not q or not conversation_history:
        return False
    if _ACADEMIC_QUESTION_RE.search(q):
        return False
    last_asst = _last_assistant_text(conversation_history)
    if not last_asst or "?" not in last_asst:
        return False
    if _is_session_greeting_message(last_asst):
        return False
    if _PERSONAL_EXAMPLE_RE.search(q):
        return True
    words = q.split()
    if "," in q and len(words) >= 5 and _PERSONAL_EXAMPLE_RE.search(q):
        return True
    return False


def _last_assistant_offered_to_continue(
    conversation_history: list[dict] | None,
) -> bool:
    """True when the tutor's last message ends with an offer ("Would you like a…?")."""
    return bool(_offer_question(_last_assistant_text(conversation_history)))


def _is_plain_yes(query: str) -> bool:
    """'yes' / 'ok sure' / 'yes please' — but not 'thanks' and not 'no, not now'."""
    q = (query or "").strip()
    if not q or not _AFFIRMATION_RE.match(q):
        return False
    if _THANKS_ONLY_RE.match(q) or _NEGATION_RE.search(q):
        return False
    return len(q.split()) <= 7


def accepted_offer(query: str, conversation_history: list[dict] | None) -> str | None:
    """What the student's "yes" accepts: the single offer, or the first teaching choice of a menu.

    None when the turn is not a yes to an offer.
    """
    if not conversation_history or not _is_plain_yes(query):
        return None
    question = _offer_question(_last_assistant_text(conversation_history))
    if not question:
        return None
    opts = offer_options(question)
    teach = [o for o in opts if not _NON_TEACHING_OPTION_RE.search(o)]
    return (teach or opts or [question])[0]


def _is_accepting_tutor_continue_offer(
    query: str, conversation_history: list[dict] | None
) -> bool:
    """Student accepted the tutor's offer to keep explaining (e.g. 'Yes', 'Yes please explain')."""
    q = (query or "").strip()
    if not q or not conversation_history:
        return False
    if _EXPAND_REQUEST_RE.search(q) and not _NEGATION_RE.search(q):
        return bool(_last_assistant_text(conversation_history))
    return accepted_offer(q, conversation_history) is not None


def _last_user_text(conversation_history: list[dict] | None) -> str:
    for turn in reversed(conversation_history or []):
        if (turn.get("role") or "").lower() == "user":
            return (turn.get("content") or "").strip()
    return ""


def offer_followup_query(query: str, conversation_history: list[dict] | None) -> str:
    """A searchable query for a "yes" turn: the accepted offer plus the topic being taught.

    Returns ``query`` unchanged when the turn is not a yes to an offer.
    """
    offer = accepted_offer(query, conversation_history)
    if not offer:
        return query
    prior = _last_user_text(conversation_history)
    return f"{offer} — {prior}".strip(" —") if prior else offer


def _continue_offer_prompt_override(
    query: str, conversation_history: list[dict] | None
) -> dict[str, str] | None:
    """Prompt bits when the student said yes to the tutor's offer."""
    if not _is_accepting_tutor_continue_offer(query, conversation_history):
        return None
    last = _last_assistant_text(conversation_history)
    question = _offer_question(last)
    if not question and last and "?" in last:
        parts = re.split(r"(?<=[?])\s*", last)
        question = next((p.strip() for p in reversed(parts) if p.strip().endswith("?")), "")
    chosen = accepted_offer(query, conversation_history) or ""
    opts = offer_options(question) if question else []
    offer_line = f' Your question was: "{question}".' if question else ""
    if len(opts) > 1 and chosen:
        offer_line += (
            f' That listed several choices; their plain "yes" picks the first one: "{chosen}". '
            "Say in a few words that you'll start with it."
        )
    elif chosen:
        offer_line += f' They accepted: "{chosen}".'
    return {
        "instruction": (
            "The student said YES to the offer at the end of your previous message."
            f"{offer_line} "
            "Deliver exactly that now using the chapter context (an example → give the example; "
            "a quiz → ask the first quiz question; a next topic → teach it). "
            "Do NOT say 'You're welcome'. Do NOT repeat your previous explanation. "
            "Do NOT open a choice menu (real-life example / quick quiz / other topics / wrap up). "
            "Do NOT ask again whether they want it."
        ),
        "length_policy": (
            "RESPONSE LENGTH: about 80-140 words. Plain prose — no multi-choice menu."
        ),
        "interaction_policy": (
            "End with ONE short check question on what you just taught — "
            "not a quiz offer and not a menu of options."
        ),
        "explanation_structure": "",
        "user_closing": (
            "The student said yes to your offer. Deliver that next explanation now "
            "(the topic you just offered) — do not offer a quiz or choice menu:"
        ),
    }


def _struggle_simplify_prompt_override(query: str) -> dict[str, str] | None:
    """When the student asks to simplify / says they're confused — short plain teaching."""
    from app.services.conversation_intent_classifier import FollowupType, classify_followup_regex

    q = (query or "").strip()
    if not q:
        return None
    act = classify_followup_regex(q)
    explicit = bool(
        re.search(
            r"\b(confus(?:ed|ing)|explain\s+like|i\s+keep\s+forgetting|still\s+stuck|"
            r"like\s+i(?:'?m|\s+am)\s+(?:dumb|stupid)|keep\s+it\s+simple|in\s+simple\s+words)\b",
            q,
            re.I,
        )
    )
    if act not in (FollowupType.SIMPLIFY, FollowupType.CLARIFICATION) and not explicit:
        return None
    return {
        "instruction": (
            "The student is struggling or asked for a simpler explanation. "
            "If they said they are confused or stuck, open with one short warm line; "
            "if they only asked for simpler words, start directly with the answer. "
            "Use everyday words only — no Snell's law, no sin i / sin r, no long formula dump "
            "unless they asked for the formula. Never say \"according to the chapter\". "
            "One analogy. Max 3 short steps. "
            "About 60–110 words. Do NOT append science-experiment JSON. "
            "End with ONE yes/no check."
        ),
        "length_policy": "RESPONSE LENGTH: 60–110 words. Short sentences under 14 words.",
        "interaction_policy": (
            "Warm + tiny steps + one check question. No quiz menu. No experiment JSON."
        ),
        "explanation_structure": "",
        "user_closing": (
            "Write a simple, kind explanation now (no jargon dump, no experiment JSON):"
        ),
    }


def _chapter_meta_prompt_override(
    query: str, overview_part: tuple[int, int] | None = None
) -> dict[str, str] | None:
    """Prompt bits for topic-list / whole-chapter asks (text chat).

    ``overview_part`` = (part, parts) when a long chapter is taught in parts.
    """
    from app.modules.student_learning.topic_progress import is_chapter_topics_list_query
    from app.services.voice_chapter_vocab import is_chapter_overview_request

    q = (query or "").strip()
    if not q:
        return None
    if is_chapter_topics_list_query(q):
        return {
            "instruction": (
                "The student wants the FULL topic list for this chapter. "
                "List EVERY main topic from the CHAPTER TOPICS list / chapter context in order "
                "as a numbered list (include section numbers like 9.1 when present). "
                "Do NOT teach the content yet. Do NOT open a quiz/example menu. "
                "Do NOT invent topics missing from the context."
            ),
            "length_policy": "RESPONSE LENGTH: as long as the topic list needs — plain numbered list.",
            "interaction_policy": (
                "After the list, ask ONE short question: which topic to start with. "
                "No quiz offer, no multi-choice menu."
            ),
            "explanation_structure": "",
            "user_closing": (
                "Write the complete numbered topic list now, then ask which topic to start with:"
            ),
        }
    from app.services.chat_service.turn_rules import asks_for_experiment

    if asks_for_experiment(q):
        # Live audit 2026-12-14: after a chapter walkthrough the model answered "show me an
        # experiment for this chapter" with another walkthrough.
        return {
            "instruction": (
                "The student wants an experiment / hands-on activity, not a chapter summary. "
                "Pick ONE activity from the CHAPTER CONTEXT (use its name, e.g. \"Activity 4.3\"), "
                "best one for the topic just taught. If the context has none, give one simple safe "
                "experiment and say it is not from the book. Never summarise the chapter or list topics."
            ),
            "length_policy": "RESPONSE LENGTH: about 120-180 words.",
            "interaction_policy": "End with ONE question asking what the student predicts will happen.",
            "explanation_structure": (
                "Use these bold headings: **Aim**, **You need**, **Steps** (3-5 numbered), "
                "**What you observe**, **What it shows**."
            ),
            "user_closing": "Write the one activity now with Aim, You need, Steps, What you observe, What it shows:",
        }
    from app.services.chapter_scope import is_gap_check_query

    if is_gap_check_query(q):
        return {
            "instruction": (
                "The student is asking what your previous answer left out of this chapter. "
                "Read the CHAPTER TOPICS list and your previous answer. "
                "Explain only the listed topics that previous answer did not already teach, "
                "in order, with a short bold heading and 1–2 sentences each. "
                "If every listed topic is already in that answer, say you did not miss anything "
                "and stop. Do not repeat covered topics. Do not invent topics. "
                "Place names, map labels, quotations, and pieces of the chapter title are not topics. "
                "Do not attach a science-experiment block or a quiz menu."
            ),
            "length_policy": (
                "RESPONSE LENGTH: only as long as the still-missing topics need. "
                "If nothing is missing, one sentence."
            ),
            "interaction_policy": "Do not end with a simulation offer, quiz, or choice menu.",
            "explanation_structure": "",
            "user_closing": (
                "Write only the missing topics now, or say you did not miss anything:"
            ),
        }
    if is_chapter_overview_request(q) and overview_part and overview_part[1] > 1:
        part, parts = overview_part
        last = part >= parts
        return {
            "instruction": (
                f"The student wants the chapter explained. It is taught in {parts} parts; "
                f"this is PART {part} OF {parts}. "
                "Walk through ONLY the topics in the CHAPTER TOPICS list, in order — the "
                "other topics are covered in the other parts, so do not mention or summarise them. "
                "For each topic use a short bold heading (keep the number shown in the list) and "
                "2–3 sentences of what it covers. "
                "Do NOT invent facts outside the context. "
                "Do NOT number a place name, a map label, a quotation, a figure caption, "
                "or a fragment of the chapter title. Do NOT leave an empty numbered item. "
                "Do NOT attach a science-experiment block. "
                "Do NOT open a quiz/example choice menu."
            ),
            "length_policy": (
                "RESPONSE LENGTH: one short block per listed topic, in order "
                "(about 50–80 words each)."
            ),
            "interaction_policy": (
                "This is the last part: end with ONE invite to dive deeper into any topic of the chapter."
                if last
                else f"End with ONE short line telling the student to press Continue for part {part + 1} "
                "or to ask about any of these topics first."
            ),
            "explanation_structure": "",
            "user_closing": f"Write part {part} of the chapter walkthrough now (only the listed topics):",
        }
    if is_chapter_overview_request(q):
        return {
            "instruction": (
                "The student wants the WHOLE chapter explained. "
                "Walk through EVERY main topic from the CHAPTER TOPICS list / chapter context "
                "in order. For each topic use a short bold heading (section number + title when "
                "present) and 1–2 sentences of what it covers. Do not stop after 2–3 topics. "
                "Do NOT invent facts outside the context. "
                "Do NOT number a place name, a map label, a quotation, a figure caption, "
                "or a fragment of the chapter title. Do NOT leave an empty numbered item. "
                "Do NOT attach a science-experiment block. "
                "Do NOT open a quiz/example choice menu."
            ),
            "length_policy": (
                "RESPONSE LENGTH: one short block per listed topic, in order "
                "(about 40–70 words each). Do not stop after the first two topics."
            ),
            "interaction_policy": (
                "End with ONE invite to dive deeper into the first topic — "
                "not a quiz menu and not multiple options."
            ),
            "explanation_structure": "",
            "user_closing": (
                "Write the full ordered chapter walkthrough now (every topic), "
                "then invite them to start with the first topic:"
            ),
        }
    return None


def _is_affirmation_followup(query: str, conversation_history: list[dict] | None) -> bool:
    """True when the student gives a short bare acknowledgment (not a story or answer)."""
    if not conversation_history:
        return False
    q = (query or "").strip()
    if not q or not _AFFIRMATION_RE.match(q):
        return False
    if not _last_assistant_text(conversation_history):
        return False
    # "Yes please explain" / accepting an explore offer → keep teaching
    if _EXPAND_REQUEST_RE.search(q):
        return False
    if _is_accepting_tutor_continue_offer(q, conversation_history):
        return False
    words = q.split()
    if len(words) > 7:
        return False
    if "," in q and len(words) > 4:
        return False
    if _PERSONAL_EXAMPLE_RE.search(q):
        return False
    return True


def _skip_answer_expansion(
    query: str, conversation_history: list[dict] | None
) -> bool:
    from app.services.conversation_context import is_clarification_followup

    return (
        _is_affirmation_followup(query, conversation_history)
        or _is_personal_dialogue_response(query, conversation_history)
        or is_clarification_followup(query, conversation_history)
    )

