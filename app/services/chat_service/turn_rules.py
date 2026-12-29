"""Per-turn rules shared by the text and voice tutors.

Detects requests the answer-type router can't express (an exact sentence count, a standing
"keep it short", the student posing their own MCQ, "prove it from my textbook", "teach me
something new") and turns them, plus the always-on conduct rules, into one prompt block.
Keep the student-posed / short-answer patterns in sync with
ai-tutor-backend-voice/src/modules/tutor/reply-intent.ts.
"""
from __future__ import annotations

import re

_NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}
_NUM = r"(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten)"

_COUNT_RE = re.compile(
    rf"\b(?:in|within|using|with|into)\s+(?:just\s+|only\s+|exactly\s+)?{_NUM}\s+"
    r"(sentences?|lines?|points?|bullets?|bullet\s+points?)\b",
    re.I,
)

_QUIZ_COUNT_RE = re.compile(
    r"\b(\d{1,2}|one|two|three|four|five|six|seven|eight|nine|ten|a\s+few|a\s+couple\s+of)\s+"
    r"(?:(?:quick|short|simple|small|more|mcq|multiple[\s-]choice|practice)\s+)*(?:questions?|mcqs?)\b",
    re.I,
)

_SHORT_PREFERENCE_RE = re.compile(
    r"\b(?:(?:stop|no\s+more|don'?t|do\s+not|avoid)\s+(?:giving\s+|making\s+|using\s+)?(?:such\s+|so\s+|very\s+)?"
    r"long(?:er)?\s+(?:answers?|replies|explanations?)"
    r"|(?:keep|make)\s+(?:it|them|your\s+answers?)\s+(?:short|shorter|brief)"
    r"|(?:shorter|short|brief)\s+answers?\s+please"
    r"|too\s+long|answers?\s+(?:are|is)\s+(?:too\s+)?long)\b",
    re.I,
)

_STUDENT_POSED_RE = re.compile(
    r"\b(?:true\s+or\s+false|choose\s+(?:the\s+)?(?:best|correct|right)|select\s+all"
    r"|which\s+of\s+(?:the\s+)?(?:following|these|this\s+following)"
    r"|(?:best|correct|right)\s+(?:and\s+correct\s+)?answer"
    r"|i\s+will\s+give\s+(?:you\s+)?(?:the\s+)?options?)\b",
    re.I,
)
_OPTION_TOKEN_RE = re.compile(r"\b(?:option\s+[a-e1-4t]|\(?[a-d]\)|[a-d]\.)\s", re.I)

_CITE_RE = re.compile(
    r"\b(?:prove\s+(?:it|that|this)|(?:from|in)\s+(?:my|the|your)\s+(?:text\s*book|book)"
    r"|where\s+(?:does|is)\s+(?:it|that)\s+(?:say|said|written)|which\s+page|show\s+me\s+where"
    r"|cite\s+(?:it|the))\b",
    re.I,
)
_VISUAL_WORDS_RE = re.compile(r"\b(?:images?|pictures?|figures?|fig\.?|diagrams?|maps?)\b", re.I)

_NEW_CONTENT_RE = re.compile(
    r"\b(?:something\s+new|already\s+know|teach\s+me\s+(?:something\s+)?(?:new|else|more)"
    r"|new\s+(?:thing|topic|fact)|what\s+else)\b",
    re.I,
)


def _to_int(token: str) -> int | None:
    tok = token.strip().lower()
    if tok.isdigit():
        return int(tok)
    if tok.startswith("a few"):
        return 3
    if tok.startswith("a couple"):
        return 2
    return _NUMBER_WORDS.get(tok)


def requested_count(query: str) -> tuple[int, str] | None:
    """("in 3 sentences") -> (3, "sentences"); None when the student set no count."""
    m = _COUNT_RE.search(query or "")
    if not m:
        return None
    n = _to_int(m.group(1))
    if not n:
        return None
    unit = m.group(2).lower()
    unit = "points" if "point" in unit or "bullet" in unit else ("lines" if unit.startswith("line") else "sentences")
    return min(n, 10), unit


def quiz_count(query: str) -> int | None:
    """("ask me 5 questions") -> 5, clamped to 1-10; None when unstated."""
    m = _QUIZ_COUNT_RE.search(query or "")
    if not m:
        return None
    n = _to_int(m.group(1))
    return max(1, min(10, n)) if n else None


def asks_for_short_answers(query: str) -> bool:
    return bool(_SHORT_PREFERENCE_RE.search(query or ""))


def is_student_posed_question(query: str) -> bool:
    """The student is asking their own MCQ / true-false item, not requesting a quiz."""
    q = query or ""
    if _STUDENT_POSED_RE.search(q):
        return True
    return len(_OPTION_TOKEN_RE.findall(q)) >= 2


def is_cite_request(query: str) -> bool:
    q = query or ""
    return bool(_CITE_RE.search(q)) and not _VISUAL_WORDS_RE.search(q)


def wants_new_content(query: str) -> bool:
    return bool(_NEW_CONTENT_RE.search(query or ""))


_COMPLAINT_RE = re.compile(
    r"\b(?:you\s+(?:are|'re)\s+(?:wrong|repeating|not\s+listening|confusing|using\s+difficult)"
    r"|confus(?:ing|e)\s+me|you\s+(?:already|just)\s+(?:said|asked|told)"
    r"|(?:you\s+are\s+)?telling\s+(?:me\s+)?different|let\s+me\s+finish|don'?t\s+wanna\s+answer"
    r"|(?:stop|quit)\s+(?:asking|repeating|giving)|that'?s\s+(?:not\s+what\s+i|wrong)|i\s+didn'?t\s+ask"
    r"|why\s+(?:are|do)\s+you\s+(?:keep|asking|repeating)|this\s+is\s+(?:boring|confusing)"
    r"|(?:don'?t|do\s+not|shouldn'?t|should\s+not)\s+(?:you\s+)?(?:reveal|tell|give|say|show)\s+"
    r"(?:me\s+)?(?:the\s+)?answer|i'?m\s+not\s+(?:supposed|told|meant)\s+to\s+reveal"
    r"|let\s+me\s+(?:try|guess|think)|not\s+told\s+to\s+reveal)\b",
    re.I,
)
_META_REQUEST_RE = re.compile(
    r"\b(?:explain|teach|tell\s+me|what\s+(?:is|are|was|were|does|did)|why|how|who|when|where"
    r"|can\s+you|could\s+you|give\s+me|show\s+me|summari[sz]e|recap|example)\b",
    re.I,
)


def is_complaint(query: str) -> bool:
    return bool(_COMPLAINT_RE.search(query or ""))


_TOPIC_WRAP_RE = re.compile(
    r"^\W*(?:ok(?:ay)?|yes|yeah|great|cool|thanks?|thank you|alright|nice)?[\s,!.]*"
    r"(?:i\s+(?:understood|understand|get it|got it)(?:\s+(?:it|now|this|that))?|got it|understood|"
    r"(?:that|it)(?:'s| is)\s+(?:clear|easy)(?:\s+now)?|makes sense(?:\s+now)?|i(?:'m| am)\s+done(?:\s+with\s+this)?|"
    r"what(?:'s| is)\s+next|next topic|let'?s\s+move\s+on|move on)\b[\s\w,!.]{0,30}$",
    re.I,
)


def is_topic_wrap(query: str) -> bool:
    """'I understood', 'got it, next topic' — the student is closing the current topic."""
    q = (query or "").strip()
    return bool(q) and len(q.split()) <= 10 and bool(_TOPIC_WRAP_RE.search(q))


def is_non_answer(query: str) -> bool:
    """While a quiz is open: the message is a complaint, a request or the student's own question."""
    q = (query or "").strip()
    if not q:
        return True
    if _COMPLAINT_RE.search(q) or is_student_posed_question(q) or asks_for_short_answers(q):
        return True
    return bool(_META_REQUEST_RE.search(q)) and q.rstrip().endswith("?")


_CORE_RULES = """\
TURN RULES (always):
- FALSE STATEMENTS: if the student states something false, correct it kindly in one line (right fact + \
short reason), then continue. A statement is not a quiz answer — never reply "try again" to it.
- RELATED QUESTIONS: close to the chapter's subject but not in the context → one or two accurate \
sentences starting "This isn't in your chapter, but", then link back. A different subject altogether \
→ say it's not in this book and steer back.
- PUSHBACK: if doubted, restate the fact calmly in one line (chapter or general knowledge). If you were \
wrong earlier, say so and correct it. If their teacher said otherwise, ask what the teacher said.
- POSING QUESTIONS: when you ask a check question or puzzle, ask and STOP — never reveal the answer \
in the same turn.
- AMBIGUOUS REFERENTS: "which one?" with no clear referent → ask one short clarifying question.
- SAME PROBLEM: "I couldn't find it", "explain with the formula", "how?", "I don't get it" refer to the \
problem YOU asked last in this conversation — solve THAT problem with ITS numbers (show the formula, put \
the numbers in, one step at a time). Use the chapter context only for the method; never switch to a \
different exercise from it.
- MEMORY: speak as "I" / "we", never "the tutor". Build follow-ups (example, again, simpler) on your \
previous explanation.
- Never say "your chapter covers X" unless the CHAPTER CONTEXT shows X. NEVER say the context, chapter \
or textbook is unavailable."""

_MISHEARD_RULE = """\
- MISHEARD WORDS (speech-to-text): if a word doesn't fit but a chapter word sounds similar \
("terrorists" → territories, "density" → dynasty, "stats" → states), answer the intended word and say \
once "I think you meant ...". Never use it to rephrase a clear sentence."""


_EXPERIMENT_RE = re.compile(
    r"\b(?:experiment|lab|practical|hands[\s-]?on|demonstrat\w*|activity\s+(?:for|on|to|from)|"
    r"(?:show|do|try)\s+(?:me\s+)?(?:an?\s+)?activity)\b",
    re.I,
)


def asks_for_experiment(query: str) -> bool:
    """'Can you show me an experiment or lab for this chapter?'"""
    return bool(_EXPERIMENT_RE.search(query or ""))


_JOKE_RE = re.compile(r"\b(?:tell|say|know)\b.{0,25}\b(?:jokes?|riddles?)\b", re.I)


def build_turn_rules(
    query: str,
    *,
    prefers_short: bool = False,
    explained_points: list[str] | None = None,
    voice: bool = False,
) -> str:
    """Always-on conduct rules plus whatever this message specifically asks for."""
    lines = [_CORE_RULES]
    if voice:
        lines.append(_MISHEARD_RULE)
    count = requested_count(query)
    if count:
        n, unit = count
        lines.append(
            f"- LENGTH (the student's own request, mandatory): exactly {n} {unit}. "
            "No headings, no extra bullets, no question at the end."
        )
    elif prefers_short or asks_for_short_answers(query):
        cap = 40 if voice else 60
        lines.append(
            f"- LENGTH PREFERENCE: the student asked for short answers. Keep this reply under {cap} words, "
            "one idea, no headings, no follow-up question."
        )
    if is_student_posed_question(query):
        lines.append(
            "- STUDENT'S OWN QUESTION: the student posed their own multiple-choice or true/false question. "
            "Answer it directly: name the correct option (or True/False) and give a one-line reason. "
            "Do not start a new quiz and do not grade the student."
        )
    if _JOKE_RE.search(query or "") and len(query.split()) <= 10:
        lines.append(
            "- FRIENDLY BREAK (overrides the chapter-only rules for this reply): tell ONE short, clean, "
            "school-friendly joke or riddle, then one short line inviting the student back to the lesson. "
            "Do not say it is not in the chapter. No headings, no bullets, no chapter summary."
        )
    if is_cite_request(query):
        lines.append(
            "- TEXTBOOK PROOF: quote or closely paraphrase the line(s) from the CHAPTER CONTEXT that support "
            "your previous answer, introduced with \"Your chapter says:\". If the chapter doesn't cover that "
            "fact, say so honestly in one line and restate the fact as general knowledge. Never invent page numbers."
        )
    points = [p for p in (explained_points or []) if p.strip()][-12:]
    if is_topic_wrap(query) and not voice:
        # Phase 4 #22: close a topic with a recap and practice, not just "great!". Chat only — in a
        # voice call "got it" is an acknowledgement and a spoken quiz there would interrupt the flow.
        covered = "; ".join(points[-4:]) if points else "the ideas covered in this conversation"
        lines.append(
            f"- TOPIC RECAP: the student says they've got this topic. Recap the 2–3 key ideas ({covered}) "
            "in a few short lines, then write 2–3 numbered practice questions (1., 2., 3.) of rising "
            "difficulty, without answers. The student's replies will be checked."
        )
    if asks_for_experiment(query):
        lines.append(
            "- EXPERIMENT REQUEST: give ONE activity or experiment from the CHAPTER CONTEXT (name it, e.g. "
            "\"Activity 4.3\"): aim, what you need, 3–5 numbered steps, what you observe, and what it shows. "
            "If the context has no activity, describe one simple safe experiment for the topic just taught "
            "and say it is not from the book. Do NOT summarise the chapter or list its topics."
        )
    if wants_new_content(query):
        known = "; ".join(points) if points else "the ideas already discussed in this conversation"
        lines.append(
            f"- NEW MATERIAL: the student already knows: {known}. Teach ONE named idea from the CHAPTER CONTEXT "
            "(a ruler, kingdom, event or term) that is not in that list, with a fresh example. Do not repeat "
            "an earlier example and do not drift to topics outside the chapter."
        )
    elif points:
        lines.append(
            f"- ALREADY EXPLAINED this session: {'; '.join(points)}. If you return to one, use a new example "
            "or angle instead of repeating."
        )
    return "\n".join(lines)
