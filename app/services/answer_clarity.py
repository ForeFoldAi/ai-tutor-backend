"""Can the student follow this answer? Rules for writing it, and a check after it is written.

The chat prompt always asked for simple words, but nothing looked at the result: a Class 8
student got 25-word sentences and "energetically difficult". ``clear_rules`` is one short way of
explaining for chat and voice; ``unclear`` measures an answer; ``clear_answer`` has a hard one
rewritten once, and keeps the first version unless the new one is simpler with the same facts.
"""

from __future__ import annotations

import logging
import os
import re

logger = logging.getLogger(__name__)

# Bookish words a Class 6-10 student may not know; fine only when explained on the spot.
_BOOKISH_RE = re.compile(
    r"\b(primarily|energetically|locational|livelihoods?|resilien\w*|persisten\w*|compress\w*|"
    r"diverg\w*|converg\w*|mirrored|attain\w*|enhanc\w*|comprehensive\w*|multifaceted|pivotal|"
    r"profound\w*|intricate\w*|underscor\w*|foster\w*|encompass\w*|notabl[ey]|whereby|thereby|"
    r"hence|furthermore|moreover|albeit|configuration|autonom\w*|perpetuat\w*|culminat\w*|"
    r"exacerbat\w*|mitigat\w*|paramount|correlat\w*|disparit\w*|influx|symboli[sz]\w*|parallels)\b",
    re.I,
)
_MATH_RE = re.compile(r"\$\$.+?\$\$|\$[^$\n]+\$|\\\[.+?\\\]|\\\(.+?\\\)", re.S)


# Below this many words a sentence, facts are only listed, not joined into a reason.
_CHOPPY = 7.5


def _class_no(class_level: str) -> int:
    m = re.search(r"\d+", class_level or "")
    return int(m.group(0)) if m else 8


def _limits(class_level: str) -> tuple[int, int]:
    """(average, longest) words in a sentence."""
    n = _class_no(class_level)
    return (12, 18) if n <= 5 else (15, 22) if n <= 8 else (17, 25)


# Client's rule (2027-01-01): every answer must be easy enough for a small child, in every class.
# One text for chapter chat, voice and Ask AI Tutor, so they cannot drift apart.
CHILD_SIMPLE = (
    "TALK SO A SMALL CHILD UNDERSTANDS (style, in every class; never at the cost of a correct fact):\n"
    "- Very simple English. Short, common words: \"use\", not \"utilise\"; \"slows down\", not \"decelerates\".\n"
    "- Say the answer first, in one short sentence.\n"
    "- Sentences of 6 to 12 words, one idea in each, joined with because, so or but.\n"
    "- Show it with one thing a child can see or touch (a dice, a ball, a roti), then give the idea its name.\n"
    "- Keep the book's subject words, because exams use them, but say right away what each one means.\n"
    "- Go from what the student already said or knows to the new idea, one small step at a time.\n"
    "- \"What is it?\" or \"I don't get it\" needs the idea in words. Give a formula or a sum only if asked for one.\n"
    "- Simple, never babyish: do not say it is easy, and do not talk down to older students."
)


def clear_rules(class_level: str = "", *, voice: bool = False) -> str:
    if voice:  # a spoken prompt is short of room: the book's passages matter more
        return CHILD_SIMPLE + (
            "\n- Speak it as connected talk: the answer, the reason, the example, "
            "inside the word limit. Not a string of tiny sentences: \"Rough floors have more bumps, so the box "
            "is harder to push\", not \"Rough floors have bumps. The box is hard to push.\""
        )
    return (
        CHILD_SIMPLE + "\n"
        "- Write 2 or 3 short paragraphs: the answer, the reason, the example. Bullets only when the student "
        "asks for a list. Never one sentence per line, and not a string of tiny facts.\n"
        "- Explain the one or two ideas that answer the question. Leave other facts out.\n"
        "- WHY means each step causes the next, with no step skipped between cause and result.\n"
        "MODEL (copy its way of explaining, never its topic): \"Wet clothes dry faster on a windy day. This is "
        "because the wind takes the wet air away. Water leaves the cloth and goes into the air. Soon that air is "
        "full of water, so it cannot take more. Wind brings new dry air, and dry air can take more water. Think "
        "of two wet shirts. One is in a closed room and one is on a windy terrace. The terrace shirt dries first. "
        "Water going into the air like this is called evaporation.\""
    )


def _sentences(text: str) -> list[str]:
    body = _MATH_RE.sub(" x ", re.sub(r"```.*?```", " ", text or "", flags=re.S))
    body = re.sub(r"\*\*|__|^[#>\-*\s]+", "", body, flags=re.M)
    return [s for s in re.split(r"(?<=[.!?:])\s+|\n+", body) if len(s.split()) > 1]


def _hard_words(text: str) -> list[str]:
    from app.services.topic_lesson import _HARD_RE

    out: list[str] = []
    for rx in (_BOOKISH_RE, _HARD_RE):
        for m in rx.finditer(text or ""):
            word, after = m.group(0).lower(), (text or "")[m.end() : m.end() + 160]
            here = re.match(r"[\s*]*(?:\w+\s+)?,?\s*(?:which means|meaning|means|that is|is|are|\()", after, re.I)
            later = re.search(rf"\b{re.escape(word[:5])}\w*\W+(?:\w+\W+)?(?:means|is|are)\b", after, re.I)
            if not here and not later and word not in out:
                out.append(word)
    return out


def unclear(text: str, class_level: str = "") -> list[str]:
    """Why this answer is hard to follow; empty when it is fine."""
    if _class_no(class_level) >= 11:
        return []
    lengths = [len(s.split()) for s in _sentences(text)]
    if not lengths:
        return []
    avg_max, longest_max = _limits(class_level)
    why = []
    avg = sum(lengths) / len(lengths)
    if avg > avg_max:
        why.append(f"sentences are {avg:.0f} words long on average (at most {avg_max})")
    long = [n for n in lengths if n > longest_max]
    if long:
        why.append(f"{len(long)} sentence(s) longer than {longest_max} words")
    if len(lengths) >= 6 and avg < _CHOPPY:
        why.append("a string of tiny facts that are not joined to each other")
    hard = _hard_words(text)
    if hard:
        why.append("words not explained: " + ", ".join(hard[:6]))
    return why


def _hardness(text: str, class_level: str) -> float:
    lengths = [len(s.split()) for s in _sentences(text)] or [0]
    longest_max = _limits(class_level)[1]
    avg = sum(lengths) / len(lengths)
    return (
        # Very short sentences are as hard to learn from as long ones.
        avg + 4 * max(0.0, _CHOPPY + 1 - avg)
        + 3 * sum(n > longest_max for n in lengths)
        + 2 * len(_hard_words(text))
    )


def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:[.,]\d+)?", text or ""))


def _names(text: str) -> set[str]:
    """Capitalised words inside a sentence: people, places, terms."""
    return set(re.findall(r"(?<=[a-z,;] )[A-Z][a-z]{2,}", re.sub(r"\*\*", "", text or "")))


def same_facts(before: str, after: str) -> bool:
    if not (after or "").strip():
        return False
    if _numbers(before) != _numbers(after):
        return False
    if any(name not in after for name in _names(before)):
        return False
    if any(name.lower() not in before.lower() for name in _names(after)):
        return False
    if sorted(_MATH_RE.findall(before)) != sorted(_MATH_RE.findall(after)):
        return False
    b, a = len(before.split()), len(after.split())
    return 0.6 * b <= a <= 1.7 * b + 10


_REWRITE = """You make a tutor's answer for {level} so easy that a small child can follow it. The facts are already right.
Rewrite it so the student understands on the first reading and could repeat it in class.
- Very simple English a small child knows. Sentences of 6 to 12 words, joined with because, so, but. Never
  write a string of tiny facts, and never put each sentence on its own line.
- Everyday words. Explain a subject word right where it is first used.
- Join each reason to its result with a small step. Skip nothing.
- Keep every fact, name, number, formula and $...$ exactly. Add no new fact, name, number or example.
- Keep the layout (paragraphs, bold labels, bullets) and the question at the end.
Reply with the rewritten answer only."""


async def clear_answer(answer: str, class_level: str = "") -> str:
    """The answer, rewritten once in simpler words when it is hard to follow. Never worse, never raises."""
    if os.environ.get("ANSWER_CLARITY", "1").strip().lower() in ("0", "false", "off", "no"):
        return answer
    why = unclear(answer, class_level)
    # Code blocks carry panels, and tables lose their shape in a rewrite.
    if not why or "```" in answer or re.search(r"(?m)^\s*\|", answer):
        return answer
    from app.services import chat_service as cs

    level = f"Class {_class_no(class_level)}"
    try:
        simple = await cs._call_mistral_async(
            [
                {"role": "system", "content": _REWRITE.format(level=level)},
                {"role": "user", "content": f"What is hard in it: {'; '.join(why)}.\n\nANSWER:\n{answer}"},
            ],
            max_tokens=900,
            empty_fallback="",
            temperature=0.2,
        )
    except Exception as exc:
        logger.warning("clear answer rewrite failed: %s", exc)
        return answer
    simple = (simple or "").strip()
    if same_facts(answer, simple) and _hardness(simple, class_level) < _hardness(answer, class_level):
        logger.info("answer simplified (%s)", "; ".join(why))
        return simple
    logger.info("simpler answer not used (%s)", "; ".join(why))
    return answer
