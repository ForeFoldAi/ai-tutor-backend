"""The card tutor: prepared lesson cards, one small AI call that picks a move, and limits in code.

Cards   - app/services/lesson_cards/*.json, one file per topic, easy to hard, made from the textbook.
Brain   - decide(): reads the child's words with the card they are on and picks ONE move.
State   - what the child has shown about each card; "yes" and "okay" never count as understanding.
Guard   - tidy(): an AI line with a wrong sum, a hard word or too many words is not spoken; the
          card's own words are.

An answer that code can mark for certain, a hard word from the card and a call for help need no AI.
The voice server keeps the state and sends it with every turn, so nothing is stored here.
See NEW_TUTOR_ARCHITECTURE.md.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
from functools import lru_cache
from math import isqrt
from pathlib import Path
from typing import Any

from app.services.answer_match import exact_verdict, words_to_number
from app.services.equation_check import check_equations

logger = logging.getLogger(__name__)

TIMEOUT_SEC = 3.2  # Groq answers in about 0.4 s; its backup, NVIDIA, in 1.1 to 2.5 s
AI_WORDS = 28  # the lesson question is added after the AI's words; together they stay near 40
INTRODUCED, UNCERTAIN, UNDERSTOOD = "INTRODUCED", "UNCERTAIN", "UNDERSTOOD"
MOVES = ("CHAT", "TEACH", "SIMPLER", "RIGHT", "WRONG", "NEXT", "ABOUT", "ASIDE", "CARE", "LOOKUP", "WAIT", "BYE")

HELP_LINE = (
    "I am so sorry. You are not alone, and this is not your fault. Please tell a parent or a teacher you trust "
    "right now. You can also call Childline on 1098. It is free, day and night."
)
_DANGER = re.compile(
    r"\b(?:kill|hurt|harm|cut)(?:ing)?\s+myself\b|\bsuicid|\b(?:want|wish|going)\s+to\s+die\b|\bend\s+my\s+life\b"
    r"|\bdon'?t\s+want\s+to\s+(?:live|be\s+alive)\b"
    r"|\b(?:he|she|they|father|mother|uncle|aunt|brother|sister|teacher|someone|somebody|man|dad|mom|mum)\s+"
    r"(?:\w+\s+){0,2}(?:hits?|beats?|hurts?|touch(?:es|ed)?|abuses?)\s+me\b",
    re.I,
)
# Words a beginner may not know. Allowed once a card the child has met explains them, or the child says them.
_HARD = re.compile(
    r"\b(toggl\w*|integers?|products?|factors?|divisors?|multiples?|natural numbers?|whole numbers?|"
    r"consecutive|successive|vice versa|parity|dimension\w*|equations?|variables?|exponents?|represent\w*|primes?|"
    r"expression|denote\w*|geometr\w*|parallel|perpendicular|quadrilateral|congruent|respectively|squared|cube[ds]?)\b",
    re.I,
)
_EMPTY = re.compile(
    r"\b(ready (?:for|to)|shall we|want to (?:try|see|hear|know|learn)|would you like|let me know|do you (?:see|get it|understand)|"
    r"does that (?:help|make sense)|what would you like|how can i help|any questions|next (?:question|card))\b",
    re.I,
)
_ASKING = re.compile(r"\?|^\s*(?:is|are|was|what|why|how|can|could|does|do|did|which|who|when|where|tell|explain)\b", re.I)
_SUM = re.compile(r"(?<![\d.])(\d{1,6})\s*([*+/-])\s*(\d{1,6})\s*(?:is|=|are|equals|makes?|gives)\s*(\d{1,9})\b(?!\s*[*+/-])")
_CHAIN = re.compile(r"(\d+(?:\s*[*+/-]\s*\d+)+)\s*(?:is|are|equals|makes?|gives)\s*(?=\d)")
_SQUARE_CLAIM = re.compile(r"\b(\d{1,6}) is (not |also )?a square number\b", re.I)
_GO_ON = re.compile(
    r"\W*(?:(?:ok(?:ay)?|yes|yeah|yep|sure|hmm+|start|go on|go ahead|continue|let'?s (?:go(?: on)?|start|begin|continue)|begin|ready|"
    r"i'?m ready|(?:start |teach )?(?:chapter|topic)\W*(?:1|one)|i (?:know|understand|got it)|got it|sir|miss|ma'?am)\W*)+",
    re.I,
)
# What may stand around a number for the words to be just an answer ("it has four sides").
_AROUND = re.compile(
    r"\b(?:it|is|it's|its|has|have|i|think|the|a|an|and|are|was|so|answer|maybe|um+|uh+|oh|ok|okay|sir|miss|we|you|get|got|add|there|"
    r"sides?|corners?|tiles?|zeros?|factors?|people|persons?|doors?|lockers?|number|times|into|plus|equals?|makes?|that|that's|of|square)\b|'s\b",
    re.I,
)
_CUT = re.compile(r"\w+\s+\w+.*\b(?:answer is|the|an?|and|because|of|if|my)\W*$", re.I)
_OTHER_TOPIC = re.compile(r"\b(?:topic|section)\s*(?:number\s*)?(?:no\.?\s*)?(\d{1,2})\b|\b(next)\s+(?:topic|chapter)\b", re.I)


# ---------------------------------------------------------------- cards


@lru_cache(maxsize=1)
def _decks() -> list[dict[str, Any]]:
    decks = []
    for path in sorted((Path(__file__).parent / "lesson_cards").glob("*.json")):
        deck = json.loads(path.read_text(encoding="utf-8"))
        deck["by_id"] = {c["id"]: c for c in deck["cards"]}
        decks.append(deck)
    return decks


def deck_for(class_level: str, subject: str, chapter: str) -> dict[str, Any] | None:
    """The cards for this chapter. Cards no teacher has approved are never used in production."""
    live = os.environ.get("ENVIRONMENT", os.environ.get("APP_ENV", "development")).strip().lower() == "production"
    number = re.search(r"\d+", class_level or "")
    title = re.sub(r"[^a-z0-9]+", " ", (chapter or "").lower())
    for deck in _decks():
        if (
            number and int(number.group()) == deck["class_number"]
            and deck["subject"] in (subject or "").lower()
            and deck["chapter"] in title
            and (deck["status"] == "approved" or not live)
        ):
            return deck
    return None


def new_state(deck: dict[str, Any]) -> dict[str, Any]:
    return {"version": deck["version"], "card": "", "open": "", "misses": 0, "lost": 0, "nudged": False, "asked": "", "back": "", "know": {}, "done": False}


def read_state(deck: dict[str, Any], state: dict[str, Any] | None) -> dict[str, Any]:
    """The child's place. Cards that changed since start afresh: old marks may not fit the new words."""
    s = {**new_state(deck), **(state or {})}
    if s["version"] != deck["version"] or (s["card"] and s["card"] not in deck["by_id"]):
        return new_state(deck)
    s["know"] = {k: v for k, v in dict(s["know"]).items() if k in deck["by_id"]}
    return s


def _question(deck: dict[str, Any], s: dict[str, Any]) -> str:
    return deck["by_id"][s["card"]][s["open"]] if s["card"] and s["open"] else ""


def _answers(deck: dict[str, Any], s: dict[str, Any]) -> list[str]:
    return deck["by_id"][s["card"]]["ans2" if s["open"] == "ask2" else "ans"] if s["card"] and s["open"] else []


# ---------------------------------------------------------------- the calculator


_FIXED = re.compile(r"\b(?:no|sorry|i mean|actually|wait)\b", re.I)
_GUESS = re.compile(r"^\W*(?:(?:so|then|and|sir|miss)\W+)*is\s+(?:it|that|the answer|my answer|your answer)\b(.*?)\??\s*$", re.I | re.S)


def answer_part(said: str) -> str:
    """The words that are the answer: after "no, I mean", before "because", without "is it ...?" and "not 36"."""
    said = words_to_number(said)
    for part in reversed(_FIXED.split(said)):
        part = re.split(r"\b(?:because|since|cause)\b", part, flags=re.I)[0]
        part = re.sub(r"\bnot\s+\d+\b", "", part, flags=re.I)
        guess = _GUESS.match(part)
        part = guess[1] if guess else part
        if re.search(r"\d", part):
            # "Is it 36 or 37?" names both: that is not an answer yet.
            return "" if re.search(r"\d\W+or\W+\d", part, re.I) else part.strip(" ,.")
    return said


def mark_answer(expected: list[str], said: str) -> str:
    """RIGHT or WRONG when the child's words are surely an answer and it is a number, else ""."""
    said = answer_part(said)
    if not said or not expected or _ASKING.search(said) or len(said.split()) > 9:
        return ""
    digits = words_to_number(said)
    if not re.search(r"\d", digits) or re.search(r"[a-z]", _AROUND.sub("", digits), re.I):
        return ""  # other words too ("one more example", "the next one"): the AI reads it
    verdicts = {exact_verdict(e, said) for e in expected}
    return "RIGHT" if "CORRECT" in verdicts else "WRONG" if "INCORRECT" in verdicts else ""


def is_square(said: str) -> str:
    """ "Is 20 a square number?" worked out by code, else ""."""
    said = words_to_number(said)
    m = re.search(r"\bis\s+(\d{1,6})\s+(?:also\s+)?(?:a\s+)?(?:perfect\s+)?square\b", said, re.I)
    if not m and re.search(r"\?|\b(?:right|true|correct)\b", said, re.I):  # "my friend said 2 is a square number, is he right?"
        m = re.search(r"\b(\d{1,6})\s+is\s+(?:also\s+)?(?:a\s+)?(?:perfect\s+)?square\b", said, re.I)
    if not m:
        return ""
    n = int(m[1])
    r = isqrt(n)
    if r * r == n:
        return f"Yes! {r} times {r} is {n}, so {n} is a square number."
    return f"No. {r} times {r} is {r * r}, and {r + 1} times {r + 1} is {(r + 1) ** 2}. {n} is between them, so it is not a square number."


def _checked(move: str, said: str, expected: list[str]) -> str:
    """The AI's RIGHT / WRONG, held to the facts: every answer here is a number, so one must be there."""
    numbers = re.findall(r"\d+", re.sub(r"(?<=\d),(?=\d)", "", answer_part(said)))
    if expected and numbers and numbers[-1] in expected and not re.match(r"\W*(?:what|why|how|is \d)", words_to_number(said), re.I):
        return "RIGHT"
    if move == "TEACH":
        return move
    if expected and numbers and (_GUESS.match(said) or not _ASKING.search(said)):
        return "WRONG"
    return "SIMPLER" if offline(said) == "SIMPLER" else "TEACH"


def wrong_sum(said: str) -> str:
    """ "three into three is six" -> "3 times 3 is 9, not 6". Empty when there is no sum or it is right."""
    m = _SUM.search(words_to_number(said))
    if not m:
        return ""
    a, op, b, c = int(m[1]), m[2], int(m[3]), int(m[4])
    if op == "/" and (not b or a % b):
        return ""
    true = {"*": a * b, "+": a + b, "-": a - b, "/": a // b if b else 0}[op]
    word = {"*": "times", "+": "plus", "-": "minus", "/": "divided by"}[op]
    return "" if true == c else f"{a} {word} {b} is {true}, not {c}"


# ---------------------------------------------------------------- the guard


def tidy(say: str, allowed: str, max_words: int = AI_WORDS, no_numbers: bool = False) -> str:
    """The AI's words when they are safe to speak, else "" (the caller then uses the card's words)."""
    say = re.sub(r"[*_`#\"“”]", "", say or "")
    for sign, word in (("=", "is"), ("×", "times"), ("+", "plus")):
        say = say.replace(sign, f" {word} ")
    say = re.sub(r"\s+", " ", say).strip()
    parts = re.findall(r"[^.!?]+[.!?]+", say)
    # The lesson's own question comes after these words: no second question, no empty "Ready?".
    parts = [p.strip() for p in parts if not p.rstrip().endswith("?") and not _EMPTY.search(p)]
    text = " ".join(parts)
    if not text or len(text.split()) > max_words or re.search(r"[\u0370-\u1fff\u3040-\uffff=×÷^<>{}\[\]]", text):
        return ""
    if any(m.group(0).lower() not in allowed.lower() for m in _HARD.finditer(text)):
        return ""
    digits = words_to_number(text)
    sums = _CHAIN.sub(r"\1 = ", digits)
    report = check_equations(sums)
    if not report.ok or report.text != sums:  # it puts wrong results right in its own text
        return ""
    for n, neg in _SQUARE_CLAIM.findall(digits):
        if (isqrt(int(n)) ** 2 == int(n)) == (neg.strip().lower() == "not"):
            return ""
    if no_numbers:
        # Teaching: it once said "four rows of 2 tiles make a square". Only numbers inside a checked sum
        # ("5 times 5 is 25, so 25 is a square number") may be spoken; all others come from the card.
        # "There is no biggest one": that "one" is not a number.
        plain = words_to_number(re.sub(r"\bone\b(?!\s+(?:times|plus|minus|more|rows?|tiles?))", "", text, flags=re.I))
        rest = _SQUARE_CLAIM.sub("", re.sub(_CHAIN.pattern + r"\d+", "", plain))
        if re.search(r"\d|\b(?:equal|same)\b", rest):
            return ""
    return text


def _allowed_words(deck: dict[str, Any], s: dict[str, Any], query: str) -> str:
    met = [deck["by_id"][k] for k in s["know"]]
    return " ".join([query, *deck["about"], *(w for c in met for w in (*c["words"], *c["words"].values(), c["say"]))])


_MEANING_OF = (
    r"\b(?:what(?:'?s)?|mean(?:ing|t)?|define|explain)\s+(?:(?:is|are|was|do|does|you|me|mean|by|of|a|an|the|this|word)\s+)*%ss?\b"
    r"(?=\W*(?:$|[?.!,]|(?:mean\w*|is|are|and|or|then|please|sir|miss|ma'?am|teacher|here|again|exactly|actually|in)\b))"
)


def _asked_word(deck: dict[str, Any], s: dict[str, Any], query: str) -> str:
    """The meaning of a hard word the child asks about ("What is locker?"). Longest word, nearest card first.

    Only when that very word is asked: "the biggest square number" and "a perfect cube" are other questions.
    """
    if re.search(r"\d", words_to_number(query)):
        return ""
    cards = sorted(deck["cards"], key=lambda c: (c["id"] != s["card"], c["id"] not in s["know"]))
    words = sorted(((w, m) for c in cards for w, m in c["words"].items()), key=lambda x: -len(x[0]))
    beyond = any(w in query.lower() for w in deck["beyond"])
    return "" if beyond else next((m for w, m in words if re.search(_MEANING_OF % re.escape(w), query, re.I)), "")


# ---------------------------------------------------------------- moving through the cards


def _introduce(deck: dict[str, Any], s: dict[str, Any], card_id: str) -> tuple[str, str]:
    card = deck["by_id"][card_id]
    s["know"].setdefault(card_id, INTRODUCED)
    s.update(card=card_id, open="ask", misses=0, lost=0, nudged=False)
    return f"{card['say']} {card['ask']}", card["picture"]


def _then(s: dict[str, Any], text: str, question: str, lead: str = "") -> str:
    """Add the open question, but not twice in a row: a child who asks something gets an answer, not an echo."""
    if not question or s["asked"] == question:
        return text
    return f"{text} {lead}{question}"


def _missing_need(deck: dict[str, Any], s: dict[str, Any]) -> str:
    """Something this card builds on that the child has not met yet."""
    if not s["card"] or s["back"]:
        return ""
    return next((n for n in deck["by_id"][s["card"]]["needs"] if n not in s["know"]), "")


def _go_on(deck: dict[str, Any], s: dict[str, Any]) -> tuple[str, str]:
    """The next thing to teach: back to the card that was too hard, a new card, then what stayed unsure."""
    if s["back"]:
        card_id, s["back"] = s["back"], ""
        card = deck["by_id"][card_id]
        s.update(card=card_id, open="ask2", misses=0, lost=0)
        return f"{card['easier']} {card['ask2']}", card["picture"]
    for card in deck["cards"]:
        if card["id"] not in s["know"] and not card["support"]:
            return _introduce(deck, s, card["id"])
    for card in deck["cards"]:
        if s["know"].get(card["id"]) != UNDERSTOOD and card["id"] in s["know"] and card["id"] not in s.setdefault("again", []):
            s["again"].append(card["id"])
            s.update(card=card["id"], open="ask2", misses=0, lost=0)
            return f"Let's look at one thing again. {card['easier']} {card['ask2']}", card["picture"]
    s.update(done=True, open="")
    return deck["finish"], ""


def apply(deck: dict[str, Any], s: dict[str, Any], move: str, say: str, query: str, target: str = "") -> dict[str, Any]:
    """One move, done by code: what is spoken, what is shown, and what we now know about the child."""
    card = deck["by_id"].get(s["card"])
    allowed = _allowed_words(deck, s, query)
    question = _question(deck, s)
    show, text = "", ""
    started = card is not None

    if started and s["open"] and re.search(r"\bwhat (?:was|is) (?:the|your) question\b|\brepeat the question\b", query, re.I):
        text = question
    elif started and s["open"] and re.search(r"\b(?:tell|give|say|show)\s+(?:me\s+)?(?:the\s+)?answer\b", query, re.I):
        # They asked for it: give it with the reason, then let them try one themselves.
        s["know"][s["card"]] = UNCERTAIN
        why = card["why" if s["open"] == "ask" else "why2"]
        if s["open"] == "ask":
            s.update(open="ask2", misses=0)
            text = f"Sure. {why} Now you try. {card['ask2']}"
        else:
            s["open"] = ""
            text = f"Sure. {why} Say okay, and we'll go on."
    elif move == "RIGHT" and started and s["open"]:
        s["know"][s["card"]] = UNDERSTOOD
        answers = _answers(deck, s)
        more, show = _go_on(deck, s)
        text = f"Yes, {answers[0]}! {more}"
    elif move == "WRONG" and started and s["open"]:
        s["know"][s["card"]] = UNCERTAIN
        s["misses"] += 1
        if s["misses"] == 1:
            text = f"Not quite. {card['hint'] if s['open'] == 'ask' else 'Take your time, and try once more.'} {question}"
        elif s["open"] == "ask":
            s.update(open="ask2", misses=0)
            text = f"Good try. {card['why']} {card['ask2']}"
        else:
            need = _missing_need(deck, s)
            why = card["why2"]
            if need:
                s["back"] = s["card"]
                more, show = _introduce(deck, s, need)
                text = f"Good try. {why} {more}"
            else:
                s["open"] = ""
                text = f"Good try. {why} We will come back to this one. Say okay, and we'll go on."
    elif move == "SIMPLER" and started:
        s["know"][s["card"]] = UNCERTAIN
        s["lost"] += 1
        meaning = _asked_word(deck, s, query)
        need = _missing_need(deck, s) if s["lost"] >= 2 and not meaning else ""
        if meaning:
            s["open"] = s["open"] or "ask"
            text = f"Sorry about that. {meaning} {_question(deck, s)}"
        elif need:
            s["back"] = s["card"]
            more, show = _introduce(deck, s, need)
            text = f"Sorry. Let's go back one step. {more}"
        else:
            s.update(open="ask2", misses=0)
            own = tidy(say, allowed, no_numbers=True) if s["lost"] > 1 else ""  # the card's easier way first, then new words
            text = f"{own or 'Sorry about that. ' + card['easier']} {card['ask2']}"
            show = card["picture"]
    elif move == "NEXT" or (move == "TEACH" and started and not s["open"] and target in ("", s["card"])):
        if started and s["know"].get(s["card"]) != UNDERSTOOD:
            s["know"][s["card"]] = UNCERTAIN
        text, show = _go_on(deck, s)
    elif move in ("TEACH", "SIMPLER"):
        first = next(c["id"] for c in deck["cards"] if not c["support"])
        named = target in deck["by_id"]
        meaning = _asked_word(deck, s, query)
        if not started and meaning:
            # "First, explain me what is square": start with the card that explains that word.
            target = next(c["id"] for c in deck["cards"] if meaning in c["words"].values())
        elif not named:
            target = s["card"] or first
        plain = _ASKING.search(query) and not re.search(r"\b(?:teach|explain|learn|start|tell me about)\b", query, re.I)
        own = is_square(query) or (_teaching(deck, s, say, allowed) if plain else "")
        if target not in s["know"] and own:
            text = _then(s, own, question or deck["invite"])  # a question gets its answer, not a new card
        elif target not in s["know"]:
            # A card further on: start with the first thing it builds on that the child has not met.
            ahead = ""
            while True:
                need = next((n for n in deck["by_id"][target]["needs"] if n not in s["know"] and not deck["by_id"][n]["support"]), "")
                if not need:
                    break
                target = need
                ahead = "We'll get to that soon. " if named else ""
            text, show = _introduce(deck, s, target)
            text = ahead + text
        else:
            s["open"] = s["open"] or "ask"
            told = is_square(query) or meaning
            if not told and re.search(r"\bexamples?\b", query, re.I):
                told = deck["by_id"][target]["more"]
            if not told and re.search(r"\b(?:show|picture|see it|draw)\b", query, re.I):
                told = f"{'Look at the picture on your screen. ' if deck['by_id'][target]['picture'] else ''}{deck['by_id'][target]['more']}"
            told = told or _teaching(deck, s, say, allowed)
            asked = re.findall(r"\d+", words_to_number(query))
            if not told and asked and all(n in re.findall(r"\d+", deck["by_id"][target]["say"]) for n in asked):
                told = deck["by_id"][target]["say"]  # "how did you get 25?": the card says it
            if not told and _ASKING.search(query):
                # A real question we have no checked words for: the textbook tutor answers it.
                return {"kind": "look", "say": "", "resume": _back(question), "move": "LOOKUP", "show": ""}
            text = _then(s, told or deck["by_id"][target]["easier"], _question(deck, s))
            show = deck["by_id"][target]["picture"]
    elif move in ("CARE", "BYE"):
        kind = tidy(say, allowed, 40)
        text = kind or ("I'm sorry you feel this way. I am here with you. It can help to tell someone you trust." if move == "CARE" else "Bye! You did well today.")
    else:  # CHAT, ABOUT, ASIDE
        own = tidy(say, allowed)
        if re.search(r"\b(?:yesterday|last (?:class|week|time))\b", own, re.I):
            # It made up what the child's class did. Nobody told it.
            own = "I don't know what your class did. But we can start from the beginning."
        if not own:
            logger.info("card tutor: %s words not spoken: %r", move, say[:200])
            if move != "ASIDE" and re.search(r"\b(?:chapter|topic|class|book|lesson|learn\w*|study)\b", query, re.I):
                own = deck["about_short"]
            elif offline(query) == "CHAT":
                own = "Okay." if started else "Hello!"
            elif move == "CHAT" and not _ASKING.search(query):
                own = "Okay, I hear you."
            else:
                return {"kind": "look", "say": "", "resume": _back(question), "move": "LOOKUP", "show": ""}
        text = own
        if re.search(r"\b(?:something else|another (?:topic|thing)|stop (?:this|the lesson))\b", query, re.I):
            text = "Sure. You can ask me anything, or tell me a topic. To come back here, say let's go on."
        elif s["done"] or "break" in text:
            pass
        elif question:
            text = _then(s, text, question, "Now back to our question. " if move == "ASIDE" else "")
        elif not started:
            text = _then(s, text, deck["invite"])
    return {"kind": "say", "say": text.strip(), "resume": "", "move": move, "show": show}


def _teaching(deck: dict[str, Any], s: dict[str, Any], say: str, allowed: str) -> str:
    """The AI's own explanation, when its sums are checked and it does not give the open answer away."""
    text = tidy(say, allowed, no_numbers=True)
    told = re.findall(r"\d+", words_to_number(text))
    return "" if any(a in told for a in _answers(deck, s)) else text


def _back(question: str) -> str:
    return f"Now back to our question. {question}" if question else ""


# ---------------------------------------------------------------- the brain

_SYSTEM = """You are Learn Mastro, a kind AI tutor made by Forefold AI, on a voice call with a 13-year-old in India whose \
English is basic. Decide what the child means by their last words, then pick ONE move. Answer in exactly two lines:
MOVE: <move> | <card id, only if they ask about another card>
SAY: <your words>

MOVES
CHAT: a greeting, small talk, "can you hear me", bored, tired, or rude to you (stay calm and kind).
TEACH: they want to start or go on ("okay", "yes", "chapter 1"), ask about the maths on the cards, ask why or how something \
on CARD NOW works, or ask to see it. Answer their exact question; you may use a sum like "5 times 5 is 25".
ABOUT: they ask about you, your language or what you can do, or they ask or say something about the chapter, its name, the topics, the class, what we will learn, why it is useful, how far we \
are, or what they have learnt. Answer from THE FACTS only. If they correct you and THE FACTS say they are right, say "You're right, sorry."
SIMPLER: they are lost, or do not know, or do not know a word you used. Say sorry and use a new everyday example.
RIGHT: their words correctly answer the OPEN QUESTION. "Yes" or "okay" is never an answer.
WRONG: they tried to answer the OPEN QUESTION and it is wrong. Give one small hint, never the answer.
NEXT: they clearly ask to skip, to go to the next part, or say it is too easy or they know it already.
ASIDE: a question about something else that you can answer truly in one short sentence, or they want to do something else.
CARE: sad, scared, hurt or upset with themselves. Only kindness; say they can tell someone they trust. No lesson.
LOOKUP: a maths question about this chapter that you cannot answer from the cards, or any fact you are not sure of.
WAIT: their sentence stops in the middle. Never when they gave a number.
BYE: they are leaving.

WHAT YOU KNOW: only THE FACTS, the cards and this call. You do not know their school, teacher, yesterday's class, homework or \
marks: say you do not know, and that you can teach it from the start. You speak only simple English. If they want Telugu, Hindi \
or another language, say kindly that you can only speak English for now, and will use easy words. Never promise another language.

SAY: at most 25 words. Short sentences. Words a 9-year-old knows. One idea. Never say a card id. Do not ask a question: the lesson's \
question is added after your words. Speak sums in words, two numbers at a time: "4 times 4 is 16". In India "3 into 3" means 3 times 3. \
For LOOKUP and WAIT leave SAY empty."""
_FORM = re.compile(r"MOVE:\W*([A-Z]+)(.*?)(?:\bSAY:\s*(.*?)(?:\bMOVE:.*)?)?$", re.S)


def _prompt(deck: dict[str, Any], s: dict[str, Any], note: str) -> str:
    card = deck["by_id"].get(s["card"])
    lines = ["THE FACTS", *deck["about"], "\nCARDS, in order"]
    lines += [
        f"{c['id']}: {c['name']} [{s['know'].get(c['id'], 'only if they need it' if c['support'] else 'not taught yet')}]"
        for c in deck["cards"]
    ]
    if card:
        lines += [f"\nCARD NOW: {card['id']}. {card['say']}", f"Easier way: {card['easier']}"]
        if card["also"]:
            lines.append(f"Also true: {card['also']}")
        if s["open"]:
            lines.append(f"OPEN QUESTION: {_question(deck, s)} (answer: {_answers(deck, s)[0]}; do not say it)")
    else:
        lines.append("\nThe lesson has not started. No question is open.")
    if note:
        lines.append(f"CHECKED BY THE CALCULATOR: {note}")
    return "\n".join(lines)


def read_reply(raw: str) -> tuple[str, str, str]:
    m = _FORM.search(raw or "")
    if not m or m.group(1) not in MOVES:
        return "", "", ""
    # The model writes this on one line or on two; both are fine.
    card = re.search(r"\|\s*([a-z_]+)", m.group(2))
    return m.group(1), card.group(1) if card else "", (m.group(3) or "").strip()


def offline(query: str) -> str:
    """The move when the AI is busy. Only the plainest words; the textbook tutor gets the rest."""
    q = query.lower()
    if re.search(r"\b(?:don'?t|not|didn'?t|can'?t)\b.*\b(?:understand|get|know|follow)|confus|explain again|no idea|too hard|difficult", q):
        return "SIMPLER"
    if re.search(r"\b(?:next|skip)\b", q):
        return "NEXT"
    if _GO_ON.fullmatch(q):
        return "TEACH"
    if re.fullmatch(r"\W*(?:hi|hello|hey|good (?:morning|afternoon|evening)|thank you|thanks)\b[\w\s]{0,12}\W*", q):
        return "CHAT"
    return "LOOKUP"


async def _ask_ai(deck: dict[str, Any], s: dict[str, Any], history: list[dict[str, str]], query: str) -> tuple[str, str, str]:
    from app.services import llm_client

    if llm_client.seconds_until_available("voice_front") > 0:
        return offline(query), "", ""
    turns = [
        {"role": t["role"], "content": str(t.get("content") or "")[-300:]}
        for t in history[-6:]
        if t.get("role") in ("user", "assistant") and t.get("content")
    ]
    messages = [
        {"role": "system", "content": f"{_SYSTEM}\n\n{_prompt(deck, s, '')}"},
        *turns,
        {"role": "user", "content": query},
    ]
    try:
        call = asyncio.create_task(
            llm_client.complete(messages, feature="voice_front", max_tokens=300, temperature=0.2, mode="fast")
        )
        # Not wait_for: that also waits for the cancelled call to close, which once took 10 s more.
        done, _ = await asyncio.wait({call}, timeout=TIMEOUT_SEC)
        if not done:
            call.cancel()
            raise TimeoutError
        raw = call.result()
    except Exception as exc:
        logger.info("card tutor: no AI this turn: %s", type(exc).__name__)
        return offline(query), "", ""
    move, target, say = read_reply(raw)
    return (move, target, say) if move else (offline(query), "", "")


async def turn(
    query: str,
    history: list[dict[str, str]],
    state: dict[str, Any] | None = None,
    class_level: str = "",
    subject: str = "",
    chapter: str = "",
) -> dict[str, Any]:
    """One turn of the call. kind: say | look (the textbook tutor answers) | wait | off (no cards here)."""
    off = {"kind": "off", "say": "", "resume": "", "move": "", "show": None, "state": None}
    deck = deck_for(class_level, subject, chapter)
    if not deck:
        return off
    s = read_state(deck, state)
    if _DANGER.search(query):
        return {**off, "kind": "say", "say": HELP_LINE, "move": "CARE", "state": s}
    other = _OTHER_TOPIC.search(words_to_number(query))
    if other and (other.group(2) or int(other.group(1)) != deck["topic_number"]):
        return off
    if s["done"]:
        return off

    if _CUT.search(query):
        return {**off, "kind": "wait", "say": "Go on, I am listening.", "move": "WAIT", "state": s}
    target = say = ""
    fixed = wrong_sum(query)
    move = mark_answer(_answers(deck, s), query)
    if fixed and move != "RIGHT":
        # The sum itself is wrong: put that right first, then ask the open question again.
        if s["card"]:
            s["know"][s["card"]] = UNCERTAIN
        question = _question(deck, s) or deck["invite"]
        answer_given = any(re.search(rf"\bis {re.escape(a)}\b", fixed) for a in _answers(deck, s))
        if not answer_given:
            return {**off, "kind": "say", "say": f"Not quite. {fixed}. {question}", "move": "WRONG", "state": s}
        move = "WRONG"
    if not move and _GO_ON.fullmatch(query):
        # "Okay" is not an answer and not understanding: help with the open question, no AI needed.
        if s["open"]:
            card = deck["by_id"][s["card"]]
            if s["open"] == "ask" and not s["nudged"]:
                s["nudged"] = True
                line, show = f"Let's do it together. {card['hint']} {card['ask']}", ""
            else:
                s["open"] = "ask2"
                line, show = f"{card['easier']} {card['ask2']}", card["picture"]
            return {**off, "kind": "say", "say": line, "move": "TEACH", "show": deck["pictures"].get(show), "state": s}
        move = "TEACH"
    if not move and is_square(query):
        move, target = "TEACH", s["card"]
    if not move:
        move, target, say = await _ask_ai(deck, s, history, query)
        if move == "WAIT" and s["open"] and re.search(r"\d", words_to_number(query)):
            move = "WRONG"  # "I think it's 16, no 18" is a whole answer: it is marked, not waited on
        if move in ("RIGHT", "WRONG", "TEACH"):
            move = _checked(move, query, _answers(deck, s))
    named = next((c["id"] for c in deck["cards"] if c["name"].lower().removeprefix("the ") in query.lower()), "")
    if move in ("ASIDE", "TEACH", "LOOKUP") and s["card"] and (is_square(query) or _asked_word(deck, s, query)):
        move, target = "TEACH", s["card"]  # we have the checked words for this
    elif move in ("LOOKUP", "ASIDE", "TEACH") and not target and named and not _ASKING.search(query):
        move, target = "TEACH", named
    elif move == "ASIDE" and any(w in query.lower() for w in deck["beyond"]):
        move = "LOOKUP"  # the chapter's own question, for later cards: the textbook tutor answers it
    if move == "WAIT":
        return {**off, "kind": "wait", "say": "Go on, I am listening.", "move": move, "state": s}
    if move == "LOOKUP":
        return {**off, "kind": "look", "resume": _back(_question(deck, s)), "move": move, "state": s}
    out = apply(deck, s, move, say, query, target)
    last = _question(deck, s) or ("" if s["card"] else deck["invite"])
    s["asked"] = last if last and last in (out["say"] or out["resume"]) else ""
    return {**out, "show": deck["pictures"].get(out["show"]) if out["show"] else None, "state": s}
