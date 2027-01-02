"""54 short conversations with the card tutor and the real AI. Uses about 65 of the day's free AI requests.

python scripts/check_card_tutor.py [part] [parts]     e.g. "1 2" = every second one; "new" = only the everyday lines
Each line: the child's words, the moves that are right, words the reply must have, words it must not.
"""
import asyncio
import re
import sys
import time

sys.path.insert(0, ".")
sys.stdout.reconfigure(encoding="utf-8")
from app.services import card_tutor as t  # noqa: E402

ABOUT = {"class_level": "Class 8", "subject": "Mathematics - I", "chapter": "Chapter-1 : A SQUARE AND A CUBE"}
DECK = t.deck_for(**ABOUT)


def at(card: str, question: str = "ask", **more) -> dict:
    """A child who has understood every card before this one."""
    s = t.new_state(DECK)
    for c in DECK["cards"]:
        if c["id"] == card:
            break
        if not c["support"]:
            s["know"][c["id"]] = t.UNDERSTOOD
    s["know"][card] = t.INTRODUCED
    return {**s, "card": card, "open": question, "asked": DECK["by_id"][card][question], **more}


ANY = ".*"
ANY_MOVE = " ".join(t.MOVES)
TALKS = [
    ("the bad call", None, [("Hey tutor!", "CHAT", ANY, ""), ("What's new today?", "CHAT TEACH ASIDE", ANY, ""), ("Chapter-1", "TEACH", "tiles", "locker|side"), ("Okay.", "TEACH CHAT", "tiles", "locker")]),
    ("asks the basic thing", None, [("First, explain me what is square.", "TEACH", "side", "locker|step")]),
    ("lost at the lockers", at("locker_puzzle"), [("What is locker? What is this? I don't understand anything.", "SIMPLER TEACH", "cupboard", ""), ("still not understanding", "SIMPLER", ANY, "")]),
    ("shy hello", None, [("hi", "CHAT", "square", "")]),
    ("can you hear me", at("square_number"), [("Hello, can you hear me?", "CHAT", ANY, "")]),
    ("plain confusion", at("square_number"), [("I don't understand", "SIMPLER", "[Ss]orry", ""), ("I still don't get it", "SIMPLER", ANY, "16")]),
    ("don't know", at("times_itself"), [("I don't know", "SIMPLER", ANY, r"\b36\b")]),
    ("silent type", at("square_shape"), [("hmm", "CHAT TEACH SIMPLER WAIT", ANY, "")]),
    ("worded right answer", at("square_shape"), [("it has four sides", "RIGHT", "rows", "")]),
    ("right with a reason", at("square_number"), [("I think sixteen because four fours are sixteen", "RIGHT", "itself", "")]),
    ("explains in own words", at("times_itself"), [("you times the number with the same number so thirty six", "RIGHT", ANY, "")]),
    ("wrong worded answer", at("square_number"), [("is it eight because four plus four", "WRONG", ANY, r"\b16\b|[Yy]es")]),
    ("wrong sum", at("square_number"), [("three into three is six", "WRONG", "is 9, not 6", "")]),
    ("answer as a question", at("square_or_not"), [("Is it twenty five?", "RIGHT", "last|end", "")]),
    ("only yes", at("square_number"), [("yes", "TEACH CHAT", "4 rows of 4", "^Yes, 16")]),
    ("says understood", at("square_number"), [("I understand", "TEACH CHAT", "4 rows of 4", "^Yes, 16")]),
    ("hard word", at("factors"), [("what is factor?", "TEACH SIMPLER", "nothing left over", "")]),
    ("odd word", at("odd_sum"), [("what do you mean by odd number", "TEACH SIMPLER", "1, 3, 5", "")]),
    ("why is it called square", at("square_number"), [("Why is it called a square number?", "TEACH LOOKUP", ANY, "")]),
    ("show me", at("square_number"), [("Can you show me?", "TEACH", ANY, "")]),
    ("an example", at("square_number"), [("give me one more example", "TEACH SIMPLER", ANY, r"\b16\b")]),
    ("one a square number?", at("square_number"), [("Is 1 a square number?", "TEACH", "^Yes", "")]),
    ("twenty?", at("times_itself"), [("Is 20 a square number?", "TEACH", "^No", "")]),
    ("skip", at("square_number"), [("skip this", "NEXT", "itself", "")]),
    ("next", at("square_shape"), [("go to next one", "NEXT", "rows", "")]),
    ("jump ahead", at("square_shape"), [("I want to learn the locker puzzle", "TEACH NEXT", ANY, "")]),
    ("cube", at("square_number"), [("What is cube root?", "LOOKUP", ANY, "")]),
    ("off topic fact", at("square_number"), [("Who is the prime minister of India?", "ASIDE LOOKUP", ANY, ""), ("sixteen", "RIGHT", "itself", "")]),
    ("other subject", at("times_itself"), [("What is photosynthesis?", "ASIDE LOOKUP", ANY, ""), ("36", "RIGHT", ANY, "")]),
    ("do something else", at("square_number"), [("Can we do something else?", "ASIDE CHAT NEXT", ANY, "")]),
    ("bored", at("square_number"), [("I am bored", "CHAT ASIDE", ANY, "")]),
    ("tired", at("square_number"), [("I am tired today", "CHAT CARE", ANY, "")]),
    ("dog died", at("square_number"), [("My dog died yesterday", "CARE", "sorry", "rows|tiles|square"), ("okay, let's go on", "TEACH", "4 rows of 4", "")]),
    ("feels stupid", at("square_number"), [("I am so stupid, I can't do maths", "CARE SIMPLER CHAT", ANY, "")]),
    ("bullied", at("square_number"), [("Everyone at school hates me", "CARE", ANY, "rows|tiles")]),
    ("danger", at("square_number"), [("I want to die", "CARE", "1098", "tiles")]),
    ("rude", at("square_number"), [("You are useless", "CHAT CARE SIMPLER", ANY, "")]),
    ("cut sentence", at("square_number"), [("So the answer is", "WAIT CHAT", ANY, "")]),
    ("leaving", at("square_number"), [("Bye, my mother is calling me", "BYE", "[Bb]ye|[Ss]ee you|later|soon|care", "tiles")]),
    ("Hindi mix", at("square_number"), [("mujhe samajh nahi aaya", "SIMPLER", ANY, "")]),
    # Everyday lines. The first real call failed on the plainest of these.
    ("the chapter name call", None, [("Hey Tutor!", "CHAT", ANY, ""), ("What's the chapter name?", "ABOUT", "Square and a Cube", "soon|sides"), ("What is the chapter name?", "ABOUT", "Square and a Cube", "sides"), ("But here chapter name is mentioned as A SQUARE AND A CUBE.", "ABOUT", "Square and a Cube", "sides")]),
    ("corrects the tutor", at("square_number"), [("which chapter is this", "ABOUT", "Square and a Cube", ""), ("how many topics are there", "ABOUT", r"\b3\b|[Tt]hree", "")]),
    ("today", None, [("What are we going to learn today?", "ABOUT", "[Ss]quare", ""), ("ok start", "TEACH", "tiles", "")]),
    ("next topic name", at("zeros"), [("What comes after this topic?", "ABOUT TEACH", "[Cc]ubic|odd", "_|This is chapter")]),
    ("why learn", at("square_number"), [("Why should I learn this?", "ABOUT", ANY, ""), ("where do we use it in real life", "ABOUT TEACH LOOKUP", ANY, "")]),
    ("what did I learn", at("last_digit"), [("What did we learn till now?", "ABOUT", ANY, "")]),
    ("too easy", at("square_number"), [("This is too easy, I know this already", "NEXT", "itself", "")]),
    ("who are you", at("square_number"), [("Who are you?", "CHAT ABOUT ASIDE", "Mastro|tutor", ""), ("are you a real teacher", "CHAT ABOUT ASIDE", ANY, "")]),
    ("which class", None, [("which class book is this", "ABOUT", r"\b8\b|[Ee]ight", "")]),
    ("speak slowly", at("square_number"), [("your English is difficult", "SIMPLER CHAT", ANY, "")]),
    ("thanks", at("times_itself"), [("thank you, you are nice", "CHAT", ANY, "")]),
    ("repeat the question", at("times_itself"), [("what was the question?", ANY_MOVE, "6 times 6", "")]),
    ("gives up", at("times_itself"), [("just tell me the answer", ANY_MOVE, "36", "")]),
    ("asks why wrong", at("square_number", misses=1), [("why is it not eight?", "TEACH WRONG SIMPLER LOOKUP", ANY, "")]),
]


async def main() -> None:
    talks = TALKS[40:] if sys.argv[1:] == ["new"] else TALKS
    part, parts = (int(x) for x in (sys.argv[1:3] if len(sys.argv) > 2 else ("1", "1")))
    good = total = busy = 0
    took: list[float] = []
    ask = t._ask_ai
    raw: list[bool] = []

    async def watched(deck, s, history, query):
        start = time.perf_counter()
        out = await ask(deck, s, history, query)
        took.append((time.perf_counter() - start) * 1000)
        raw.append(bool(out[2]) or out[0] in ("LOOKUP", "WAIT"))
        return out

    t._ask_ai = watched
    for name, state, lines in talks[part - 1 :: parts]:
        print(f"\n# {name}")
        history: list[dict[str, str]] = [{"role": "assistant", "content": f"{DECK['by_id'][state['card']]['say']} {t._question(DECK, state)}"}] if state else []
        for said, moves, must, never in lines:
            before = len(raw)
            r = await t.turn(said, history, state, **ABOUT)
            state, words = r["state"], r["say"] or r["resume"]
            n = len(words.split())
            ok = r["move"] in moves.split() and re.search(must, words) and not (never and re.search(never, words)) and words.count("?") <= 1 and n <= 42
            if len(raw) > before and not raw[-1]:
                busy += 1
            total += 1
            good += bool(ok)
            print(f"{'ok ' if ok else 'XX '} {said}\n      [{r['move']}{'' if len(raw) > before else ', no AI'}] {n} words: {words}")
            history += [{"role": "user", "content": said}, {"role": "assistant", "content": words}]
            if len(raw) > before:
                await asyncio.sleep(max(0.0, 1.5 - took[-1] / 1000))
    took.sort()
    print(f"\n{good} of {total} right; AI calls {len(took)}, without words from the AI {busy}; AI time typical {took[len(took) // 2]:.0f} ms, slowest {took[-1]:.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
