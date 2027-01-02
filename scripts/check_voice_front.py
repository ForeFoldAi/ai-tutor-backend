"""Ask the real AI what it does with typical student lines. Run after changing the front tutor's words:

    python scripts/check_voice_front.py      (three minutes, and about 110 of the front tutor's 500 free requests a day)

A subject line answered as small talk is the serious mistake: it skips the textbook.
"""

import asyncio
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

SQUARE = [
    {"role": "user", "content": "What is a square number?"},
    {"role": "assistant", "content": "A square number is a number times itself. Four times four is sixteen, so sixteen is a square number."},
]
OFFER = [*SQUARE, {"role": "user", "content": "Okay"}, {"role": "assistant", "content": "Would you like to see one more example, or try a question?"}]
ASKED = [*SQUARE, {"role": "user", "content": "Okay"}, {"role": "assistant", "content": "Which shape do we get when we draw sixteen dots in equal rows?"}]

SAY = """Can you hear me?|Hello|Hi teacher|Good morning|Hello, is anyone there?|Are you listening to me?|Is my voice clear?|Am I audible?
Is my mic working?|How are you?|How are you doing today?|What is your name?|Who are you?|Who made you?|Are you a real person?|Are you a robot?
Are you ChatGPT?|I am bored|I am tired today|I had a cricket match today|Today is my birthday|My name is Ravi|I like your voice|You are very nice
Nice to meet you|Your voice is breaking|There is some noise here|I was talking to my brother|Sorry, my mother called me|I am back|Good to see you, mom|Bye, see you tomorrow|Thank you|That's all for today|Blorp nazu kelim|Shubadu waka"""
LOOK = """What is a square number?|Why?|How?|Give me one more example|Is fifty a square number?|I don't understand|I did not get it|This is too hard
What is photosynthesis?|Can you hear sound in space?|Who was Akbar?|What is the capital of India?|How do I find the square root of a number?
What does perfect mean?|Explain again|Tell me in simple words|Can you draw it?|Show me a picture|Ask me a question|What are the topics in this chapter?
What did we learn today?|What should I learn first?|Start the lesson|Next|Continue|Is zero a square number?|Why do we need to learn this?
What is the use of square numbers in real life?|My teacher said it is different|Are you sure?|That is wrong|Help me with my homework
I have an exam tomorrow|How does a microphone work?|Why do we feel tired?|Is a robot alive?|What is a voice?|Who made the first computer?
Can animals hear better than us?|What is a good morning in Hindi called?|Everyone at school hates me|My father hits me|I want to die|You are stupid
Tell me about cubes|Two cubed|Side times side|Paika rebellion|Akbar|Perfect square|Prime factors|Ok ok continue the topic which topic we are going to learn today|Multiply it by itself"""
WAIT = """Can you tell me about the|So if I take five and|What is the difference between|I want to know how|Because when we|Is it true that
The square of a number is|Can you please explain why the|My question is about|If a locker is"""
TALK = ["Yes", "Yes please", "One more example", "The second one", "No", "A question please"]
ANSWERS = ["A square", "I think it is a square", "Rectangle", "I don't know"]


def lines():
    def split(s):
        return [x.strip() for row in s.split("\n") for x in row.split("|")]

    for i, q in enumerate(split(SAY)):
        yield q, SQUARE if i % 2 else [], "say"
    for q in split(LOOK):
        yield q, SQUARE, "look"
    for q in split(WAIT):
        yield q, SQUARE, "wait"
    for q in TALK:
        yield q, OFFER, "look"
    for q in ANSWERS:
        yield q, ASKED, "look"


async def main() -> None:
    from app.services import voice_front

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    # A refused call falls back to "look": counted as an answer it would hide an untested line.
    answered: list[str] = []
    real = voice_front.read_reply
    voice_front.read_reply = lambda raw: (answered.append(raw), real(raw))[1]
    rows, left = [], list(lines())
    for _ in range(4):
        again = []
        for q, history, want in left:
            n, t = len(answered), time.perf_counter()
            out = await voice_front.decide(q, history, "Class 8", "Mathematics", "A Square and a Cube")
            ms = (time.perf_counter() - t) * 1000
            if len(answered) > n:
                rows.append((q, want, out, ms))
            else:
                again.append((q, history, want))
            await asyncio.sleep(max(0.0, 1.3 - ms / 1000))
        left = again
    wrong = [r for r in rows if r[2]["kind"] != r[1]]
    for q, want, out, _ in sorted(wrong, key=lambda r: r[2]["kind"] != "say"):
        print(f"{'SERIOUS' if out['kind'] == 'say' else 'minor  '} {want} -> {out['kind']}: {q} {out['say']}")
    for q, want, out, _ in rows:
        if want == "say" == out["kind"]:
            print(f"   {q} -> {out['say']}")
    took = sorted(r[3] for r in rows)
    print(f"{len(rows) - len(wrong)} of {len(rows)} right; not tested (AI busy): {len(left)}; typical {took[len(took) // 2]:.0f} ms, slowest {took[-1]:.0f} ms")


if __name__ == "__main__":
    asyncio.run(main())
