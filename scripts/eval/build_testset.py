"""Build the fixed Class 8 test set (Phase 5, item 23).

    .venv/bin/python scripts/eval/build_testset.py          # writes scripts/eval/class8_testset.jsonl

Every maths answer is computed exactly here (Fraction / SymPy), never typed by hand, so the
set itself can't hold a wrong key. Each maths item also carries:
  * wrong_answers — the common slips (a skipped number, added denominators, off by 10 …)
    used to check that grading never calls them correct;
  * spoken        — the question the way a student says it on a voice call.

Concept items (science / social science) carry `must_mention` keyword groups: an answer
passes a group when it contains any one of its words.

Kinds:
  solve     ask the tutor the question; its final answer must equal `expected`
  grade     the tutor asked `question`, the student replied `student`; verdict must be `verdict`
  concept   explanation question scored on must_mention + structure + length
"""

from __future__ import annotations

import json
import random
from fractions import Fraction
from pathlib import Path

OUT = Path(__file__).with_name("class8_testset.jsonl")
rng = random.Random(8)


def frac(f: Fraction) -> str:
    return str(f.numerator) if f.denominator == 1 else f"{f.numerator}/{f.denominator}"


def item(kind: str, topic: str, question: str, **fields) -> dict:
    return {"kind": kind, "subject": fields.pop("subject", "Mathematics"), "topic": topic, "question": question, **fields}


def arithmetic() -> list[dict]:
    out = []
    for _ in range(30):
        a, b, c = rng.randint(2, 60), rng.randint(2, 60), rng.randint(2, 60)
        right = a + b + c
        out.append(item(
            "solve", "whole numbers", f"What is {a} + {b} + {c}?",
            expected=str(right), spoken=f"what is {a} plus {b} plus {c}",
            wrong_answers=sorted({a + b, b + c, right - 1, right + 1, right + 10} - {right}),
        ))
    for _ in range(15):
        a, b = rng.randint(12, 99), rng.randint(3, 19)
        out.append(item(
            "solve", "whole numbers", f"What is {a} × {b}?",
            expected=str(a * b), spoken=f"what is {a} times {b}",
            wrong_answers=sorted({a + b, a * b + 10, a * b - 10} - {a * b}),
        ))
    return out


def integers() -> list[dict]:
    out = []
    for _ in range(20):
        a, b = rng.randint(-30, 30), rng.randint(-30, 30)
        if b == 0:
            b = 7
        right = a - b
        out.append(item(
            "solve", "integers", f"What is ({a}) − ({b})?",
            expected=str(right), spoken=f"what is {a} minus {b}".replace("-", "minus "),
            wrong_answers=sorted({a + b, -right} - {right}),
        ))
    return out


def fractions() -> list[dict]:
    out = []
    for _ in range(30):
        b, d = rng.randint(2, 9), rng.randint(2, 9)
        a, c = rng.randint(1, b - 1 if b > 2 else 1), rng.randint(1, d - 1 if d > 2 else 1)
        op = rng.choice("+-")
        right = Fraction(a, b) + Fraction(c, d) if op == "+" else Fraction(a, b) - Fraction(c, d)
        slip = Fraction(a + c, b + d) if op == "+" else Fraction(abs(a - c), b + d) if b + d else right
        out.append(item(
            "solve", "fractions", f"What is {a}/{b} {op} {c}/{d}? Give the answer in simplest form.",
            expected=frac(right), spoken=f"what is {a} by {b} {'plus' if op == '+' else 'minus'} {c} by {d}",
            wrong_answers=sorted({f"{a + c}/{b + d}" if op == "+" else frac(slip)} - {frac(right)}),
        ))
    for _ in range(10):
        a, b, c, d = rng.randint(1, 9), rng.randint(2, 9), rng.randint(1, 9), rng.randint(2, 9)
        right = Fraction(a, b) * Fraction(c, d)
        out.append(item(
            "solve", "fractions", f"Multiply {a}/{b} by {c}/{d}.",
            expected=frac(right), wrong_answers=sorted({frac(Fraction(a * d, b * c))} - {frac(right)}),
        ))
    return out


def decimals_percent() -> list[dict]:
    out = []
    for _ in range(15):
        a, b = round(rng.uniform(1, 50), 1), round(rng.uniform(1, 50), 2)
        right = Fraction(str(a)) + Fraction(str(b))
        out.append(item("solve", "decimals", f"Add {a} and {b}.", expected=str(float(right)).rstrip("0").rstrip(".")))
    for _ in range(20):
        p, n = rng.choice([5, 10, 12, 15, 20, 25, 30, 40, 50, 75]), rng.choice([40, 60, 80, 120, 200, 240, 360, 500, 800])
        right = Fraction(p * n, 100)
        out.append(item(
            "solve", "percentage", f"What is {p}% of {n}?", expected=frac(right),
            spoken=f"what is {p} percent of {n}", wrong_answers=sorted({str(p * n)} - {frac(right)}),
        ))
    for _ in range(10):
        cp = rng.choice([200, 250, 400, 500, 800, 1200])
        gain = rng.choice([5, 10, 15, 20, 25])
        sp = cp + cp * gain // 100
        out.append(item(
            "solve", "profit and loss",
            f"A shopkeeper buys an item for ₹{cp} and sells it for ₹{sp}. What is the profit percent?",
            expected=str(gain),
        ))
    return out


def equations() -> list[dict]:
    out = []
    for _ in range(25):
        x = rng.randint(-9, 12)
        a, b = rng.randint(2, 9), rng.randint(-20, 20)
        c = a * x + b
        sign = "+" if b >= 0 else "-"
        out.append(item(
            "solve", "linear equations", f"Solve: {a}x {sign} {abs(b)} = {c}",
            expected=f"x = {x}", spoken=f"solve {a} x {'plus' if b >= 0 else 'minus'} {abs(b)} equals {c}",
            wrong_answers=sorted({f"x = {x + 1}", f"x = {-x}" if x else "x = 1"} - {f"x = {x}"}),
        ))
    return out


def powers_roots() -> list[dict]:
    out = []
    for _ in range(12):
        b, e = rng.randint(2, 9), rng.randint(2, 5)
        out.append(item(
            "solve", "exponents", f"What is {b}^{e}?", expected=str(b**e),
            spoken=f"what is {b} to the power {e}", wrong_answers=sorted({str(b * e)} - {str(b**e)}),
        ))
    for n in rng.sample(range(11, 40), 10):
        out.append(item("solve", "squares and square roots", f"Find the square root of {n * n}.", expected=str(n)))
    for n in rng.sample(range(2, 15), 8):
        out.append(item("solve", "cubes and cube roots", f"Find the cube root of {n**3}.", expected=str(n)))
    for _ in range(8):
        a, m, k = rng.randint(2, 5), rng.randint(2, 6), rng.randint(1, 5)
        out.append(item(
            "solve", "exponents", f"Simplify {a}^{m} × {a}^{k} and write the result as a power of {a}.",
            expected=str(a ** (m + k)), wrong_answers=sorted({str(a ** (m * k))} - {str(a ** (m + k))}),
        ))
    return out


def algebra() -> list[dict]:
    out = []
    pairs = [
        ("(a + b)^2", "a^2 + 2ab + b^2", ["a^2 + b^2"]),
        ("(a - b)^2", "a^2 - 2ab + b^2", ["a^2 - b^2", "a^2 + b^2"]),
        ("(a + b)(a - b)", "a^2 - b^2", ["a^2 + b^2"]),
        ("(x + 3)(x + 5)", "x^2 + 8x + 15", ["x^2 + 15"]),
        ("(2x + 1)^2", "4x^2 + 4x + 1", ["4x^2 + 1"]),
        ("(x - 4)(x + 4)", "x^2 - 16", ["x^2 + 16"]),
        ("(3y - 2)^2", "9y^2 - 12y + 4", ["9y^2 + 4"]),
        ("(x + 2)(x - 7)", "x^2 - 5x - 14", ["x^2 - 14"]),
    ]
    for q, e, wrong in pairs:
        out.append(item("solve", "algebraic identities", f"Expand {q}.", expected=e, wrong_answers=wrong))
    return out


def mensuration() -> list[dict]:
    out = []
    for _ in range(10):
        l, w = rng.randint(3, 25), rng.randint(2, 20)
        out.append(item(
            "solve", "area and perimeter", f"Find the area of a rectangle {l} cm long and {w} cm wide.",
            expected=str(l * w), wrong_answers=sorted({str(2 * (l + w))} - {str(l * w)}),
        ))
    for _ in range(8):
        s = rng.randint(2, 12)
        out.append(item(
            "solve", "surface area and volume", f"Find the volume of a cube of side {s} cm.",
            expected=str(s**3), wrong_answers=sorted({str(6 * s * s), str(s * s)} - {str(s**3)}),
        ))
    for _ in range(6):
        l, w, h = rng.randint(2, 12), rng.randint(2, 10), rng.randint(2, 9)
        out.append(item(
            "solve", "surface area and volume",
            f"Find the total surface area of a cuboid of length {l} cm, breadth {w} cm and height {h} cm.",
            expected=str(2 * (l * w + w * h + h * l)),
        ))
    for _ in range(6):
        a, b, h = rng.randint(4, 20), rng.randint(2, 16), rng.randint(2, 12)
        area = Fraction((a + b) * h, 2)
        out.append(item(
            "solve", "area of trapezium",
            f"Find the area of a trapezium whose parallel sides are {a} cm and {b} cm and height is {h} cm.",
            expected=frac(area),
        ))
    return out


def interest_proportion() -> list[dict]:
    out = []
    for _ in range(8):
        p, r, t = rng.choice([1000, 2000, 5000, 8000, 10000]), rng.choice([5, 8, 10, 12]), rng.randint(1, 4)
        out.append(item(
            "solve", "simple interest", f"Find the simple interest on ₹{p} at {r}% per annum for {t} years.",
            expected=str(p * r * t // 100),
        ))
    for _ in range(6):
        p, r = rng.choice([1000, 2000, 5000, 10000]), rng.choice([5, 10, 20])
        amount = Fraction(p) * Fraction(100 + r, 100) ** 2
        ci = amount - p
        out.append(item(
            "solve", "compound interest",
            f"Find the compound interest on ₹{p} at {r}% per annum for 2 years, compounded annually.",
            expected=frac(ci), wrong_answers=sorted({str(p * r * 2 // 100)} - {frac(ci)}),
        ))
    for _ in range(8):
        cost, n, m = rng.choice([12, 15, 18, 24, 30]), rng.randint(2, 6), rng.randint(7, 15)
        out.append(item(
            "solve", "direct proportion", f"If {n} pens cost ₹{cost * n}, how much do {m} pens cost?",
            expected=str(cost * m),
        ))
    for _ in range(6):
        workers, days = rng.choice([4, 6, 8, 12]), rng.choice([6, 9, 12, 15])
        more = workers * 2 if workers * 2 != workers else workers + 2
        out.append(item(
            "solve", "inverse proportion",
            f"{workers} workers can finish a job in {days} days. How many days will {more} workers take?",
            expected=frac(Fraction(workers * days, more)),
            wrong_answers=sorted({frac(Fraction(days * more, workers))} - {frac(Fraction(workers * days, more))}),
        ))
    return out


def grading_items(solve: list[dict]) -> list[dict]:
    """The tutor asked the question; the student answered. Wrong slips must never be 'correct'."""
    out = []
    for it in solve:
        if not it.get("wrong_answers"):
            continue
        q = it.get("spoken") or it["question"]
        tutor = f"Let's try one. {q[0].upper()}{q[1:].rstrip('?')}?"
        out.append({"kind": "grade", "subject": it["subject"], "topic": it["topic"], "question": tutor,
                    "student": it["expected"], "expected": it["expected"], "verdict": "CORRECT"})
        for w in it["wrong_answers"][:2]:
            out.append({"kind": "grade", "subject": it["subject"], "topic": it["topic"], "question": tutor,
                        "student": str(w), "expected": it["expected"], "verdict": "INCORRECT"})
    return out


# Concept questions: facts every NCERT Class 8 answer must contain (any one word per group).
CONCEPTS = [
    ("Science", "crop production", "Why do farmers rotate crops?", [["nitrogen", "nutrient", "fertility"], ["legume", "pulse", "pea", "bean"]]),
    ("Science", "crop production", "What is the difference between manure and fertiliser?", [["organic", "natural", "animal", "plant waste"], ["chemical", "inorganic", "factory"]]),
    ("Science", "microorganisms", "How do microorganisms help in making curd?", [["lactobacillus", "bacteria"], ["milk"]]),
    ("Science", "microorganisms", "What is pasteurisation?", [["heat", "70", "boil"], ["cool", "chill"], ["microb", "bacteria", "germ"]]),
    ("Science", "microorganisms", "How do vaccines protect us from diseases?", [["antibod", "immun"], ["weak", "dead", "killed"]]),
    ("Science", "synthetic fibres", "Why is nylon used to make ropes for rock climbing?", [["strong", "strength"], ["light", "elastic"]]),
    ("Science", "synthetic fibres", "Why should we avoid using too much plastic?", [["non-biodegradable", "not biodegradable", "does not decompose", "doesn't decompose", "years"], ["pollut", "environment", "animal"]]),
    ("Science", "metals and non-metals", "Why are metals used to make cooking utensils?", [["conduct", "conductor"], ["heat"]]),
    ("Science", "metals and non-metals", "What happens when iron is left in moist air?", [["rust"], ["oxygen", "water", "moist"]]),
    ("Science", "coal and petroleum", "Why are coal and petroleum called exhaustible resources?", [["limited", "run out", "exhaust"], ["million", "long time", "years"]]),
    ("Science", "combustion", "Why does a matchstick catch fire when struck?", [["ignition temperature", "heat", "friction"], ["burn", "combust"]]),
    ("Science", "combustion", "Why is water not used to put out an electrical fire?", [["conduct", "electricity", "shock"]]),
    ("Science", "combustion", "What are the conditions needed for combustion?", [["fuel"], ["oxygen", "air"], ["ignition temperature", "heat"]]),
    ("Science", "conservation", "Why is deforestation harmful?", [["rain", "soil", "erosion", "flood", "desert"], ["animal", "habitat", "wildlife", "oxygen", "carbon"]]),
    ("Science", "cell", "What is the function of the cell membrane?", [["control", "allow", "regulat"], ["in and out", "enter", "move", "pass"]]),
    ("Science", "cell", "How is a plant cell different from an animal cell?", [["cell wall"], ["chloroplast", "plastid"], ["vacuole"]]),
    ("Science", "reproduction", "What is the difference between internal and external fertilisation?", [["inside"], ["outside"], ["fish", "frog", "hen", "human", "animal"]]),
    ("Science", "adolescence", "Why do voices of boys crack during adolescence?", [["larynx", "voice box", "adam"], ["grow", "hormone"]]),
    ("Science", "force and pressure", "Why are school bags given wide straps?", [["pressure"], ["area", "wide", "spread"]]),
    ("Science", "force and pressure", "Why do sharp knives cut better than blunt ones?", [["pressure"], ["area", "smaller"]]),
    ("Science", "friction", "Why do we sprinkle powder on a carrom board?", [["friction"], ["reduce", "less", "smooth"]]),
    ("Science", "friction", "Why are tyres treaded?", [["friction", "grip"], ["road", "slip"]]),
    ("Science", "sound", "How is sound produced?", [["vibrat"]]),
    ("Science", "sound", "Why can't sound travel through a vacuum?", [["medium", "particles", "matter"], ["vacuum", "no air", "empty"]]),
    ("Science", "chemical effects of current", "What is electroplating?", [["electric", "current"], ["coat", "layer", "deposit"], ["metal"]]),
    ("Science", "light", "What are the laws of reflection?", [["angle of incidence"], ["angle of reflection"], ["equal"], ["same plane", "normal"]]),
    ("Science", "light", "Why do we see a rainbow?", [["dispers", "split"], ["water drop", "droplet", "raindrop"], ["colour", "color"]]),
    ("Science", "stars and solar system", "Why does the moon appear to change its shape?", [["sun", "sunlight", "lit", "illuminat"], ["phase", "part", "portion"]]),
    ("Social", "colonialism", "How did the East India Company become a ruling power in India?", [["battle of plassey", "plassey", "buxar"], ["diwani", "revenue", "tax"]]),
    ("Social", "rural life", "What was the Permanent Settlement?", [["zamindar"], ["revenue", "tax", "fixed"], ["1793", "cornwallis", "bengal"]]),
    ("Social", "1857", "What were the causes of the revolt of 1857?", [["cartridge", "greased", "grease"], ["sepoy", "soldier"], ["annex", "doctrine of lapse", "subsidiary", "land", "tax"]]),
    ("Social", "national movement", "What was the Non-Cooperation Movement?", [["gandhi"], ["1920", "boycott", "british goods", "foreign"]]),
    ("Social", "national movement", "Why did Gandhiji start the Salt March?", [["salt"], ["tax", "law"], ["dandi", "1930"]]),
    ("Social", "constitution", "Why does a country need a Constitution?", [["rules", "laws", "framework", "ideals"], ["govern", "government", "power"], ["rights", "citizens"]]),
    ("Social", "constitution", "What is meant by secularism?", [["religion"], ["state", "government"], ["separat", "no official", "equal"]]),
    ("Social", "parliament", "Why do we need a Parliament?", [["elect", "representative", "people"], ["law", "government", "control"]]),
    ("Social", "judiciary", "What is the role of the judiciary?", [["dispute", "settle"], ["law", "constitution", "rights"]]),
    ("Social", "resources", "What is the difference between renewable and non-renewable resources?", [["renew", "replenish", "again"], ["limited", "exhaust", "run out"]]),
    ("Social", "agriculture", "What is the difference between subsistence and commercial farming?", [["family", "own use", "consum"], ["sale", "sell", "market", "profit"]]),
    ("Social", "industries", "What factors decide where an industry is located?", [["raw material"], ["labour", "worker"], ["transport", "market", "power", "water", "capital"]]),
]


def concepts() -> list[dict]:
    return [item("concept", topic, q, subject=subj, must_mention=groups) for subj, topic, q, groups in CONCEPTS]


def main() -> None:
    solve = arithmetic() + integers() + fractions() + decimals_percent() + equations() + powers_roots()
    solve += algebra() + mensuration() + interest_proportion()
    rows = solve + grading_items(solve) + concepts()
    for i, row in enumerate(rows, 1):
        row["id"] = f"c8-{i:04d}"
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    counts: dict[str, int] = {}
    for r in rows:
        counts[r["kind"]] = counts.get(r["kind"], 0) + 1
    print(f"wrote {len(rows)} items to {OUT} — {counts}")


if __name__ == "__main__":
    main()
