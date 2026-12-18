"""Live check of lesson pictures: plan a few short Maths/Science topics with the real planner and
report, per step, which picture it chose, whether the picture survived every check, and why not.

Costs real LLM quota (one plan + polish + deepen per topic, ~15-20k tokens each), so it runs a
handful of topics, one at a time, with a pause between them. Nothing is saved: the plan cache
(production S3) is stubbed out.

    PYTHONPATH=. .venv/bin/python scripts/eval/scene_live_eval.py            # 3 topics
    PYTHONPATH=. .venv/bin/python scripts/eval/scene_live_eval.py --all      # all of them
    PYTHONPATH=. .venv/bin/python scripts/eval/scene_live_eval.py --only hcf
Writes data/scene_live_eval.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import app.services.topic_lesson as tl

TOPICS = {
    "area": ("6", "Mathematics", "Mensuration", "Area of a rectangle",
             "The area of a rectangle is the number of unit squares that cover it. A rectangle 8 cm long and "
             "5 cm wide is covered by 8 × 5 = 40 unit squares, so its area is 40 square centimetres. "
             "Area of a rectangle = length × breadth. Example: a room is 6 m long and 4 m wide. Its floor "
             "area is 6 × 4 = 24 square metres."),
    "hcf": ("6", "Mathematics", "Playing with Numbers", "Highest Common Factor",
            "The Highest Common Factor (HCF) of two numbers is the greatest number that divides both. The "
            "factors of 12 are 1, 2, 3, 4, 6 and 12. The factors of 18 are 1, 2, 3, 6, 9 and 18. The common "
            "factors are 1, 2, 3 and 6, so the HCF of 12 and 18 is 6. The LCM of 12 and 18 is 36."),
    "refraction": ("10", "Science", "Light - Reflection and Refraction", "Refraction of light",
                   "Light bends when it goes from one medium into another. This is refraction. When a ray goes "
                   "from air into glass at an angle of incidence of 30°, it bends towards the normal. Glass "
                   "has refractive index 1.5. The angle of refraction is about 19°."),
    "pythagoras": ("7", "Mathematics", "The Triangle and its Properties", "Pythagoras property",
                   "In a right-angled triangle, the square on the hypotenuse equals the sum of the squares on "
                   "the other two sides. If the two shorter sides are 3 cm and 4 cm, then 3² + 4² = 9 + 16 = "
                   "25 = 5², so the hypotenuse is 5 cm."),
    "ohm": ("10", "Science", "Electricity", "Ohm's law",
            "The current through a conductor is proportional to the potential difference across it: V = IR. "
            "A 12 V battery is connected to a 4 Ω resistor. The current is I = V / R = 12 / 4 = 3 A."),
    "molecule": ("9", "Science", "Atoms and Molecules", "Molecular mass",
                 "The molecular mass of a substance is the sum of the atomic masses of all the atoms in a "
                 "molecule. Water, H2O, has two hydrogen atoms (1 u each) and one oxygen atom (16 u). Its "
                 "molecular mass is 2 × 1 + 16 = 18 u."),
}


def run(name: str) -> dict:
    cls, subject, chapter, title, source = TOPICS[name]
    store: dict = {}
    tl._load = lambda key: store.get(key)  # type: ignore[assignment]
    tl._save = lambda key, data: store.__setitem__(key, data)  # type: ignore[assignment]
    t0 = time.time()
    plan, warnings = tl.plan_topic(
        source, upload_id="eval", topic_title=title, chapter_name=chapter, subject_name=subject,
        class_level=cls, figure_keys=set(),
    )
    steps = []
    for st in (plan or {}).get("steps") or []:
        sc = st.get("scene")
        steps.append({
            "title": st.get("title"),
            "explain": st.get("explain"),
            "scene": sc and {"template": sc["template"], "params": sc["params"]},
            "unverified": st.get("unverified"),
        })
    scene_notes = [w for w in warnings if "scene" in w or "corrected" in w or "arithmetic" in w or "rewrote" in w]
    return {"topic": name, "class": cls, "seconds": round(time.time() - t0, 1), "planned": bool(plan),
            "steps": steps, "scene_notes": scene_notes}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--pause", type=float, default=20.0, help="seconds between topics (per-minute quota)")
    a = ap.parse_args()
    names = a.only or (list(TOPICS) if a.all else ["area", "hcf", "refraction"])
    out = []
    for i, n in enumerate(names):
        if i:
            time.sleep(a.pause)
        try:
            r = run(n)
        except Exception as exc:  # noqa: BLE001 - report and go on
            r = {"topic": n, "error": f"{type(exc).__name__}: {exc}"}
        out.append(r)
        kept = [s["scene"]["template"] for s in r.get("steps", []) if s.get("scene")]
        print(f"{n}: {len(r.get('steps', []))} steps, pictures kept {kept}, notes {r.get('scene_notes') or r.get('error')}")
    Path("data").mkdir(exist_ok=True)
    Path("data/scene_live_eval.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    total = sum(1 for r in out for s in r.get("steps", []) if s.get("scene"))
    print(f"pictures kept: {total} across {len(out)} topics -> data/scene_live_eval.json")
    return 0 if all(r.get("planned") for r in out) else 1


if __name__ == "__main__":
    sys.exit(main())
