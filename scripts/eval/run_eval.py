"""Score the tutor on the Class 8 test set (Phase 5, items 24 and 25).

Offline — no LLM, no quota, runs in seconds; checks the code that grades students:

    .venv/bin/python scripts/eval/run_eval.py --offline

Online — asks the running backend (FastAPI on :8000) and scores its answers:

    EVAL_LOGIN_ID=... EVAL_LOGIN_PASSWORD=... \\
    .venv/bin/python scripts/eval/run_eval.py --channel chat --limit 40
    .venv/bin/python scripts/eval/run_eval.py --channel voice --limit 40 --save-baseline

Scores per answer (0–1 each):
  correct    maths: the final answer equals the key exactly; concepts: every must_mention group hit
  verified   every equation in the answer is true (SymPy)
  structured the answer has the expected shape (steps for problems; several parts for concepts)
  length     within the limit for its kind (voice is shorter)
Also records time to first token (voice) and total time, and fails (exit 1) when correctness
drops more than --tolerance below the saved baseline, or the median first-token time is over
--max-first-token seconds. With --reference FILE (JSONL of {"id", "answer"} from ChatGPT /
Claude for the same questions) the same scores are computed for the reference answers.

Groq's free tier allows ~150 answers a day across all keys (see project notes): keep --limit
small, run one channel at a time, and never run while students are using the tutor.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

HERE = Path(__file__).parent
TESTSET = HERE / "class8_testset.jsonl"
BASELINE = HERE / "baseline.json"
REPORTS = ROOT / "evaluation" / "reports"
API = os.environ.get("EVAL_API", "http://127.0.0.1:8000")

SUBJECT_NAMES = {  # Qdrant collections use the upload's full subject name (see project notes)
    "Mathematics": os.environ.get("EVAL_SUBJECT_MATH", "Mathematics - I"),
    "Science": os.environ.get("EVAL_SUBJECT_SCIENCE", "Science -  Curiosity"),
    "Social": os.environ.get("EVAL_SUBJECT_SOCIAL", "Social - Part-I"),
}
WORD_LIMITS = {("chat", "solve"): 450, ("chat", "concept"): 260, ("voice", "solve"): 160, ("voice", "concept"): 150}


def load(kind: str | None = None) -> list[dict]:
    rows = [json.loads(line) for line in TESTSET.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if kind is None or r["kind"] == kind]


# ----------------------------------------------------------------------------- offline
def offline() -> int:
    from app.services.answer_guard import check_in_verdict
    from app.services.answer_match import exact_verdict

    rows = load("grade")
    by_topic: dict[str, list[int]] = {}
    false_praise = 0
    misses: list[str] = []
    for r in rows:
        history = [{"role": "assistant", "content": r["question"]}]
        v = check_in_verdict(r["student"], history)
        got = v.verdict if v else exact_verdict(r["expected"], r["student"])
        ok = got == r["verdict"]
        by_topic.setdefault(r["topic"], []).append(int(ok))
        if r["verdict"] == "INCORRECT" and got == "CORRECT":
            false_praise += 1
        if not ok and len(misses) < 15:
            misses.append(f'{r["topic"]}: asked {r["question"]!r} said {r["student"]!r} -> {got} (want {r["verdict"]})')
    total = sum(sum(v) for v in by_topic.values())
    print(f"GRADING  {total}/{len(rows)} correct verdicts, wrong answers called correct: {false_praise}")
    for topic, vals in sorted(by_topic.items()):
        print(f"  {topic:28} {sum(vals):4}/{len(vals)}")
    if misses:
        print("examples of misses (None = could not grade exactly; the LLM grader decides those):")
        for m in misses:
            print("  ", m)
    return 1 if false_praise else 0


# ----------------------------------------------------------------------------- online
def _http(method: str, url: str, body: dict | None = None, token: str = "", timeout: int = 240):
    req = urllib.request.Request(
        url,
        data=None if body is None else json.dumps(body).encode(),
        method=method,
        headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {token}"} if token else {})},
    )
    return urllib.request.urlopen(req, timeout=timeout)


def login() -> str:
    ident, pw = os.environ.get("EVAL_LOGIN_ID"), os.environ.get("EVAL_LOGIN_PASSWORD")
    if not ident or not pw:
        sys.exit("Set EVAL_LOGIN_ID and EVAL_LOGIN_PASSWORD (a student test account).")
    with _http("POST", f"{API}/auth/login", {"email": ident, "password": pw}, timeout=30) as r:
        return json.loads(r.read())["access_token"]


def ask(token: str, row: dict, channel: str) -> dict:
    body = {
        "query": row["question"],
        "board": os.environ.get("EVAL_BOARD", "CBSE"),
        "class_level": os.environ.get("EVAL_CLASS", "CLASS_8"),
        "subject_name": SUBJECT_NAMES.get(row["subject"], row["subject"]),
        "chapter_ids": json.loads(os.environ.get("EVAL_CHAPTER_IDS", "[]")),
        "conversation_history": [],
        "voice_mode": channel == "voice",
    }
    t0 = time.time()
    first = None
    tokens: list[str] = []
    clean = ""
    try:
        with _http("POST", f"{API}/auth/chat/stream", body, token=token) as r:
            for raw in r:
                line = raw.decode(errors="replace").strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except json.JSONDecodeError:
                    continue
                typ = ev.get("type")
                if typ == "token" and ev.get("content"):
                    first = first or time.time() - t0
                    tokens.append(ev["content"])
                elif typ in ("clean_answer",):
                    clean = ev.get("content") or clean
                elif typ in ("math_lesson", "science_experiment") and ev.get("clean_answer"):
                    clean = ev["clean_answer"]
    except (urllib.error.URLError, TimeoutError) as exc:
        return {"answer": "", "error": str(exc)[:200], "first_token_s": None, "total_s": time.time() - t0}
    return {"answer": clean or "".join(tokens), "error": None, "first_token_s": first, "total_s": time.time() - t0}


_FINAL_RE = re.compile(
    r"(?:answer|result|total|so|therefore|hence|=)\s*(?:is|=|:)?\s*\**\s*([-−]?[\d.,/ ]+(?:\s*x\s*[-+]\s*\d+)?|x\s*=\s*[-−]?[\d./]+)",
    re.I,
)


def final_answer_ok(expected: str, answer: str) -> bool:
    from app.services.answer_match import exact_verdict

    text = re.sub(r"\\\(|\\\)|\\\[|\\\]|\$", " ", answer or "")
    text = re.sub(r"\\d?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", text)
    tail = " ".join(re.split(r"(?<=[.!?])\s+", text.strip())[-3:])
    # Try the stated final answer first, then the last sentences as a whole.
    for cand in [m.group(1) for m in _FINAL_RE.finditer(text)][-2:][::-1] + [tail]:
        if exact_verdict(expected, cand) == "CORRECT":
            return True
    return False


def score(row: dict, answer: str, channel: str) -> dict:
    from app.services.equation_check import check_equations

    words = len(answer.split())
    eq = check_equations(answer)
    if row["kind"] == "solve":
        correct = final_answer_ok(row["expected"], answer)
        structured = len(re.findall(r"=|\bstep\b", answer, re.I)) >= (1 if channel == "voice" else 2)
    else:
        low = answer.lower()
        groups = row.get("must_mention") or []
        correct = all(any(w in low for w in g) for g in groups) if groups else bool(answer)
        parts = len([p for p in re.split(r"\n\s*\n|\*\*[^*]+\*\*", answer) if p.strip()])
        structured = parts >= 2 if channel == "chat" else len(re.findall(r"[.!?]", answer)) >= 2
    limit = WORD_LIMITS.get((channel, row["kind"]), 300)
    return {
        "correct": int(correct),
        "verified": int(eq.ok),
        "structured": int(structured),
        "length": int(0 < words <= limit),
        "words": words,
    }


def summarise(rows: list[dict]) -> dict:
    def mean(key: str) -> float:
        vals = [r["score"][key] for r in rows if r.get("score")]
        return round(100 * sum(vals) / len(vals), 1) if vals else 0.0

    firsts = [r["first_token_s"] for r in rows if r.get("first_token_s")]
    return {
        "n": len(rows),
        "correct_pct": mean("correct"),
        "verified_pct": mean("verified"),
        "structured_pct": mean("structured"),
        "length_pct": mean("length"),
        "median_first_token_s": round(statistics.median(firsts), 2) if firsts else None,
        "median_total_s": round(statistics.median([r["total_s"] for r in rows if r.get("total_s")]), 2) if rows else None,
        "errors": sum(1 for r in rows if r.get("error")),
    }


def online(args: argparse.Namespace) -> int:
    rows = [r for r in load() if r["kind"] in ("solve", "concept")]
    if args.topic:
        rows = [r for r in rows if args.topic.lower() in r["topic"].lower()]
    # Spread the limit across topics so a small run still covers the syllabus.
    picked, seen = [], {}
    for r in rows:
        if seen.get(r["topic"], 0) < max(1, args.limit // 20):
            picked.append(r)
            seen[r["topic"]] = seen.get(r["topic"], 0) + 1
        if len(picked) >= args.limit:
            break
    token = login()
    refs = {}
    if args.reference:
        refs = {j["id"]: j["answer"] for j in map(json.loads, Path(args.reference).read_text().splitlines()) if j}
    results = []
    for i, row in enumerate(picked, 1):
        res = ask(token, row, args.channel)
        res["score"] = score(row, res["answer"], args.channel) if res["answer"] else None
        if row["id"] in refs:
            res["reference_score"] = score(row, refs[row["id"]], args.channel)
        results.append({**row, **res})
        s = res["score"] or {}
        print(f"[{i}/{len(picked)}] {row['topic']:24} correct={s.get('correct')} verified={s.get('verified')} "
              f"words={s.get('words')} first={res['first_token_s'] and round(res['first_token_s'], 1)}s", flush=True)
        time.sleep(args.pause)
    summary = summarise(results)
    ref_rows = [{"score": r["reference_score"]} for r in results if r.get("reference_score")]
    if ref_rows:
        summary["reference"] = summarise(ref_rows)
    print(json.dumps(summary, indent=2))
    REPORTS.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M")
    out = REPORTS / f"class8_eval_{args.channel}_{stamp}.json"
    out.write_text(json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False))
    print(f"report: {out}")

    status = 0
    baseline = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    prev = baseline.get(args.channel)
    if prev and summary["correct_pct"] < prev["correct_pct"] - args.tolerance:
        print(f"FAIL: correctness {summary['correct_pct']}% is below the baseline {prev['correct_pct']}%")
        status = 1
    first = summary["median_first_token_s"]
    if args.channel == "voice" and first and first > args.max_first_token:
        print(f"FAIL: median first word after {first}s (limit {args.max_first_token}s)")
        status = 1
    if args.save_baseline and status == 0:
        baseline[args.channel] = summary
        BASELINE.write_text(json.dumps(baseline, indent=2))
        print(f"baseline saved for {args.channel}")
    return status


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--offline", action="store_true", help="grade-code checks only, no LLM calls")
    ap.add_argument("--channel", choices=("chat", "voice"), default="chat")
    ap.add_argument("--limit", type=int, default=30)
    ap.add_argument("--topic", default="")
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between questions (rate limits)")
    ap.add_argument("--reference", default="", help="JSONL of ChatGPT/Claude answers {id, answer}")
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--tolerance", type=float, default=2.0, help="allowed drop in correctness (points)")
    ap.add_argument("--max-first-token", type=float, default=float(os.environ.get("EVAL_MAX_FIRST_TOKEN_S", "4.0")))
    args = ap.parse_args()
    sys.exit(offline() if args.offline else online(args))


if __name__ == "__main__":
    main()
