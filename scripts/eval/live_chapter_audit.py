#!/usr/bin/env python3
"""Live multi-turn audit of the chapter tutor (local code, production textbooks, live LLM).

For each chapter it plays a student: start the chapter, "next", a concept question, a
problem / lab / figure request, a wrong answer, "I still don't understand", "what's left",
and — in a fresh session — "continue where we stopped". Every turn's answer, images,
interactive panel, lab, mode and token use is saved to JSON for reading and scoring.

Read-only on production: telemetry rows, outline cache saves and image re-indexing are
switched off in this process. It DOES spend Groq quota (~8k tokens per turn).

  cd ai-tutor-backend
  .venv/bin/python scripts/eval/live_chapter_audit.py --plan scripts/eval/live_audit_plan.json \
      --out /tmp/audit.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

TOKENS: list[dict] = []


def _no_production_writes() -> None:
    import app.services.chapter_outline as outline
    import app.services.token_usage as usage

    def record(user_id, feature, model, prompt, completion):  # noqa: ANN001
        TOKENS.append({"feature": feature, "prompt": prompt, "completion": completion})

    usage.record_usage = record
    outline._save_cached = lambda *a, **k: None
    try:
        import app.services.image_service.multimodal_image_index as mm

        mm.ensure_multimodal_indexed = lambda *a, **k: 0
    except Exception:
        pass
    try:
        import app.services.problem_log as plog

        for name in dir(plog):
            if name.startswith(("log_", "record_", "append")):
                setattr(plog, name, lambda *a, **k: None)
    except Exception:
        pass


async def ask(chapter: dict, query: str, history: list[dict]) -> dict:
    from app.services.chat_service.qa import chapter_aware_qa_stream

    out: dict = {"q": query, "images": [], "math_lesson": None, "lab": None, "clean": None}
    meta: dict = {}

    async def imgs(rows):
        out["images"] = [
            {k: r.get(k) for k in ("figure_label", "caption", "display_caption", "page", "image_id", "score") if k in r}
            for r in (rows or [])
        ]

    async def clean(text):
        out["clean"] = text

    async def lesson(lesson, text):
        v = (lesson or {}).get("visualization") or {}
        out["math_lesson"] = v.get("visualizationType") if lesson else None

    async def lab(exp, text):
        e = (exp or {}).get("experiment") or {}
        out["lab"] = e.get("experimentType") if exp else None

    t0 = time.time()
    before = len(TOKENS)
    parts: list[str] = []
    try:
        async for tok in chapter_aware_qa_stream(
            query,
            collection_name=chapter["collection"],
            chapter_ids=[chapter["chapter_id"]],
            class_level=chapter["class_level"],
            board=chapter["board"],
            subject_name=chapter["subject"],
            chapter=chapter["chapter"],
            emit_related_images=imgs,
            emit_clean_answer=clean,
            emit_math_lesson=lesson,
            emit_science_experiment=lab,
            conversation_history=history or None,
            student_name="Asha",
            voice_mode=False,
            voice_metadata_out=meta,
        ):
            if isinstance(tok, str):
                parts.append(tok)
    except Exception as exc:  # keep going: the error is a finding
        out["error"] = f"{type(exc).__name__}: {exc}"
    out["answer"] = (out["clean"] or "".join(parts)).strip()
    out["seconds"] = round(time.time() - t0, 1)
    used = TOKENS[before:]
    out["tokens"] = sum(t["prompt"] + t["completion"] for t in used)
    out["llm_calls"] = [t["feature"] for t in used]
    out["meta"] = {k: meta.get(k) for k in ("answer_mode", "equations_verified", "ncert_answer_match", "math_engine_solved") if k in meta}
    return out


async def run_chapter(chapter: dict) -> dict:
    history: list[dict] = []
    turns = []
    for q in chapter["turns"]:
        if q == "__RESUME__":
            # New session: only the first two exchanges are remembered.
            hist = history[:4]
            res = await ask(chapter, "Let's continue from where we stopped last time.", hist)
            res["resume_from"] = [h["content"][:80] for h in hist if h["role"] == "user"]
        else:
            res = await ask(chapter, q, history)
            history += [{"role": "user", "content": q}, {"role": "assistant", "content": res["answer"]}]
        turns.append(res)
        print(f"  [{res['seconds']:>5}s {res['tokens']:>6} tok] {res['q'][:60]!r} -> {res['answer'][:90]!r}", flush=True)
    return {**{k: v for k, v in chapter.items() if k != "turns"}, "turns": turns}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="", help="comma-separated chapter ids")
    args = ap.parse_args()
    _no_production_writes()
    plan = json.loads(Path(args.plan).read_text())
    if args.only:
        keep = set(args.only.split(","))
        plan = [c for c in plan if c["chapter_id"] in keep]
    results = []
    out = Path(args.out)
    for ch in plan:
        print(f"## {ch['subject']} | {ch['chapter']}", flush=True)
        results.append(await run_chapter(ch))
        out.write_text(json.dumps(results, ensure_ascii=False, indent=1))
    total = sum(t["tokens"] for c in results for t in c["turns"])
    print(f"done: {len(results)} chapters, {sum(len(c['turns']) for c in results)} turns, {total} tokens")


if __name__ == "__main__":
    asyncio.run(main())
