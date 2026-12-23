"""Build or refresh lesson pictures for every Maths topic, ahead of students opening them.

For each Maths chapter upload and each of its topics this runs the same pipeline as the app
(`build_topic_lesson`): a topic with no saved plan is planned (about 15-20k LLM tokens); a saved
plan from an older picture pass only gets the picture pass again (a few thousand tokens); an
up-to-date plan costs nothing. Plans are saved to the shared plan store, exactly as when a student
opens the topic.

Live students use the same Groq keys, so the run is paced and stops on its own when the provider
starts refusing (rate limit or daily quota). Progress is kept in a state file: run it again (the
next day, for new plans) and it carries on where it stopped.

    PYTHONPATH=. .venv/bin/python scripts/refresh_lesson_pictures.py --cached-only      # cheap pass
    PYTHONPATH=. .venv/bin/python scripts/refresh_lesson_pictures.py --max-new 8        # + 8 new plans
    PYTHONPATH=. .venv/bin/python scripts/refresh_lesson_pictures.py --classes 8 9 --report

Writes data/lesson_pictures/state.json (done topics) and report.json (steps pictured per topic).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

OUT = Path("data/lesson_pictures")
STATE = OUT / "state.json"
REPORT = OUT / "report.json"
# "minutes", "3.2", "(i)": fragments, not topic headings (real one-word topics are capitalised).
BAD_TITLE_RE = re.compile(r"^(?:[a-z][a-z]*|[\W\d]+|\(?[ivx]+\)|or [\d.]+|.*=)$")


def _maths_chapters(classes: set[str]) -> list[dict]:
    from app.core.database import SessionLocal
    from app.modules.catalog.models import TextbookUpload
    from app.modules.student_learning.topic_progress import list_chapter_topics

    db = SessionLocal()
    try:
        rows = db.query(TextbookUpload).filter(TextbookUpload.subject_name.ilike("%math%")).order_by(TextbookUpload.id).all()
        out = []
        for u in rows:
            board = getattr(u.board, "value", u.board)
            cls = getattr(u.class_level, "value", u.class_level)
            if classes and cls.replace("CLASS_", "") not in classes:
                continue
            try:
                topics = list_chapter_topics(
                    chapter_id=u.id, board=board, class_level=cls, subject_name=u.subject_name, chapter_name=u.chapter or ""
                )
            except Exception as exc:  # noqa: BLE001 - one broken chapter must not stop the run
                print(f"  ! chapter {u.id}: topics unavailable ({exc})", flush=True)
                continue
            out.append({"id": u.id, "board": board, "cls": cls, "subject": u.subject_name, "chapter": u.chapter or "",
                        "topics": [t["title"] for t in topics]})
        return out
    finally:
        db.close()


def _load_json(path: Path, default):
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return default


def _coverage(plan: dict | None) -> dict:
    steps = (plan or {}).get("steps") or []
    pictured = sum(1 for s in steps if s.get("scene"))
    labs = sum(1 for s in steps if s.get("interactive") and not s.get("scene"))
    return {"steps": len(steps), "pictured": pictured, "labs": labs}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--classes", nargs="*", default=[], help="e.g. 8 9 (default: all)")
    ap.add_argument("--cached-only", action="store_true", help="only refresh topics that already have a plan")
    ap.add_argument("--max-new", type=int, default=0, help="new plans to build this run (each ~15-20k tokens)")
    ap.add_argument("--topic", default="", help="only topics whose title contains this")
    ap.add_argument("--pause", type=float, default=45.0, help="seconds between LLM-using topics")
    ap.add_argument("--max-failures", type=int, default=3, help="stop after this many provider failures in a row")
    ap.add_argument("--check", action="store_true", help="no LLM: list topics whose text or title is unusable")
    ap.add_argument("--report", action="store_true", help="only print coverage from the last report")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    report: dict = _load_json(REPORT, {})
    if args.report:
        _print_summary(report)
        return 0

    import app.services.topic_lesson as tl

    state: dict = _load_json(STATE, {"done": {}})
    chapters = _maths_chapters(set(args.classes))
    total = sum(len(c["topics"]) for c in chapters)
    print(f"{len(chapters)} maths chapters, {total} topics", flush=True)

    # Know, per topic, whether it would cost a new plan, a picture pass, or nothing.
    real_plan_topic = tl.plan_topic
    seen: dict = {}

    def plan_topic(source, *, upload_id, topic_title, **kw):
        seen["reached"] = True
        if args.check:
            seen["skipped"] = True
            return None, []
        text_hash = hashlib.sha1(f"{topic_title}\n{source}".encode("utf-8")).hexdigest()[:16]
        hit = tl._load(tl._cache_key(upload_id, text_hash))
        if not hit or not hit.get("plan"):
            seen["kind"] = "new"
            if args.cached_only or seen.get("new_used", 0) >= args.max_new:
                seen["skipped"] = True
                return None, ["skipped: no saved plan"]
            seen["new_used"] = seen.get("new_used", 0) + 1
        elif hit.get("scene_pass") == tl.SCENE_PASS and hit.get("deepened") and hit.get("polished", True):
            seen["kind"] = "fresh"
        else:
            seen["kind"] = "refresh"
        plan, warnings = real_plan_topic(source, upload_id=upload_id, topic_title=topic_title, **kw)
        # Plan saved but the provider refused a later pass: not finished, so not marked done.
        seen["partial"] = any(re.search(r"(scene pass|worked pass|polish|deepen) failed|scene retry skipped", w) for w in warnings)
        return plan, warnings

    # Read each chapter's text once, not once per topic (only the current chapter is kept).
    import app.modules.student_learning.topic_progress as tp

    real_outline, last = tp.chapter_outline_and_chunks, {}

    def outline_once(**kw):
        if last.get("id") != kw["chapter_id"]:
            last.update(id=kw["chapter_id"], value=real_outline(**kw))
        return last["value"]

    tp.chapter_outline_and_chunks = outline_once
    if args.check:
        tl.topic_figures = lambda *_a, **_k: {}
    tl.plan_topic = plan_topic  # build_topic_lesson looks it up at call time

    failures = 0
    counts = {"new": 0, "refresh": 0, "fresh": 0, "skipped": 0, "no_text": 0, "bad_title": 0, "rejected": 0, "failed": 0}
    unusable: list[dict] = []
    for ch in chapters:
        for i, title in enumerate(ch["topics"]):
            tid = f"{ch['id']}:{i}"
            if args.topic.lower() not in title.lower():
                continue
            if state["done"].get(tid) == tl.SCENE_PASS:
                counts["fresh"] += 1
                continue
            if BAD_TITLE_RE.search(title.strip()):
                # A stray word picked up as a heading: a plan for it would waste quota.
                counts["bad_title"] += 1
                unusable.append({"id": tid, "class": ch["cls"], "chapter": ch["chapter"], "topic": title, "why": "bad title"})
                continue
            for k in ("kind", "skipped", "reached", "partial"):
                seen.pop(k, None)
            t0 = time.time()
            try:
                lesson = tl.build_topic_lesson(
                    board=ch["board"], class_level=ch["cls"], subject_name=ch["subject"], chapter_ids=[str(ch["id"])],
                    chapter_name=ch["chapter"], topic_index=i,
                )
            except Exception as exc:  # noqa: BLE001
                lesson, err = None, f"{type(exc).__name__}: {exc}"
            else:
                err = ""
            kind = seen.get("kind", "?")
            plan = (lesson or {}).get("plan")
            if plan:
                cov = _coverage(plan)
                report[tid] = {"class": ch["cls"], "chapter": ch["chapter"], "topic": title, **cov}
                counts[kind if kind in counts else "fresh"] += 1
                if seen.get("partial"):
                    failures += 1
                else:
                    state["done"][tid] = tl.SCENE_PASS
                    failures = 0
                print(f"  {kind:7} {ch['cls']} ch{ch['id']} t{i} {title[:40]!r}: {cov['pictured']}+{cov['labs']}/{cov['steps']} "
                      f"({time.time() - t0:.0f}s)", flush=True)
            elif seen.get("skipped"):
                counts["skipped"] += 1
            elif not err and not seen.get("reached"):
                # Never got to the AI: the topic's heading or text was not found in the chapter.
                counts["no_text"] += 1
                unusable.append({"id": tid, "class": ch["cls"], "chapter": ch["chapter"], "topic": title, "why": "no text"})
            elif not err:
                counts["rejected"] += 1
                print(f"  REJECTED {ch['cls']} ch{ch['id']} t{i} {title[:40]!r} (plan failed its checks)", flush=True)
            else:
                counts["failed"] += 1
                # 413 = this one topic is too long for the provider; it says nothing about the next.
                if "413" not in err:
                    failures += 1
                print(f"  FAILED  {ch['cls']} ch{ch['id']} t{i} {title[:40]!r} {err[:200]}", flush=True)
            if failures >= args.max_failures:
                print("Stopping: the provider failed repeatedly (see the errors above). Run again later.", flush=True)
                _save(state, report)
                _print_summary(report, counts)
                return 2
            if not args.check:
                _save(state, report)
            if failures:
                time.sleep(max(args.pause, 90))  # per-minute limit: let it clear before the next topic
            elif kind in ("new", "refresh") and plan:
                time.sleep(args.pause)
    if args.check:
        (OUT / f"unusable_{'_'.join(args.classes) or 'all'}.json").write_text(json.dumps(unusable, indent=1, ensure_ascii=False))
    _print_summary(report, counts)
    if args.max_new and seen.get("new_used", 0) >= args.max_new:
        print(f"Reached --max-new {args.max_new}.", flush=True)
    return 0


def _save(state: dict, report: dict) -> None:
    STATE.write_text(json.dumps(state, indent=1))
    REPORT.write_text(json.dumps(report, indent=1, ensure_ascii=False))


def _print_summary(report: dict, counts: dict | None = None) -> None:
    if counts:
        print("run:", ", ".join(f"{k} {v}" for k, v in counts.items()), flush=True)
    steps = sum(r["steps"] for r in report.values())
    pic = sum(r["pictured"] for r in report.values())
    labs = sum(r["labs"] for r in report.values())
    print(f"topics with a plan: {len(report)} | steps {steps} | pictured {pic} | labs {labs} | "
          f"with a visual {100 * (pic + labs) / steps:.0f}%" if steps else "no plans yet", flush=True)


if __name__ == "__main__":
    sys.exit(main())
