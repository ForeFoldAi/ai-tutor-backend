"""Divide saved lessons into named parts and write the add-on lessons long topics are missing.

The saved lessons are not changed: parts go to _topic_parts/, add-ons are lessons of their own. Both are
also made when a student opens a topic; this does it ahead of them. It shares the AI's limits with live
chats, so it is paced, stops when the AI refuses, and carries on from there when run again.

    PYTHONPATH=. .venv/bin/python scripts/build_lesson_parts.py --list             # no AI, no writes
    PYTHONPATH=. .venv/bin/python scripts/build_lesson_parts.py --parts-only       # names only (cheap)
    PYTHONPATH=. .venv/bin/python scripts/build_lesson_parts.py --chapters 38      # with add-on lessons
"""

from __future__ import annotations

import argparse
import logging
import sys
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapters", nargs="*", type=int, default=[])
    ap.add_argument("--max", type=int, default=1000, help="lessons to work on this run")
    ap.add_argument("--pause", type=float, default=4.0)
    ap.add_argument("--gap", type=float, default=20.0, help="seconds between AI calls for add-on lessons")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--parts-only", action="store_true", help="do not write add-on lessons")
    args = ap.parse_args()
    from dotenv import load_dotenv

    load_dotenv(".env")
    import app.services.topic_lesson as tl
    from app.core.database import SessionLocal
    from app.modules.catalog.models import TextbookUpload
    from app.modules.student_learning.topic_progress import list_chapter_topics
    from app.services.lesson_parts import chapter_parts
    from refresh_lesson_clarity import _saved_chapters

    logging.getLogger("app.services.topic_lesson").setLevel(logging.INFO)
    from app.services import llm_client

    # Each key takes about one big request a minute: sent back to back they are refused, and live
    # chats with them. Spaced out, the five keys keep up and leave room for students.
    ask, last = llm_client.complete_sync, [0.0]

    def paced(*a, **kw):
        if not args.parts_only:
            time.sleep(max(0.0, last[0] + args.gap - time.time()))
            last[0] = time.time()
        return ask(*a, **kw)

    llm_client.complete_sync = paced
    real_texts, missing = tl.left_out_texts, {}

    def texts(*a):
        got = real_texts(*a)
        missing.update(n=len(got), texts=got, title=a[5])
        return got

    tl.left_out_texts = texts
    # The saved lessons are used exactly as they are: the rewrites that run when a student opens an
    # older one (clearer wording, pictures, boards) are for the add-on lessons only.
    plan_topic, clear_plan, with_boards = tl.plan_topic, tl.clear_plan, tl.with_boards
    addon = lambda title: "(continued " in title  # noqa: E731

    def saved_plan(source, *, upload_id, topic_title, **kw):
        if addon(topic_title) and args.parts_only:
            return None, []  # an add-on already written is still used
        if addon(topic_title):
            return plan_topic(source, upload_id=upload_id, topic_title=topic_title, **kw)
        return (tl._load(tl._plan_key(upload_id, topic_title, source)) or {}).get("plan"), []

    tl.plan_topic = saved_plan
    tl.clear_plan = lambda plan, source, **kw: clear_plan(plan, source, **kw) if addon(kw["topic_title"]) else plan
    tl.with_boards = lambda plan, source, **kw: with_boards(plan, source, **kw) if addon(kw["topic_title"]) else plan
    if args.list:
        tl._save = lambda *a, **k: None
        tl._write_extra_later = lambda *a, **k: None
        tl._PARTS_WAIT_SEC = 0.0
        tl._with_parts = lambda plan, *a, **k: plan
    db = SessionLocal()
    try:
        ups = [u for u in (db.get(TextbookUpload, i) for i in (args.chapters or sorted(_saved_chapters(tl)))) if u]
        rows = [(u.id, getattr(u.board, "value", u.board), getattr(u.class_level, "value", u.class_level), u.subject_name, u.chapter or "") for u in ups]
    finally:
        db.close()
    did = failed = 0
    for cid, board, cls, subject, chapter in rows:
        scope = dict(board=board, class_level=cls, subject_name=subject, chapter_ids=[str(cid)], chapter_name=chapter)
        topics = [t for t in list_chapter_topics(chapter_id=cid, board=board, class_level=cls, subject_name=subject, chapter_name=chapter) if t.get("title")]
        for row in tl.ready_topics(**scope):  # only saved lessons: none is written from nothing here
            if did >= args.max:
                print("Reached --max")
                return 0
            i = row["topic_index"]
            missing.update(n=0, texts=[], title="")

            def unwritten() -> int:
                keys = [tl._plan_key(str(cid), f"{missing['title']} (continued {k})", t) for k, t in enumerate(missing["texts"], 1)]
                return sum((tl._load(k) or {}).get("clarity_pass") != tl.CLARITY_PASS for k in keys)

            key = str(topics[i].get("key") or "")
            before = bool((chapter_parts(str(cid)).get(key) or {}).get("parts"))
            t0 = time.time()
            out = tl.build_topic_lesson(**scope, topic_index=i, extras_now=not args.list)
            if not out:
                print(f"  no lesson  ch{cid} {row['topic_title'][:50]!r}", flush=True)
                continue
            plan = out["plan"]
            parts = plan.get("parts") or []
            short = len(plan["steps"]) < 4
            left = 0 if args.parts_only or args.list else unwritten()
            for _ in range(3):  # every stage that worked is saved, so another go only does the rest
                if not left:
                    break
                print(f"    {left} add-on(s) unfinished after {time.time() - t0:.0f}s, going on", flush=True)
                plan = (tl.build_topic_lesson(**scope, topic_index=i, extras_now=True) or out)["plan"]
                parts, left = plan.get("parts") or [], unwritten()
            ok = (bool(parts) or short) and not left
            took = time.time() - t0
            names = " | ".join(f"{p['title']} ({p['count']})" for p in parts) or ("short lesson" if short else "NO PARTS")
            late = f", {left} NOT WRITTEN" if left else ""
            print(f"  ch{cid} {row['topic_title'][:45]!r} {len(plan['steps'])} steps, add-on texts {missing['n']}{late}: {names} ({took:.0f}s)", flush=True)
            if args.list:
                continue
            failed = 0 if ok else failed + 1
            if failed >= 2:
                print("Stopping: the AI keeps refusing (rate limit or daily quota). Run again later.")
                return 2
            if not before or took > 5:
                did += 1
                time.sleep(args.pause)
    print("done", did)
    return 0


if __name__ == "__main__":
    sys.exit(main())
