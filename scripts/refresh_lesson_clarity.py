"""Rewrite saved lessons (every subject) in the clear wording of app/services/lesson_clarity.py.

New lessons get it when they are built, and a saved one gets it the first time it is opened; this
does the saved ones ahead of students. It uses the same Groq keys as live chats, so it is paced,
stops when the provider refuses, and carries on from there when run again. The lesson as it was is
copied to data/lesson_clarity/backup/ first.

    PYTHONPATH=. .venv/bin/python scripts/refresh_lesson_clarity.py --list            # no AI, no writes
    PYTHONPATH=. .venv/bin/python scripts/refresh_lesson_clarity.py --chapters 38     # one chapter
    PYTHONPATH=. .venv/bin/python scripts/refresh_lesson_clarity.py --max 20
    PYTHONPATH=. .venv/bin/python scripts/refresh_lesson_clarity.py --restore 38      # put the old ones back
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

BACKUP = Path("data/lesson_clarity/backup")


def _saved_chapters(tl) -> dict[int, int]:
    from app.services.image_service.storage_backend import get_document_storage_backend

    store = get_document_storage_backend()
    prefix = f"{tl._CACHE_PREFIX}/v{tl.LESSON_VERSION}/"
    out: dict[int, int] = {}
    if hasattr(store, "_client"):
        pages = store._client.get_paginator("list_objects_v2").paginate(Bucket=store.bucket, Prefix=store._key(prefix))
        keys = [o["Key"] for p in pages for o in p.get("Contents", [])]
    else:
        keys = [str(p) for p in Path(store._abs(prefix)).rglob("*.json")]
    for key in keys:
        cid = key.split("/")[-2]
        if cid.isdigit():
            out[int(cid)] = out.get(int(cid), 0) + 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapters", nargs="*", type=int, default=[], help="chapter upload ids (default: all with saved lessons)")
    ap.add_argument("--max", type=int, default=1000, help="lessons to rewrite this run")
    ap.add_argument("--pause", type=float, default=30.0, help="seconds between lessons")
    ap.add_argument("--list", action="store_true", help="only show what is left")
    ap.add_argument("--restore", nargs="*", type=int, help="put the backed-up lessons of these chapters back")
    ap.add_argument("--retry", action="store_true", help="also try again the steps whose new wording was refused")
    args = ap.parse_args()

    from dotenv import load_dotenv

    load_dotenv(".env")
    import app.services.topic_lesson as tl

    if args.restore is not None:
        for f in sorted(BACKUP.glob("*.json")):
            row = json.loads(f.read_text())
            if row["chapter"] in args.restore:
                tl._save(row["key"], row["data"])
                print("restored", row["chapter"], row["data"].get("topic"))
        return 0

    from app.core.database import SessionLocal
    from app.modules.catalog.models import TextbookUpload

    saved = _saved_chapters(tl)
    real = tl.plan_topic
    seen: dict = {}

    def saved_only(source, *, upload_id, topic_title, **kw):
        """Never builds a new lesson here, and keeps a copy of the saved one."""
        key = tl._plan_key(upload_id, topic_title, source)
        hit = tl._load(key)
        if not (hit or {}).get("plan"):
            return None, []
        seen.update(key=key, topic=topic_title)
        refused = any(st.get("clear_tried") for st in hit["plan"]["steps"])
        if hit.get("clarity_pass") == tl.CLARITY_PASS and not (args.retry and refused):
            seen["state"] = "clear"
            return None, []
        seen["state"] = "old"
        if args.list or seen["used"] >= args.max:
            return None, []
        seen["used"] += 1
        BACKUP.mkdir(parents=True, exist_ok=True)
        copy = BACKUP / f"{upload_id}_{key.rsplit('/', 1)[-1]}"
        if not copy.exists():
            copy.write_text(json.dumps({"chapter": int(upload_id), "key": key, "data": hit}, ensure_ascii=False))
        if refused and args.retry:
            hit = {**hit, "clarity_pass": 0, "plan": {**hit["plan"], "steps": [{k: v for k, v in st.items() if k != "clear_tried"} for st in hit["plan"]["steps"]]}}
            tl._mem[key] = hit  # saved again by clear_plan once they are rewritten
        seen["state"] = "run"
        return hit["plan"], []

    tl.plan_topic = saved_only
    tl._finish_later = lambda *a, **k: None  # this script is the one that comes back later
    seen["used"] = 0
    counts = {"clear": 0, "old": 0, "done": 0}
    failures = 0
    db = SessionLocal()
    try:
        chapters = [u for u in (db.get(TextbookUpload, i) for i in (args.chapters or sorted(saved))) if u]
        rows = [(u.id, getattr(u.board, "value", u.board), getattr(u.class_level, "value", u.class_level), u.subject_name, u.chapter or "") for u in chapters]
    finally:
        db.close()
    from app.modules.student_learning.topic_progress import list_chapter_topics

    for cid, board, cls, subject, chapter in rows:
        topics = [t for t in list_chapter_topics(chapter_id=cid, board=board, class_level=cls, subject_name=subject, chapter_name=chapter) if t.get("title")]
        for i in range(len(topics)):
            for k in ("state", "key", "topic"):
                seen.pop(k, None)
            t0 = time.time()
            again = lambda: tl.build_topic_lesson(board=board, class_level=cls, subject_name=subject, chapter_ids=[str(cid)], chapter_name=chapter, topic_index=i)  # noqa: E731
            again()
            state = seen.get("state")
            # Per-minute limit part-way through: finish this lesson before the next. Steps done are kept.
            for _ in range(5):
                if state != "run" or (tl._load(seen["key"]) or {}).get("clarity_pass") == tl.CLARITY_PASS:
                    break
                time.sleep(65)
                seen["used"] -= 1
                again()
            if state in ("clear", "old"):
                counts[state] += 1
            if state == "old" and args.list:
                print(f"  to do  {cls} {subject} ch{cid} {seen['topic'][:50]!r}", flush=True)
            if state != "run":
                continue
            entry = tl._load(seen["key"]) or {}
            steps = entry["plan"]["steps"]
            ok = entry.get("clarity_pass") == tl.CLARITY_PASS
            counts["done" if ok else "old"] += 1
            failures = 0 if ok else failures + 1
            print(f"  {'done' if ok else 'PART'}  {cls} {subject} ch{cid} {seen['topic'][:50]!r}: "
                  f"{sum(bool(s.get('clear')) for s in steps)}/{len(steps)} steps clearer ({time.time() - t0:.0f}s)", flush=True)
            if failures >= 3:
                print("Stopping: the AI keeps refusing (rate limit or daily quota). Run again later.", flush=True)
                print(counts)
                return 2
            time.sleep(args.pause if ok else max(args.pause, 75))
    tl.plan_topic = real
    print(counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
