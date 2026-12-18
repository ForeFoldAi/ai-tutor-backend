#!/usr/bin/env python3
"""Phase 3: Audit Science/EVS + Math textbook topics against interactive catalogs.

Writes evaluation/labs_math_audit.json with per-topic match status:
  ok | wrong | none | misleading

Usage (from ai-tutor-backend, with .env loaded):
  .venv/bin/python scripts/audit_labs_math_catalog.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")


def _is_science(subject: str) -> bool:
    s = (subject or "").lower()
    return any(k in s for k in ("science", "physics", "chemistry", "biology", "evs", "environmental"))


def _is_math(subject: str) -> bool:
    s = (subject or "").lower()
    return any(k in s for k in ("math", "algebra", "geometry", "arithmetic", "trigonometry", "calculus"))


def main() -> int:
    from sqlalchemy import text
    from app.core.database import SessionLocal
    from app.modules.student_learning.topic_progress import list_chapter_topics
    from app.services.science_experiment.experiment_catalog import match_science_experiment
    from app.services.math_lesson.visual_catalog import match_query_topic_visualization

    db = SessionLocal()
    rows = db.execute(
        text(
            """
            SELECT id, board, class_level, subject_name, chapter, file_name
            FROM textbook_uploads
            WHERE ocr_status = 'EMBEDDED' OR chunk_status = 'EMBEDDED' OR embedding_status = 'EMBEDDED'
            ORDER BY board, class_level, subject_name, id
            """
        )
    ).fetchall()

    report: list[dict] = []
    for r in rows:
        row = dict(r._mapping)
        subj = row["subject_name"] or ""
        if not (_is_science(subj) or _is_math(subj)):
            continue
        try:
            topics = list_chapter_topics(
                chapter_id=int(row["id"]),
                board=row["board"],
                class_level=row["class_level"],
                subject_name=subj,
                chapter_name=row["chapter"] or "",
            )
        except Exception as exc:
            report.append({**row, "error": str(exc), "topics": []})
            continue

        topic_rows = []
        for t in topics:
            title = str(t.get("title") or "").strip()
            if not title:
                continue
            entry: dict = {"title": title, "page": t.get("page")}
            if _is_science(subj):
                lesson = match_science_experiment(title, row["class_level"] or "")
                exp = (lesson or {}).get("experiment") or {}
                etype = str(exp.get("experimentType") or "")
                concept = str(lesson.get("conceptName") or "")
                # Heuristic: title tokens should overlap concept or type
                toks = set(re.findall(r"[a-z0-9]+", title.lower())) - {"the", "and", "of", "in", "a", "to"}
                hay = f"{concept} {etype}".lower()
                overlap = sum(1 for w in toks if w in hay)
                if not etype:
                    status = "none"
                elif overlap == 0 and len(toks) >= 2:
                    status = "misleading"
                else:
                    status = "ok"
                entry.update({"kind": "science", "status": status, "experimentType": etype, "conceptName": concept})
            else:
                hit = match_query_topic_visualization(title, class_level=row["class_level"] or "")
                if not hit:
                    entry.update({"kind": "math", "status": "none"})
                else:
                    entry.update(
                        {
                            "kind": "math",
                            "status": "ok",
                            "topicKey": hit.get("topicKey") or hit.get("conceptName") or hit.get("id"),
                        }
                    )
            topic_rows.append(entry)

        report.append(
            {
                "upload_id": row["id"],
                "board": row["board"],
                "class_level": row["class_level"],
                "subject_name": subj,
                "chapter": row["chapter"],
                "file_name": row["file_name"],
                "topics": topic_rows,
            }
        )

    out_dir = ROOT / "evaluation"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / "labs_math_audit.json"
    summary = {
        "chapters": len(report),
        "topics": sum(len(c.get("topics") or []) for c in report),
        "by_status": {},
    }
    for c in report:
        for t in c.get("topics") or []:
            st = t.get("status") or "unknown"
            summary["by_status"][st] = summary["by_status"].get(st, 0) + 1

    payload = {"summary": summary, "chapters": report}
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    md = out_dir / "labs_math_audit.md"
    lines = [
        "# Labs + Math visual audit",
        "",
        f"- Chapters scanned: {summary['chapters']}",
        f"- Topics: {summary['topics']}",
        f"- By status: {summary['by_status']}",
        "",
        "Fix order: misleading/wrong first, then none (high-frequency CBSE), then State.",
        "",
        f"Full JSON: `{out_path.name}`",
    ]
    md.write_text("\n".join(lines) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"wrote {out_path}")
    print(f"wrote {md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
