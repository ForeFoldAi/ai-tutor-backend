#!/usr/bin/env python3
"""One-shot backfill: mark page-chrome / reprint banners decorative.

Reads image bytes from S3 only (no local uploads/ fallback).
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BACKEND_ROOT = Path(__file__).resolve().parents[1]
os.chdir(BACKEND_ROOT)
sys.path.insert(0, str(BACKEND_ROOT))

from dotenv import load_dotenv

load_dotenv(BACKEND_ROOT / ".env")

import app.modules.users.models  # noqa: F401

from sqlalchemy import select, text
from sqlalchemy.orm import selectinload

from app.core.database import SessionLocal
from app.modules.catalog.models import TextbookImage, TextbookUpload
from app.services.image_service.junk_figure_filter import (
    caption_looks_like_page_chrome,
    classify_page_chrome_bytes,
)
from app.services.image_service.storage_backend import S3StorageBackend, get_storage_backend
from app.services.image_service.textbook_image_extraction import image_storage_key

APPLY = "--apply" in sys.argv
WORKERS = 16


def main() -> int:
    backend = get_storage_backend()
    print(f"storage backend: {type(backend).__name__}", flush=True)
    if not isinstance(backend, S3StorageBackend):
        print("ERROR: STORAGE_BACKEND is not S3 — refusing to scan local disk", flush=True)
        return 2

    db = SessionLocal()
    try:
        rows = list(
            db.scalars(
                select(TextbookImage)
                .join(TextbookUpload, TextbookUpload.id == TextbookImage.textbook_upload_id)
                .where(
                    TextbookImage.content_kind == "figure",
                    TextbookImage.is_decorative.is_(False),
                )
                .options(selectinload(TextbookImage.upload))
            )
        )
        print(f"live figures: {len(rows)} (S3-only)", flush=True)

        newly: list[tuple[int, str]] = []
        # Caption-only chrome needs no S3 I/O.
        need_bytes: list[TextbookImage] = []
        for row in rows:
            if caption_looks_like_page_chrome(row.caption) and not (
                row.figure_number or ""
            ).strip():
                newly.append((row.id, "reprint_banner"))
            else:
                need_bytes.append(row)
        print(
            f"caption chrome: {len(newly)}; S3 geometry checks: {len(need_bytes)}",
            flush=True,
        )

        missing = 0
        done = 0

        def _scan(row: TextbookImage) -> tuple[int, str | None, bool]:
            data = backend.get_bytes(image_storage_key(row.upload, row.file_name))
            if not data:
                return row.id, None, False
            reason = classify_page_chrome_bytes(
                data, caption=row.caption, figure_number=row.figure_number
            )
            return row.id, reason, True

        with ThreadPoolExecutor(max_workers=WORKERS) as ex:
            futs = [ex.submit(_scan, row) for row in need_bytes]
            for fut in as_completed(futs):
                img_id, reason, ok = fut.result()
                done += 1
                if not ok:
                    missing += 1
                elif reason:
                    newly.append((img_id, reason))
                if done % 500 == 0 or done == len(need_bytes):
                    print(
                        f"  S3 scanned {done}/{len(need_bytes)}… "
                        f"flagged={len(newly)} missing={missing}",
                        flush=True,
                    )

        print(
            f"page chrome to flag: {len(newly)} (missing_in_s3={missing})",
            flush=True,
        )
        if APPLY and newly:
            for img_id, reason in newly:
                db.execute(
                    text(
                        """
                        UPDATE textbook_images
                        SET is_decorative = true,
                            educational_role = 'decorative',
                            educational_tags = left(
                              concat(
                                'junk:', :reason,
                                CASE
                                  WHEN educational_tags IS NULL OR educational_tags = '' THEN ''
                                  ELSE concat(
                                    '|',
                                    regexp_replace(educational_tags, '(^|\\|)junk:[^|]+', '', 'g')
                                  )
                                END
                              ),
                              256
                            )
                        WHERE id = :id AND is_decorative = false
                        """
                    ),
                    {"id": img_id, "reason": reason},
                )
            db.commit()
            print(f"APPLIED {len(newly)}", flush=True)
        elif APPLY:
            print("Nothing to apply", flush=True)
        else:
            print("DRY RUN (pass --apply to write)", flush=True)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
