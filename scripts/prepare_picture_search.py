"""Work out picture-search data for every chapter once, so no student waits for it.

    python scripts/prepare_picture_search.py

Reads captions from the database, writes only local files in data/caption_vectors. It never touches
textbooks or their vectors. Safe to stop and start again: finished chapters are skipped.
"""
import os
import sys
import time

os.environ["PGOPTIONS"] = "-c default_transaction_read_only=on"
sys.path.insert(0, ".")

from sqlalchemy import text

from app.core.database import SessionLocal
from app.services.image_service.caption_search import _chapter_index, _cache

if __name__ == "__main__":
    import torch

    torch.set_num_threads(2)  # leave the processor to the students
    with SessionLocal() as db:
        ids = [r[0] for r in db.execute(text("select distinct textbook_upload_id from textbook_images order by 1 desc"))]
    for n, i in enumerate(ids, 1):
        began = time.time()
        try:
            _chapter_index([i])
        except Exception as exc:
            print("chapter", i, "failed:", type(exc).__name__, flush=True)
        _cache.clear()
        if time.time() - began > 2:
            print(f"{n}/{len(ids)} chapter {i}: {time.time() - began:.0f} s", flush=True)
    print("done", len(ids))
