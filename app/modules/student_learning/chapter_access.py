"""Which textbook chapters (textbook_uploads ids) a student may use in tutor chat / voice.

Chat endpoints take board / class / subject / chapter ids from the client, so without this
any signed-in user could read another school's or class's textbook through the tutor.
Only STUDENT accounts are restricted; tutors and admins keep full access.
"""
from __future__ import annotations

import logging
import os
import threading
import time

from fastapi import HTTPException, status

logger = logging.getLogger(__name__)

_TTL_SEC = 120.0
_cache: dict[int, tuple[float, frozenset[int]]] = {}
_lock = threading.Lock()

CHAPTER_ACCESS_DENIED = "This chapter isn't part of your subjects. Pick a chapter from My Learning."


def _enforced() -> bool:
    return os.environ.get("CHAPTER_ACCESS_ENFORCE", "true").lower() not in ("0", "false", "no")


def _is_student(user) -> bool:
    role = str(getattr(user, "role", "") or "").upper()
    return role.endswith("STUDENT")


def allowed_chapter_ids(db, user) -> frozenset[int]:
    """Chapter ids across the student's enrolled subjects (cached briefly per user)."""
    uid = int(user.id)
    now = time.monotonic()
    with _lock:
        hit = _cache.get(uid)
        if hit and now - hit[0] < _TTL_SEC:
            return hit[1]
    from app.modules.student_learning.enrollment import list_enrolled_subjects

    subjects, _scope = list_enrolled_subjects(db, user)
    ids = frozenset(int(ch.id) for s in subjects for ch in (s.chapters or []) if ch.id is not None)
    with _lock:
        _cache[uid] = (now, ids)
        if len(_cache) > 20_000:
            for k in [k for k, v in _cache.items() if now - v[0] >= _TTL_SEC]:
                _cache.pop(k, None)
    return ids


def forget_user(user_id: int) -> None:
    """Drop the cached set (call after enrollment / book choice changes)."""
    with _lock:
        _cache.pop(int(user_id), None)


def assert_chapter_access(db, user, chapter_ids) -> None:
    """Raise 403 when a student asks about a chapter outside their subjects.

    A failure to resolve enrollment logs and lets the request through: a bug in the
    enrollment lookup must not take the tutor down for every student.
    """
    if not _enforced() or not _is_student(user):
        return
    wanted: set[int] = set()
    for c in chapter_ids or []:
        s = str(c).strip()
        if s.isdigit():
            wanted.add(int(s))
    if not wanted:
        return
    try:
        allowed = allowed_chapter_ids(db, user)
    except Exception as exc:  # pragma: no cover - defensive
        logger.warning("chapter access lookup failed for user %s: %s", getattr(user, "id", "?"), exc)
        return
    if not wanted.issubset(allowed):
        # Enrollment may have changed in the last couple of minutes — recheck once uncached.
        forget_user(user.id)
        try:
            allowed = allowed_chapter_ids(db, user)
        except Exception as exc:  # pragma: no cover
            logger.warning("chapter access recheck failed: %s", exc)
            return
    missing = wanted - allowed
    if missing:
        logger.info("chapter access denied user=%s chapters=%s", user.id, sorted(missing))
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=CHAPTER_ACCESS_DENIED)


def assert_chapter_access_new_session(user, chapter_ids) -> None:
    """Same check for endpoints that have no request-scoped DB session."""
    if not _enforced() or not _is_student(user) or not chapter_ids:
        return
    from app.core.database import SessionLocal

    with SessionLocal() as db:
        assert_chapter_access(db, user, chapter_ids)
