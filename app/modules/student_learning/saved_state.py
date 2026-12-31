"""Read and write student_saved_state. Never raises: before the table's migration has run, the
features that use it work as they did before (nothing is remembered) instead of failing."""

from __future__ import annotations

import logging
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from app.modules.student_learning.models import StudentSavedState
from app.modules.student_learning.tutor_chat_storage import merge_messages, sanitize_chat_messages
from app.modules.users.models import User

logger = logging.getLogger(__name__)


def lock_student(db: Session, user_id: int) -> None:
    """One save at a time per student, so two open tabs cannot overwrite each other."""
    db.execute(select(User.id).where(User.id == user_id).with_for_update(key_share=True))


def load(db: Session, user_id: int, kind: str) -> list:
    try:
        row = db.get(StudentSavedState, (user_id, kind), populate_existing=True)
        return list(row.data or []) if row else []
    except SQLAlchemyError as exc:
        db.rollback()
        logger.warning("saved state %s not read: %s", kind, type(exc).__name__)
        return []


def save(db: Session, user_id: int, kind: str, data: list) -> bool:
    try:
        db.merge(StudentSavedState(user_id=user_id, kind=kind, data=data, updated_at=datetime.now(UTC)))
        db.commit()
        return True
    except SQLAlchemyError as exc:
        db.rollback()
        logger.warning("saved state %s not written: %s", kind, type(exc).__name__)
        return False


def add_messages(db: Session, user_id: int, kind: str, messages: list[dict]) -> bool:
    lock_student(db, user_id)
    return save(db, user_id, kind, merge_messages(load(db, user_id, kind), sanitize_chat_messages(messages)))
