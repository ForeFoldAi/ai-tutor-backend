"""Student learning overview, sessions, progress, streak, reset."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

from fastapi import status
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from app.modules.auth.exceptions import AuthException
from app.modules.catalog.models import TextbookUpload
from app.modules.student_learning.chapter_access import assert_chapter_access
from app.modules.student_learning.enrollment import (
    compute_scope_key,
    student_book_choices,
    individual_learning_scope,
    list_enrolled_subjects,
    resolve_student_school_class,
    effective_subject_names,
    enrolled_subject_names,
    _is_individual_student,
)
from app.modules.student_learning.models import (
    StudentChapterProgress,
    StudentLearningStreak,
    StudentStudySession,
    StudentTutorChat,
)
from app.modules.student_learning.schemas import (
    ChapterCompleteResponse,
    ContinueLearningOut,
    LearningChapterOut,
    LearningOverviewResponse,
    LearningStatsOut,
    LearningSubjectOut,
    RecentLessonOut,
    RecommendedTopicOut,
    SessionEndResponse,
    SessionHeartbeatResponse,
    SessionStartRequest,
    SessionStartResponse,
    TutorChatMessageOut,
    TutorChatPutRequest,
    TutorChatResponse,
    TutorChatThreadOut,
)
from app.modules.student_learning.tutor_chat_storage import (
    cap_threads,
    new_thread_id,
    merge_messages,
    parse_chat_storage,
    sanitize_chat_messages,
    serialize_chat_storage,
    thread_title,
)
from app.modules.users.models import User

# Cap per-heartbeat to avoid tab-sleep inflation (legacy endpoint only).
_HEARTBEAT_MAX_DELTA = 60
# ponytail: start/end sessions — max wall-clock per visit (tab left open overnight).
_SESSION_MAX_DURATION = 4 * 3600

# ponytail: IST calendar day for streak — use settings.timezone if multi-region.
_STREAK_TZ = ZoneInfo("Asia/Kolkata")


def _streak_today() -> date:
    return datetime.now(_STREAK_TZ).date()


def _apply_streak_decay(streak: StudentLearningStreak | None, *, today: date | None = None) -> int:
    """If a calendar day was missed after last study, current streak is 0 (next study starts at 1)."""
    if streak is None or streak.last_study_date is None:
        return 0
    today = today or _streak_today()
    yesterday = today - timedelta(days=1)
    if streak.last_study_date >= yesterday:
        return int(streak.current_streak or 0)
    if streak.current_streak:
        streak.current_streak = 0
    return 0


def _bump_streak(db: Session, user_id: int, scope_key: str) -> StudentLearningStreak:
    today = _streak_today()
    streak = db.scalar(select(StudentLearningStreak).where(StudentLearningStreak.user_id == user_id))
    if streak is None:
        streak = StudentLearningStreak(
            user_id=user_id,
            current_streak=1,
            longest_streak=1,
            last_study_date=today,
            scope_key=scope_key,
        )
        db.add(streak)
        db.flush()
        return streak

    streak.scope_key = scope_key
    _apply_streak_decay(streak, today=today)
    if streak.last_study_date == today:
        return streak
    if streak.last_study_date == today - timedelta(days=1):
        streak.current_streak = int(streak.current_streak or 0) + 1
    else:
        # Missed one or more days — streak restarts at 1
        streak.current_streak = 1
    streak.longest_streak = max(int(streak.longest_streak or 0), streak.current_streak)
    streak.last_study_date = today
    db.flush()
    return streak


def reset_student_learning(db: Session, user_id: int) -> None:
    db.execute(delete(StudentStudySession).where(StudentStudySession.user_id == user_id))
    db.execute(delete(StudentChapterProgress).where(StudentChapterProgress.user_id == user_id))
    db.execute(delete(StudentLearningStreak).where(StudentLearningStreak.user_id == user_id))
    db.execute(delete(StudentTutorChat).where(StudentTutorChat.user_id == user_id))
    db.flush()


def ensure_scope_or_reset(db: Session, user: User) -> str:
    """If class/subjects changed, wipe learning data and return new scope_key."""
    if _is_individual_student(user):
        _, scope_key = individual_learning_scope(db, user)
    else:
        school_class = resolve_student_school_class(db, user)
        if school_class is None:
            scope_key = compute_scope_key(None, [])
        else:
            mapped_names = enrolled_subject_names(db, school_class)
            names = effective_subject_names(
                db, user=user, school_class=school_class, mapped_names=mapped_names
            )
            scope_key = compute_scope_key(school_class, names, student_book_choices(db, user, school_class))

    streak = db.scalar(select(StudentLearningStreak).where(StudentLearningStreak.user_id == user.id))
    if streak is None:
        return scope_key
    if streak.scope_key != scope_key:
        reset_student_learning(db, user.id)
    return scope_key


def _upsert_progress(
    db: Session,
    *,
    user_id: int,
    chapter_id: int,
    subject_name: str,
    chapter_name: str | None,
    scope_key: str,
    mark_complete: bool = False,
) -> StudentChapterProgress:
    now = datetime.now(UTC)
    row = db.scalar(
        select(StudentChapterProgress).where(
            StudentChapterProgress.user_id == user_id,
            StudentChapterProgress.chapter_id == chapter_id,
        )
    )
    if row is None:
        row = StudentChapterProgress(
            user_id=user_id,
            chapter_id=chapter_id,
            subject_name=subject_name,
            chapter_name=chapter_name,
            status="completed" if mark_complete else "in_progress",
            first_accessed_at=now,
            last_accessed_at=now,
            completed_at=now if mark_complete else None,
            scope_key=scope_key,
            progress_pct=100 if mark_complete else 0,
            topics_total=0,
            covered_topics=[],
        )
        db.add(row)
    else:
        row.last_accessed_at = now
        row.subject_name = subject_name
        if chapter_name:
            row.chapter_name = chapter_name
        row.scope_key = scope_key
        if mark_complete:
            row.status = "completed"
            row.completed_at = now
            row.progress_pct = 100
        elif row.status != "completed":
            row.status = "in_progress"
    db.flush()
    return row


def start_session(db: Session, user: User, payload: SessionStartRequest) -> SessionStartResponse:
    scope_key = ensure_scope_or_reset(db, user)
    now = datetime.now(UTC)
    chapter_name = payload.chapter_name
    if payload.chapter_id is not None:
        tb = db.get(TextbookUpload, payload.chapter_id)
        if tb is None:
            raise AuthException("Chapter not found.", status.HTTP_404_NOT_FOUND)
        chapter_name = chapter_name or tb.chapter
        _upsert_progress(
            db,
            user_id=user.id,
            chapter_id=payload.chapter_id,
            subject_name=payload.subject_name.strip(),
            chapter_name=chapter_name,
            scope_key=scope_key,
        )
        if payload.topic and payload.topic.strip():
            # ponytail: link recommended topic to chapter progress immediately on launch
            from app.modules.student_learning.topic_progress import mark_query_topics_covered

            board = getattr(tb.board, "value", None) or str(tb.board or "")
            class_level = getattr(tb.class_level, "value", None) or str(tb.class_level or "")
            mark_query_topics_covered(
                db,
                user_id=user.id,
                chapter_id=payload.chapter_id,
                query=payload.topic.strip(),
                subject_name=payload.subject_name.strip(),
                chapter_name=chapter_name,
                scope_key=scope_key,
                board=board,
                class_level=class_level,
                scope_title=payload.topic.strip(),
            )

    session = StudentStudySession(
        user_id=user.id,
        subject_name=payload.subject_name.strip(),
        chapter_id=payload.chapter_id,
        chapter_name=chapter_name,
        mode=payload.mode,
        agent_mode=payload.agent_mode or "free",
        started_at=now,
        last_heartbeat_at=now,
        duration_seconds=0,
        scope_key=scope_key,
    )
    db.add(session)
    _bump_streak(db, user.id, scope_key)
    db.flush()
    return SessionStartResponse(session_id=session.id, started_at=session.started_at)


def heartbeat_session(db: Session, user: User, session_id: int) -> SessionHeartbeatResponse:
    """Legacy tick — prefer start + end. Kept for API compat; no periodic client calls."""
    session = db.get(StudentStudySession, session_id)
    if session is None or session.user_id != user.id:
        raise AuthException("Session not found.", status.HTTP_404_NOT_FOUND)
    if session.ended_at is not None:
        return SessionHeartbeatResponse(session_id=session.id, duration_seconds=session.duration_seconds)

    now = datetime.now(UTC)
    delta = int((now - session.last_heartbeat_at).total_seconds())
    delta = max(0, min(delta, _HEARTBEAT_MAX_DELTA))
    session.duration_seconds += delta
    session.last_heartbeat_at = now
    db.flush()
    return SessionHeartbeatResponse(session_id=session.id, duration_seconds=session.duration_seconds)


def _apply_session_duration(session: StudentStudySession, now: datetime) -> int:
    elapsed = int((now - session.started_at).total_seconds())
    session.duration_seconds = max(0, min(elapsed, _SESSION_MAX_DURATION))
    session.last_heartbeat_at = now
    return session.duration_seconds


def end_session(db: Session, user: User, session_id: int) -> SessionEndResponse:
    scope_key = ensure_scope_or_reset(db, user)
    session = db.get(StudentStudySession, session_id)
    if session is None or session.user_id != user.id:
        raise AuthException("Session not found.", status.HTTP_404_NOT_FOUND)
    now = datetime.now(UTC)
    if session.ended_at is None:
        _apply_session_duration(session, now)
        session.ended_at = now
        if session.chapter_id is not None:
            _upsert_progress(
                db,
                user_id=user.id,
                chapter_id=session.chapter_id,
                subject_name=session.subject_name,
                chapter_name=session.chapter_name,
                scope_key=scope_key,
            )
        _bump_streak(db, user.id, scope_key)
        db.flush()
    from app.services.learning_intelligence.clients.lia_client import emit_study_session_end

    emit_study_session_end(
        student_user_id=user.id,
        subject_name=session.subject_name,
        duration_seconds=session.duration_seconds,
        mode=session.mode,
    )
    return SessionEndResponse(
        session_id=session.id,
        duration_seconds=session.duration_seconds,
        ended_at=session.ended_at,
    )


def _with_lesson_parts(views: list[dict], chapter_id: int, covered: set[str]) -> list[dict]:
    """Topics the textbook lists no sub-topics for show the parts of their lesson instead."""
    from app.services.lesson_parts import chapter_parts

    saved = chapter_parts(str(chapter_id))
    out = []
    for v in views:
        parts = (saved.get(v.get("key") or "") or {}).get("parts") or []
        if parts and not v.get("subtopics"):
            subs = [{"key": p["key"], "title": p["title"], "done": bool(v.get("done")) or p["key"] in covered} for p in parts]
            pct = 100 if v.get("done") else round(100 * sum(s["done"] for s in subs) / (len(subs) + 1))
            v = {**v, "subtopics": subs, "progress_pct": max(int(v.get("progress_pct") or 0), pct)}
        out.append(v)
    return out


def get_chapter_topics(db: Session, user: User, chapter_id: int) -> "ChapterTopicsResponse":
    """Topic checklist for one chapter: every topic + subtopic with done flags and %."""
    from app.modules.student_learning.schemas import ChapterTopicsResponse
    from app.modules.student_learning.topic_progress import (
        chapter_topic_snapshot,
        resolve_chapter_meta_from_upload,
    )

    ensure_scope_or_reset(db, user)
    tb = db.get(TextbookUpload, chapter_id)
    if tb is None:
        raise AuthException("Chapter not found.", status.HTTP_404_NOT_FOUND)
    assert_chapter_access(db, user, [chapter_id])
    meta = resolve_chapter_meta_from_upload(db, chapter_id)
    snap = chapter_topic_snapshot(
        db,
        user_id=user.id,
        chapter_id=chapter_id,
        subject_name=meta.get("subject_name") or "",
        chapter_name=meta.get("chapter_name"),
        board=meta.get("board") or "",
        class_level=meta.get("class_level") or "",
    )
    covered = set(snap.get("covered_keys") or [])
    views = _with_lesson_parts(snap.get("topics") or [], chapter_id, covered)
    status_v = snap.get("status") or "not_started"
    if status_v not in ("not_started", "in_progress", "completed"):
        status_v = "in_progress"
    return ChapterTopicsResponse(
        chapter_id=chapter_id,
        chapter_name=tb.chapter,
        status=status_v,
        progress_pct=int(snap.get("progress_pct") or 0),
        topics_total=int(snap.get("topics_total") or 0),
        topics_covered=int(snap.get("topics_covered") or 0),
        topics_left=len(snap.get("remaining") or []),
        self_marked=bool(snap.get("self_marked")),
        current=snap.get("current"),
        next=snap.get("next"),
        last_studied_at=snap.get("last_studied_at") if snap.get("current") else None,
        topics=[
            {
                "key": str(v.get("key") or ""),
                "title": str(v.get("title") or ""),
                "section_number": v.get("section_number"),
                "done": bool(v.get("done")),
                "current": bool(v.get("current")),
                "progress_pct": int(v.get("progress_pct") or 0),
                "subtopics": [
                    {
                        "key": str(x.get("key") or ""),
                        "title": str(x.get("title") or ""),
                        "done": bool(x.get("done")),
                        "needs_practice": f"weak:{x.get('key')}" in covered,
                        "current": bool(x.get("current")),
                    }
                    for x in (v.get("subtopics") or [])
                ],
            }
            for v in views
        ],
    )


def complete_chapter(db: Session, user: User, chapter_id: int) -> ChapterCompleteResponse:
    scope_key = ensure_scope_or_reset(db, user)
    tb = db.get(TextbookUpload, chapter_id)
    if tb is None:
        raise AuthException("Chapter not found.", status.HTTP_404_NOT_FOUND)
    assert_chapter_access(db, user, [chapter_id])
    row = _upsert_progress(
        db,
        user_id=user.id,
        chapter_id=chapter_id,
        subject_name=tb.subject_name,
        chapter_name=tb.chapter,
        scope_key=scope_key,
        mark_complete=True,
    )
    assert row.completed_at is not None
    from app.services.learning_intelligence.clients.lia_client import emit_chapter_completed

    emit_chapter_completed(
        student_user_id=user.id,
        subject_name=tb.subject_name,
        chapter_name=tb.chapter or "",
        chapter_id=chapter_id,
    )
    return ChapterCompleteResponse(
        chapter_id=chapter_id,
        status="completed",
        completed_at=row.completed_at,
    )


def _messages_to_out(raw: list[dict]) -> list[TutorChatMessageOut]:
    return [
        TutorChatMessageOut(
            id=m["id"],
            role=m["role"],
            content=m["content"],
            created_at=m.get("created_at"),
            extras=m.get("extras"),
        )
        for m in raw
    ]


def _chat_response_from_row(chapter_id: int, row: StudentTutorChat | None) -> TutorChatResponse:
    if row is None:
        return TutorChatResponse(chapter_id=chapter_id, subject_name="", messages=[])
    doc = parse_chat_storage(row.messages)
    threads_out = [
        TutorChatThreadOut(
            id=t["id"],
            title=t.get("title") or "Chat",
            messages=_messages_to_out(t.get("messages") or []),
            updated_at=t.get("updated_at"),
        )
        for t in doc["threads"]
    ]
    active_id = doc.get("active_thread_id") or None
    active_msgs: list[TutorChatMessageOut] = []
    for t in threads_out:
        if t.id == active_id:
            active_msgs = t.messages
            break
    if not active_msgs and threads_out:
        active_msgs = threads_out[-1].messages
        active_id = threads_out[-1].id
    return TutorChatResponse(
        chapter_id=chapter_id,
        subject_name=row.subject_name or "",
        messages=active_msgs,
        threads=threads_out,
        active_thread_id=active_id,
        updated_at=row.updated_at,
    )


def get_tutor_chat(db: Session, user: User, chapter_id: int) -> TutorChatResponse:
    row = db.scalar(
        select(StudentTutorChat).where(
            StudentTutorChat.user_id == user.id,
            StudentTutorChat.chapter_id == chapter_id,
        )
    )
    return _chat_response_from_row(chapter_id, row)


def put_tutor_chat(
    db: Session, user: User, chapter_id: int, payload: TutorChatPutRequest
) -> TutorChatResponse:
    tb = db.get(TextbookUpload, chapter_id)
    if tb is None:
        raise AuthException("Chapter not found.", status.HTTP_404_NOT_FOUND)
    assert_chapter_access(db, user, [chapter_id])

    cleaned = sanitize_chat_messages([m.model_dump() for m in payload.messages])
    from app.modules.student_learning.saved_state import lock_student

    # Read and write as one step: chat and voice, or two tabs, save the same record.
    lock_student(db, user.id)
    row = db.scalar(
        select(StudentTutorChat).where(
            StudentTutorChat.user_id == user.id,
            StudentTutorChat.chapter_id == chapter_id,
        ).execution_options(populate_existing=True)
    )
    now = datetime.now(UTC)
    now_iso = now.isoformat()
    subject = (payload.subject_name or tb.subject_name or "").strip()[:120]
    doc = parse_chat_storage(row.messages if row is not None else [])

    if payload.delete_thread_id:
        gone = payload.delete_thread_id.strip()
        doc["threads"] = [t for t in doc["threads"] if t["id"] != gone]
        if doc.get("active_thread_id") == gone or not any(
            t["id"] == doc.get("active_thread_id") for t in doc["threads"]
        ):
            doc["active_thread_id"] = doc["threads"][-1]["id"] if doc["threads"] else ""
        return _save_chat_doc(db, user, chapter_id, row, doc, subject, now)

    if payload.rename_thread_id and (payload.rename_title or "").strip():
        for t in doc["threads"]:
            if t["id"] == payload.rename_thread_id.strip():
                t["title"] = payload.rename_title.strip()[:80]
                t["renamed"] = True
                t["updated_at"] = now_iso
        return _save_chat_doc(db, user, chapter_id, row, doc, subject, now)

    if payload.new_thread:
        if doc["threads"] and doc.get("active_thread_id"):
            for t in doc["threads"]:
                if t["id"] == doc["active_thread_id"] and t.get("messages"):
                    if not t.get("renamed"):
                        t["title"] = thread_title(t["messages"], fallback=t.get("title") or "Chat")
                    t["updated_at"] = now_iso
                    break
        new_id = new_thread_id()
        doc["threads"].append(
            {
                "id": new_id,
                "title": "New Chat",
                "messages": cleaned,
                "updated_at": now_iso,
            }
        )
        doc["active_thread_id"] = new_id
    else:
        thread_id = (payload.thread_id or payload.active_thread_id or doc.get("active_thread_id") or "").strip()
        if not thread_id:
            thread_id = new_thread_id()
            doc["threads"].append(
                {"id": thread_id, "title": "Chat", "messages": [], "updated_at": now_iso}
            )
            doc["active_thread_id"] = thread_id

        found = False
        for t in doc["threads"]:
            if t["id"] == thread_id:
                t["messages"] = merge_messages(t.get("messages") or [], cleaned)
                if not t.get("renamed"):
                    t["title"] = thread_title(t["messages"], fallback=t.get("title") or "Chat")
                t["updated_at"] = now_iso
                found = True
                break
        if not found:
            doc["threads"].append(
                {
                    "id": thread_id,
                    "title": thread_title(cleaned),
                    "messages": cleaned,
                    "updated_at": now_iso,
                }
            )

        if payload.active_thread_id:
            doc["active_thread_id"] = payload.active_thread_id
        elif not doc.get("active_thread_id"):
            doc["active_thread_id"] = thread_id
        else:
            doc["active_thread_id"] = thread_id

    return _save_chat_doc(db, user, chapter_id, row, doc, subject, now)


def _save_chat_doc(db: Session, user: User, chapter_id: int, row, doc: dict, subject: str, now) -> TutorChatResponse:
    active = doc.get("active_thread_id") or ""
    cap_threads(doc, active=active)

    storage = serialize_chat_storage(doc)
    if row is None:
        row = StudentTutorChat(
            user_id=user.id,
            chapter_id=chapter_id,
            subject_name=subject,
            messages=storage,
            updated_at=now,
        )
        db.add(row)
    else:
        row.subject_name = subject or row.subject_name
        row.messages = storage
        row.updated_at = now
        from sqlalchemy.orm.attributes import flag_modified

        flag_modified(row, "messages")
    db.flush()
    return _chat_response_from_row(chapter_id, row)


def _build_recommended_topics(
    subjects_out: list[LearningSubjectOut],
    progress_by_chapter: dict[int, StudentChapterProgress],
    *,
    limit: int = 4,
) -> list[RecommendedTopicOut]:
    """Suggest topics/chapters from progress — balanced across subjects, rotating uncovered topics."""
    from app.modules.student_learning.topic_progress import list_chapter_topics

    recs: list[RecommendedTopicOut] = []
    seen: set[str] = set()

    def _add(
        *,
        title: str,
        reason: str,
        subject: LearningSubjectOut,
        chapter: LearningChapterOut,
    ) -> bool:
        key = title.strip().lower()
        if not key or key in seen:
            return False
        seen.add(key)
        recs.append(
            RecommendedTopicOut(
                title=title.strip(),
                reason=reason,
                subject_id=subject.id,
                subject_name=subject.subject_name,
                board=subject.board,
                class_level=subject.class_level,
                chapter_id=chapter.id,
                chapter_name=chapter.chapter,
            )
        )
        return len(recs) >= limit

    # ponytail: collect subject candidates and round-robin interleave so 1 subject doesn't starve the others
    subject_queues: list[list[tuple[str, str, LearningSubjectOut, LearningChapterOut]]] = []
    for subject in subjects_out:
        queue: list[tuple[str, str, LearningSubjectOut, LearningChapterOut]] = []
        for chapter in subject.chapters:
            if chapter.status != "in_progress":
                continue
            row = progress_by_chapter.get(chapter.id)
            covered = set(row.covered_topics or []) if row else set()
            try:
                topics = list_chapter_topics(
                    chapter_id=chapter.id,
                    board=str(subject.board),
                    class_level=str(subject.class_level),
                    subject_name=subject.subject_name,
                    chapter_name=chapter.chapter or "",
                )
            except Exception:
                topics = []
            from app.modules.student_learning.topic_progress import (
                current_topic_key,
                next_topic_pointer,
                topic_fraction,
            )

            # Book order, starting after where the student stopped (not a rotating pick).
            cur = current_topic_key(topics, list(row.covered_topics or []) if row else [])
            nxt = next_topic_pointer(topics, covered, cur)
            remaining = [t for t in topics if topic_fraction(t, covered) < 1.0]
            if nxt:
                start = next((i for i, t in enumerate(remaining) if t.get("key") == nxt["topic_key"]), 0)
                remaining = remaining[start:] + remaining[:start]
            if remaining:
                for topic in remaining[:2]:
                    title = str(topic.get("title") or "").strip()
                    if title:
                        queue.append(
                            (
                                title,
                                f"Next in {chapter.chapter or subject.subject_name}",
                                subject,
                                chapter,
                            )
                        )
            chapter_title = (chapter.chapter or chapter.file_name or "").strip()
            if chapter_title:
                queue.append(
                    (chapter_title, "Continue where you left off", subject, chapter)
                )

        for chapter in subject.chapters:
            if chapter.status != "not_started":
                continue
            chapter_title = (chapter.chapter or chapter.file_name or "").strip()
            if chapter_title:
                queue.append(
                    (
                        chapter_title,
                        f"Start next in {subject.subject_name}",
                        subject,
                        chapter,
                    )
                )

        if queue:
            subject_queues.append(queue)

    while subject_queues and len(recs) < limit:
        exhausted_indices: list[int] = []
        for i, q in enumerate(subject_queues):
            while q:
                title, reason, subj, chap = q.pop(0)
                if _add(title=title, reason=reason, subject=subj, chapter=chap):
                    return recs
                break
            if not q:
                exhausted_indices.append(i)
        for i in reversed(exhausted_indices):
            subject_queues.pop(i)

    return recs


def get_overview(db: Session, user: User) -> LearningOverviewResponse:
    scope_key = ensure_scope_or_reset(db, user)
    enrolled, scope_key = list_enrolled_subjects(db, user)

    progress_rows = list(
        db.scalars(select(StudentChapterProgress).where(StudentChapterProgress.user_id == user.id))
    )
    progress_by_chapter = {p.chapter_id: p for p in progress_rows}

    subjects_out: list[LearningSubjectOut] = []
    for subj in enrolled:
        chapters_out: list[LearningChapterOut] = []
        completed = 0
        chapter_pct_sum = 0
        for ch in subj.chapters:
            p = progress_by_chapter.get(ch.id)
            if p is None:
                st: str = "not_started"
                ch_pct = 0
                topics_total = 0
                topics_covered = 0
                remaining: list[str] = []
            elif p.status == "completed":
                st = "completed"
                completed += 1
                ch_pct = 100
                topics_total = int(p.topics_total or 0)
                topics_covered = topics_total or len(p.covered_topics or [])
                remaining = []
            else:
                st = "in_progress"
                ch_pct = int(p.progress_pct or 0)
                topics_total = int(p.topics_total or 0)
                covered_keys = set(p.covered_topics or [])
                remaining = []
                topics_covered = 0
                # Same numbers the chat's "topics left" answer and the checklist use
                # (the topic list is cached per chapter).
                try:
                    from app.modules.student_learning.topic_progress import (
                        coverage_pct,
                        list_chapter_topics,
                        topic_fraction,
                    )

                    topics = list_chapter_topics(
                        chapter_id=ch.id,
                        board=str(getattr(subj.board, "value", subj.board) or ""),
                        class_level=str(getattr(subj.class_level, "value", subj.class_level) or ""),
                        subject_name=subj.subject_name,
                        chapter_name=ch.chapter or "",
                    )
                except Exception:
                    topics = []
                if topics:
                    topics_total = len(topics)
                    done = [t for t in topics if topic_fraction(t, covered_keys) >= 1.0]
                    topics_covered = len(done)
                    remaining = [t["title"] for t in topics if t not in done]
                    ch_pct = coverage_pct(topics, covered_keys, completed=False)
                elif topics_total:
                    topics_covered = min(topics_total, len(covered_keys))
            chapter_pct_sum += ch_pct
            chapters_out.append(
                LearningChapterOut(
                    id=ch.id,
                    chapter=ch.chapter,
                    file_name=ch.file_name,
                    status=st,  # type: ignore[arg-type]
                    progress=ch_pct,
                    topics_total=topics_total,
                    topics_covered=topics_covered,
                    topics_remaining=remaining,
                )
            )
        total = len(chapters_out)
        # Subject % = average of chapter topic-coverage percentages
        progress = int(round(chapter_pct_sum / total)) if total else 0
        if total == 0 or progress == 0:
            subj_status = "not_started"
        elif completed >= total and total > 0:
            subj_status = "completed"
        else:
            subj_status = "in_progress"
        subjects_out.append(
            LearningSubjectOut(
                id=subj.id,
                board=subj.board,
                class_level=subj.class_level,
                subject_name=subj.subject_name,
                image_url=subj.image_url,
                chapters=chapters_out,
                completed_chapters=completed,
                total_chapters=total,
                progress=progress,
                status=subj_status,  # type: ignore[arg-type]
            )
        )

    lessons_completed = sum(1 for p in progress_rows if p.status == "completed")
    total_study = int(
        db.scalar(
            select(func.coalesce(func.sum(StudentStudySession.duration_seconds), 0)).where(
                StudentStudySession.user_id == user.id
            )
        )
        or 0
    )
    streak = db.scalar(select(StudentLearningStreak).where(StudentLearningStreak.user_id == user.id))
    current_streak = _apply_streak_decay(streak)

    # Continue + recent from progress ordered by last_accessed
    chapter_index: dict[int, tuple[LearningSubjectOut, LearningChapterOut]] = {}
    for s in subjects_out:
        for c in s.chapters:
            chapter_index[c.id] = (s, c)

    accessed = sorted(
        [p for p in progress_rows if p.chapter_id in chapter_index and p.last_accessed_at is not None],
        key=lambda p: p.last_accessed_at,
        reverse=True,
    )

    continue_learning: ContinueLearningOut | None = None
    if accessed:
        p0 = accessed[0]
        s0, c0 = chapter_index[p0.chapter_id]
        continue_learning = ContinueLearningOut(
            subject_id=s0.id,
            subject_name=s0.subject_name,
            board=s0.board,
            class_level=s0.class_level,
            chapter_id=c0.id,
            chapter_name=c0.chapter,
            file_name=c0.file_name,
            status=c0.status,
            progress=c0.progress if c0.progress else s0.progress,
            last_accessed_at=p0.last_accessed_at,
        )

    # Recent lessons for My Learning (scrollable); dashboard takes first 10.
    recent: list[RecentLessonOut] = []
    seen_chapters: set[int] = set()
    for p in accessed:
        if p.chapter_id in seen_chapters:
            continue
        seen_chapters.add(p.chapter_id)
        s, c = chapter_index[p.chapter_id]
        recent.append(
            RecentLessonOut(
                subject_id=s.id,
                subject_name=s.subject_name,
                board=s.board,
                class_level=s.class_level,
                chapter_id=c.id,
                chapter_name=c.chapter,
                file_name=c.file_name,
                status=c.status,
                last_accessed_at=p.last_accessed_at,
            )
        )
        if len(recent) >= 30:
            break

    recommended = _build_recommended_topics(subjects_out, progress_by_chapter)

    return LearningOverviewResponse(
        stats=LearningStatsOut(
            enrolled_subjects=len(subjects_out),
            lessons_completed=lessons_completed,
            total_study_seconds=total_study,
            current_streak=current_streak,
        ),
        subjects=subjects_out,
        continue_learning=continue_learning,
        recent_lessons=recent,
        recommended_topics=recommended,
        scope_key=scope_key,
    )
