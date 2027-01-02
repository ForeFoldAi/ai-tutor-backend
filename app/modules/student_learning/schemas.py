from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.modules.catalog.models import BoardEnum, ClassEnum
from app.core.text_clean import clean_display_label


class LearningChapterOut(BaseModel):
    id: int
    chapter: str | None
    file_name: str
    status: Literal["not_started", "in_progress", "completed"] = "not_started"
    progress: int = 0
    topics_total: int = 0
    topics_covered: int = 0
    topics_remaining: list[str] = []

    @field_validator("chapter", mode="before")
    @classmethod
    def _clean_chapter(cls, v: object) -> str | None:
        return clean_display_label(v if isinstance(v, str) or v is None else str(v))


class LearningSubjectOut(BaseModel):
    id: int
    board: BoardEnum
    class_level: ClassEnum
    subject_name: str
    image_url: str | None = None
    chapters: list[LearningChapterOut] = []
    completed_chapters: int = 0
    total_chapters: int = 0
    progress: int = 0
    status: Literal["not_started", "in_progress", "completed"] = "not_started"


class LearningStatsOut(BaseModel):
    enrolled_subjects: int = 0
    lessons_completed: int = 0
    total_study_seconds: int = 0
    current_streak: int = 0


class ContinueLearningOut(BaseModel):
    subject_id: int
    subject_name: str
    board: BoardEnum
    class_level: ClassEnum
    chapter_id: int
    chapter_name: str | None
    file_name: str
    status: Literal["not_started", "in_progress", "completed"]
    progress: int = 0
    last_accessed_at: datetime | None = None

    @field_validator("chapter_name", mode="before")
    @classmethod
    def _clean_chapter_name(cls, v: object) -> str | None:
        return clean_display_label(v if isinstance(v, str) or v is None else str(v))


class RecentLessonOut(BaseModel):
    subject_id: int
    subject_name: str
    board: BoardEnum
    class_level: ClassEnum
    chapter_id: int
    chapter_name: str | None
    file_name: str
    status: Literal["not_started", "in_progress", "completed"]
    last_accessed_at: datetime | None = None

    @field_validator("chapter_name", mode="before")
    @classmethod
    def _clean_chapter_name(cls, v: object) -> str | None:
        return clean_display_label(v if isinstance(v, str) or v is None else str(v))


class RecommendedTopicOut(BaseModel):
    """AI Tutor home — suggested topics / chapters for the student."""

    title: str
    reason: str = "Recommended for you"
    subject_id: int
    subject_name: str
    board: BoardEnum
    class_level: ClassEnum
    chapter_id: int
    chapter_name: str | None = None

    @field_validator("title", "chapter_name", mode="before")
    @classmethod
    def _clean_labels(cls, v: object) -> str | None:
        return clean_display_label(v if isinstance(v, str) or v is None else str(v))


class LearningOverviewResponse(BaseModel):
    stats: LearningStatsOut
    subjects: list[LearningSubjectOut]
    continue_learning: ContinueLearningOut | None = None
    recent_lessons: list[RecentLessonOut] = []
    recommended_topics: list[RecommendedTopicOut] = []
    scope_key: str = ""


class SessionStartRequest(BaseModel):
    subject_name: str = Field(min_length=1, max_length=120)
    chapter_id: int | None = None
    chapter_name: str | None = Field(default=None, max_length=150)
    mode: Literal["ai_tutor", "ai_voice"] = "ai_tutor"
    agent_mode: Literal["ask", "practice", "explain", "free"] | None = None
    topic: str | None = Field(default=None, max_length=200)


class SessionStartResponse(BaseModel):
    session_id: int
    started_at: datetime


class SessionHeartbeatResponse(BaseModel):
    session_id: int
    duration_seconds: int


class SessionEndResponse(BaseModel):
    session_id: int
    duration_seconds: int
    ended_at: datetime


class ChapterSubtopicOut(BaseModel):
    key: str
    title: str
    done: bool = False
    # Its lesson questions were missed: done, but worth going over again.
    needs_practice: bool = False
    current: bool = False


class TopicPointerOut(BaseModel):
    """A place in the chapter: a topic, or one part (subtopic) of it."""

    topic_key: str
    topic: str
    subtopic_key: str | None = None
    subtopic: str | None = None


class ChapterTopicOut(BaseModel):
    key: str
    title: str
    section_number: str | None = None
    done: bool = False
    current: bool = False
    progress_pct: int = 0
    subtopics: list[ChapterSubtopicOut] = []


class ChapterTopicsResponse(BaseModel):
    chapter_id: int
    chapter_name: str | None = None
    status: Literal["not_started", "in_progress", "completed"] = "not_started"
    progress_pct: int = 0
    topics_total: int = 0
    topics_covered: int = 0
    topics_left: int = 0
    # Chapter marked complete by the student before every topic was covered.
    self_marked: bool = False
    # Where the student stopped (most recent topic / part) and what comes next in book order.
    current: TopicPointerOut | None = None
    next: TopicPointerOut | None = None
    last_studied_at: str | None = None
    topics: list[ChapterTopicOut] = []


class ChapterCompleteResponse(BaseModel):
    chapter_id: int
    status: Literal["completed"]
    completed_at: datetime


class TutorChatMessageIn(BaseModel):
    id: str = Field(min_length=1, max_length=80)
    role: Literal["user", "assistant"]
    content: str = Field(max_length=20000)
    created_at: str | None = None
    # Rich answer parts (textbook figures, math/science panels, sources, Continue button).
    # Stored as-is so a resumed chat looks like it did live; capped in storage.
    extras: dict | None = None


class TutorChatPutRequest(BaseModel):
    subject_name: str = Field(default="", max_length=120)
    messages: list[TutorChatMessageIn] = Field(default_factory=list)
    thread_id: str | None = Field(default=None, max_length=80)
    active_thread_id: str | None = Field(default=None, max_length=80)
    new_thread: bool = False
    # Remove one thread for good (the chat list's delete button).
    delete_thread_id: str | None = Field(default=None, max_length=80)
    # Rename one thread (defaults to the first question otherwise).
    rename_thread_id: str | None = Field(default=None, max_length=80)
    rename_title: str | None = Field(default=None, max_length=80)


class TutorChatMessageOut(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    created_at: str | None = None
    extras: dict | None = None


class TutorChatThreadOut(BaseModel):
    id: str
    title: str = "Chat"
    messages: list[TutorChatMessageOut] = Field(default_factory=list)
    updated_at: str | None = None


class TutorChatResponse(BaseModel):
    chapter_id: int
    subject_name: str = ""
    messages: list[TutorChatMessageOut] = Field(default_factory=list)
    threads: list[TutorChatThreadOut] = Field(default_factory=list)
    active_thread_id: str | None = None
    updated_at: datetime | None = None
