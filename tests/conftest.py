"""Shared test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_chapter_topics_cache():
    """list_chapter_topics caches per chapter; tests patch its loaders per test."""
    from app.modules.student_learning.topic_progress import clear_topics_cache

    clear_topics_cache()
    yield
    clear_topics_cache()
