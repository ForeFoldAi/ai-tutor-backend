"""Shared test fixtures."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clear_chapter_topics_cache():
    """list_chapter_topics caches per chapter; tests patch its loaders per test.

    Soft-import so lightweight CI jobs (e.g. production_checks with only
    pytest/pydantic/python-dotenv) are not forced to install SQLAlchemy.
    """
    try:
        from app.modules.student_learning.topic_progress import clear_topics_cache
    except ImportError:
        yield
        return

    clear_topics_cache()
    yield
    clear_topics_cache()
