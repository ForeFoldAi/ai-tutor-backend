"""Two tabs, a restart, a new visit: nothing the student wrote is lost."""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.orm import sessionmaker

from app.modules.student_learning import saved_state
from app.modules.student_learning.models import StudentSavedState
from app.modules.student_learning.tutor_chat_storage import merge_messages


@compiles(JSONB, "sqlite")
def _jsonb_on_sqlite(*_a, **_k):
    return "JSON"


def _m(i, at, text="hi", role="user"):
    return {"id": i, "role": role, "content": text, "created_at": f"2027-01-01T10:00:{at:02d}.000Z"}


@pytest.fixture
def make_db(monkeypatch):
    from sqlalchemy.pool import StaticPool

    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    StudentSavedState.__table__.create(engine)
    monkeypatch.setattr(saved_state, "lock_student", lambda db, uid: None)
    return sessionmaker(bind=engine)


def test_a_second_tab_adds_to_the_chat_and_never_deletes():
    seen_by_both = [_m("1", 1)]
    first_tab = merge_messages(seen_by_both, [*seen_by_both, _m("2", 2, "from tab one")])
    both = merge_messages(first_tab, [*seen_by_both, _m("3", 3, "from tab two")])
    assert [m["id"] for m in both] == ["1", "2", "3"]
    # The same message again is an update (a longer answer), and an old tab's empty save changes nothing.
    assert merge_messages(both, [_m("3", 3, "longer")])[-1]["content"] == "longer"
    assert merge_messages(both, []) == both


def test_ask_ai_chat_is_there_on_the_next_visit(make_db):
    with make_db() as db:
        assert saved_state.add_messages(db, 7, "ask:free", [_m("1", 1), _m("2", 2)])
        assert saved_state.add_messages(db, 7, "ask:free", [_m("3", 3)])
    with make_db() as db:
        assert [m["id"] for m in saved_state.load(db, 7, "ask:free")] == ["1", "2", "3"]
        assert saved_state.load(db, 7, "ask:practice") == [] and saved_state.load(db, 8, "ask:free") == []
        assert saved_state.save(db, 7, "ask:free", [])
        assert saved_state.load(db, 7, "ask:free") == []


def test_before_the_migration_nothing_breaks():
    db = sessionmaker(bind=create_engine("sqlite://"))()
    assert saved_state.load(db, 7, "ask:free") == [] and saved_state.save(db, 7, "ask:free", []) is False


def test_an_uploaded_pdf_survives_a_restart(make_db, monkeypatch):
    from langchain_core.documents import Document

    import app.core.database as database
    import app.main as main

    monkeypatch.setattr(database, "SessionLocal", make_db)
    monkeypatch.setattr(main, "_USER_VECTORSTORES", {})
    main._save_pdf(7, [Document(page_content="Friction slows\x00 things.", metadata={"page": 4})])
    docs = main._store_for_user(7).as_retriever().invoke("friction")
    assert docs[0].page_content == "Friction slows things." and docs[0].metadata["page"] is not None
