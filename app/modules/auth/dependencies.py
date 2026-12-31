from collections.abc import Callable
from typing import Annotated

from fastapi import Depends, Header, Query, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import decode_token
from app.core.student_messages import ACCOUNT_INACTIVE, ACCOUNT_PENDING_APPROVAL, NOT_SIGNED_IN
from app.modules.auth.constants import Role
from app.modules.auth.exceptions import AuthException
from app.modules.auth.single_session import assert_session_current
from app.modules.users.models import User

bearer_scheme = HTTPBearer(auto_error=False)


def get_current_user(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    if not credentials:
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED)
    try:
        payload = decode_token(credentials.credentials)
    except ValueError as exc:
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED) from exc
    if payload.get("type") != "access":
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED)
    user_id = payload.get("sub")
    try:
        user = db.get(User, int(user_id))
    except (TypeError, ValueError) as exc:
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED) from exc
    if not user:
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED)
    assert_session_current(user, payload)
    return user


def get_current_user_released(
    user: Annotated[User, Depends(get_current_user)],
    db: Annotated[Session, Depends(get_db)],
) -> User:
    """Same user, with the database connection already handed back.

    FastAPI keeps a request's session open until the response has finished, so an endpoint that
    waits on the AI held one pool connection for the whole answer; a class of students asking at
    once then blocked logins too. For endpoints that need nothing but the user's own columns.
    """
    db.close()
    return user


def get_current_user_bearer_or_query(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    db: Annotated[Session, Depends(get_db)],
    access_token: str | None = Query(None, description="Optional JWT for <img src> or <iframe src> loads"),
    token: str | None = Query(None, description="Alias for access_token"),
) -> User:
    """Same as get_current_user but allows passing the access JWT as *access_token* or *token*."""
    raw: str | None = None
    if credentials and credentials.credentials:
        raw = credentials.credentials
    elif access_token:
        raw = access_token
    elif token:
        raw = token
    if not raw:
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED)
    try:
        payload = decode_token(raw)
    except ValueError as exc:
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED) from exc
    if payload.get("type") != "access":
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED)
    user_id = payload.get("sub")
    try:
        user = db.get(User, int(user_id))
    except (TypeError, ValueError) as exc:
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED) from exc
    if not user:
        raise AuthException(NOT_SIGNED_IN, status.HTTP_401_UNAUTHORIZED)
    assert_session_current(user, payload)
    return user


def require_active_user(
    current_user: Annotated[User, Depends(get_current_user)],
) -> User:
    if not current_user.is_active:
        raise AuthException(ACCOUNT_INACTIVE, status.HTTP_403_FORBIDDEN)
    if current_user.approved_at is None:
        raise AuthException(ACCOUNT_PENDING_APPROVAL, status.HTTP_403_FORBIDDEN)
    return current_user


def require_roles(*roles: Role) -> Callable:
    allowed = set(roles)

    def _dep(current_user: Annotated[User, Depends(require_active_user)]) -> User:
        if current_user.role not in allowed:
            raise AuthException(
                "You don't have access to this page.",
                status.HTTP_403_FORBIDDEN,
            )
        return current_user

    return _dep


def get_request_context(
    user_agent: str | None = Header(default=None),
    x_forwarded_for: str | None = Header(default=None),
) -> dict[str, str | None]:
    return {"user_agent": user_agent, "ip_address": x_forwarded_for}


def authorize_voice_tts(
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer_scheme)],
    db: Annotated[Session, Depends(get_db)],
    x_voice_token: str | None = Header(default=None, alias="X-Voice-Token"),
) -> None:
    """Nest voice server may call Edge TTS with a shared secret instead of a student JWT."""
    import os
    import secrets

    expected = (os.environ.get("VOICE_INTERNAL_TOKEN") or "").strip()
    if expected and x_voice_token and secrets.compare_digest(x_voice_token, expected):
        return
    get_current_user(credentials, db)
    db.close()  # speech takes seconds; don't hold a connection for it
