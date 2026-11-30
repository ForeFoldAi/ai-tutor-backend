"""Per-user sliding-window limit on tutor chat turns.

Every chat turn spends shared LLM quota; one runaway client (a stuck retry loop,
a script, a held-down Enter key) must not starve every other student.
Shared across API replicas through Redis when it is reachable (fixed one-minute
buckets); falls back to the in-process sliding window when Redis is down, so a
Redis outage never blocks students.
"""

from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque

from fastapi import HTTPException

CHAT_RATE_LIMIT_MESSAGE = (
    "You're sending questions very quickly. Please wait a few seconds and try again."
)


def _limit_per_min() -> int:
    try:
        return int(os.environ.get("CHAT_RATE_LIMIT_PER_MIN", "20"))
    except ValueError:
        return 20


_WINDOW_SEC = 60.0
_lock = threading.Lock()
_hits: dict[str, deque[float]] = defaultdict(deque)


_redis = None
_redis_failures = 0
_REDIS_MAX_FAILURES = 3


def _redis_client():
    global _redis
    if _redis is None and _redis_failures < _REDIS_MAX_FAILURES:
        if os.environ.get("CHAT_RATE_LIMIT_REDIS", "true").lower() in ("0", "false", "no"):
            return None
        try:
            import redis

            from app.core.config import get_settings

            url = get_settings().redis_url
            if not url:
                return None
            _redis = redis.Redis.from_url(url, socket_connect_timeout=0.5, socket_timeout=0.5)
        except Exception:
            return None
    return _redis


def _redis_count(key: str) -> tuple[int, int] | None:
    """(hits this minute, seconds left in the bucket) or None when Redis is unusable."""
    global _redis, _redis_failures
    r = _redis_client()
    if r is None:
        return None
    bucket = int(time.time() // _WINDOW_SEC)
    rkey = f"chat_rl:{key}:{bucket}"
    try:
        pipe = r.pipeline()
        pipe.incr(rkey)
        pipe.expire(rkey, int(_WINDOW_SEC) + 5)
        count = int(pipe.execute()[0])
        _redis_failures = 0
    except Exception:
        _redis_failures += 1
        if _redis_failures >= _REDIS_MAX_FAILURES:
            _redis = None
        return None
    left = int(_WINDOW_SEC - (time.time() % _WINDOW_SEC)) + 1
    return count, left


def check_chat_rate_limit(user_key: object) -> None:
    """Raise HTTP 429 when *user_key* exceeded CHAT_RATE_LIMIT_PER_MIN in the last minute.

    CHAT_RATE_LIMIT_PER_MIN=0 disables the check.
    """
    limit = _limit_per_min()
    if limit <= 0:
        return
    key = str(user_key)
    shared = _redis_count(key)
    if shared is not None:
        count, left = shared
        if count > limit:
            raise HTTPException(
                status_code=429,
                detail=CHAT_RATE_LIMIT_MESSAGE,
                headers={"Retry-After": str(max(1, left))},
            )
        return
    now = time.monotonic()
    with _lock:
        q = _hits[key]
        while q and now - q[0] >= _WINDOW_SEC:
            q.popleft()
        if len(q) >= limit:
            retry = max(1, int(_WINDOW_SEC - (now - q[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail=CHAT_RATE_LIMIT_MESSAGE,
                headers={"Retry-After": str(retry)},
            )
        q.append(now)
        # Drop idle users so the map cannot grow without bound.
        if len(_hits) > 10_000:
            for k in [k for k, v in _hits.items() if not v or now - v[-1] >= _WINDOW_SEC]:
                _hits.pop(k, None)


def reset_chat_rate_limit() -> None:
    """Test helper."""
    with _lock:
        _hits.clear()
