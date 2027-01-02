"""Persisted tutor chat thread document (JSONB in student_tutor_chats.messages)."""

from __future__ import annotations

import json
import uuid

_CHAT_MESSAGE_CAP = 200
_CHAT_THREAD_CAP = 30
# Per-message cap on stored figures / panels; a larger blob is dropped, never the text.
_EXTRAS_MAX_BYTES = 60_000
_EXTRAS_KEYS = (
    "related_images",
    "math_lesson",
    "science_experiment",
    "continue_part",
    "continue_parts",
    "sources",
    "grounded",
    "is_error",
    "channel",
    "checked",
    "rating",
    # Topic lesson progress under the answer (topic, part, score) — survives a reload.
    "lesson_card",
    # Ask AI Tutor web search results.
    "web_images",
    "web_sources",
)


def _clean_extras(raw) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out = {k: raw[k] for k in _EXTRAS_KEYS if k in raw and raw[k] not in (None, [], {})}
    if not out:
        return None
    try:
        if len(json.dumps(out, default=str)) > _EXTRAS_MAX_BYTES:
            # Keep the small, important bits; drop the heavy panels.
            out = {k: v for k, v in out.items() if k not in ("math_lesson", "science_experiment")}
            if len(json.dumps(out, default=str)) > _EXTRAS_MAX_BYTES:
                return None
    except (TypeError, ValueError):
        return None
    return out


def sanitize_chat_messages(raw: list) -> list[dict]:
    cleaned: list[dict] = []
    for m in raw[-_CHAT_MESSAGE_CAP:]:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        content = m.get("content")
        mid = m.get("id")
        if role not in ("user", "assistant") or not isinstance(content, str) or not mid:
            continue
        text = content.strip()
        if not text:
            continue
        row = {
            "id": str(mid),
            "role": role,
            "content": text[:20000],
            "created_at": m.get("created_at") if isinstance(m.get("created_at"), str) else None,
        }
        extras = _clean_extras(m.get("extras"))
        if extras:
            row["extras"] = extras
        cleaned.append(row)
    return cleaned


def merge_messages(stored: list[dict], incoming: list[dict]) -> list[dict]:
    """``incoming`` added to ``stored``: a tab that has not seen a message must not delete it."""
    by_id = {m["id"]: m for m in stored}
    by_id.update({m["id"]: m for m in incoming})
    merged = list(by_id.values())
    if all(m.get("created_at") for m in merged):
        merged.sort(key=lambda m: m["created_at"])
    return merged[-_CHAT_MESSAGE_CAP:]


def thread_title(messages: list[dict], *, fallback: str = "Chat") -> str:
    for m in messages:
        if m.get("role") == "user":
            text = str(m.get("content") or "").strip()
            if text:
                return (text[:48] + "…") if len(text) > 48 else text
    return fallback


def new_thread_id() -> str:
    return f"thread-{uuid.uuid4().hex[:12]}"


def parse_chat_storage(raw) -> dict:
    """Normalize legacy flat message list and v2 thread documents."""
    if isinstance(raw, dict) and raw.get("v") == 2 and isinstance(raw.get("threads"), list):
        threads: list[dict] = []
        for t in raw["threads"]:
            if not isinstance(t, dict) or not t.get("id"):
                continue
            msgs = sanitize_chat_messages(t.get("messages") or [])
            row = {
                "id": str(t["id"]),
                "title": str(t.get("title") or thread_title(msgs)),
                "messages": msgs,
                "updated_at": t.get("updated_at"),
            }
            if t.get("renamed"):
                row["renamed"] = True
            threads.append(row)
        active = str(raw.get("active_thread_id") or "")
        if threads and not any(t["id"] == active for t in threads):
            active = threads[-1]["id"]
        if not threads:
            active = ""
        return {"active_thread_id": active, "threads": threads}

    legacy_msgs = sanitize_chat_messages(raw if isinstance(raw, list) else [])
    if not legacy_msgs:
        return {"active_thread_id": "", "threads": []}
    tid = f"thread-legacy-{legacy_msgs[0]['id']}"
    return {
        "active_thread_id": tid,
        "threads": [
            {
                "id": tid,
                "title": thread_title(legacy_msgs),
                "messages": legacy_msgs,
                "updated_at": None,
            }
        ],
    }


def serialize_chat_storage(doc: dict) -> dict:
    return {
        "v": 2,
        "active_thread_id": doc.get("active_thread_id") or "",
        "threads": doc.get("threads") or [],
    }


def cap_threads(doc: dict, *, active: str) -> None:
    doc["threads"] = [t for t in doc["threads"] if t.get("messages") or t.get("id") == active]
    doc["threads"].sort(key=lambda t: t.get("updated_at") or "")
    if len(doc["threads"]) <= _CHAT_THREAD_CAP:
        return
    overflow = [t for t in doc["threads"] if t.get("id") != active]
    keep = overflow[-(_CHAT_THREAD_CAP - 1) :]
    active_rows = [t for t in doc["threads"] if t.get("id") == active]
    doc["threads"] = keep + active_rows
    doc["threads"].sort(key=lambda t: t.get("updated_at") or "")
