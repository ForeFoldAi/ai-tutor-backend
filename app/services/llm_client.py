"""OpenAI-compatible chat completions client (Mistral, Groq, OpenAI, vLLM, …)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import random
import re
import threading
import time
import weakref
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx

from app.config import (
    LLM_API_KEY,
    LLM_BASE_URL,
    LLM_MAX_TOKENS,
    LLM_FALLBACK_PROVIDER,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    ANSWER_MODE,
    llm_api_key_for,
    llm_key_pool_for,
    llm_base_url_for,
    llm_fallback_for,
    llm_model_for,
    llm_spare_model_for,
    model_chat_template_params,
    model_extra_params,
)
from app.services import key_pool
from app.services.token_usage import current_user_id, record_usage, usage_from

logger = logging.getLogger(__name__)


def _track(feature: str, model: str, payload: dict[str, Any], *, in_loop: bool, mode: str = "") -> None:
    usage = usage_from(payload)
    if not usage:
        return
    if mode and mode != "fast":
        from app.services.answer_policy import record_tokens

        record_tokens(mode, sum(usage))
    args = (current_user_id.get(), feature, model, *usage)
    if in_loop:
        asyncio.get_running_loop().run_in_executor(None, record_usage, *args)
    else:
        record_usage(*args)

_RETRY_STATUSES = frozenset({429, 503})
# Longer gaps — short retries were burning the same Mistral free-tier budget.
_RETRY_WAITS_SEC = (2.0, 5.0, 15.0)
# Side-car features must not amplify 429 storms (chat answer is primary).
# "vision" retries are owned by image_understanding/vision.py (VISION_MAX_RETRIES) to avoid nesting.
_NO_RETRY_FEATURES = frozenset({"image_select", "voice_affect", "voice_understanding", "vision"})
# Concurrent answers per process. Raise on a paid tier; 429s still back everyone off via cooldown.
_LLM_MAX_CONCURRENCY = max(1, int(os.environ.get("LLM_MAX_CONCURRENCY", "20")))
# Side-car calls get their own single slot so they never delay a student's answer.
_SIDE_FEATURES = frozenset({"image_select", "voice_affect", "voice_understanding"})
# Minimum gap between request *starts* (not durations) across the process.
_LLM_MIN_INTERVAL_SEC = float(os.environ.get("LLM_MIN_INTERVAL_SEC", "0.0"))
_pace_lock = threading.Lock()
_next_start_at: dict[str, float] = {}  # per provider base URL
# Streaming: give up on a provider that sends no first token within this window.
_FIRST_TOKEN_TIMEOUT_SEC = float(os.environ.get("LLM_FIRST_TOKEN_TIMEOUT_SEC", "6"))
_sync_gate = threading.BoundedSemaphore(_LLM_MAX_CONCURRENCY)
_sync_client = httpx.Client(timeout=180.0)
# Tests inject an httpx.MockTransport here.
_TRANSPORT: httpx.AsyncBaseTransport | None = None
# asyncio primitives and pooled connections belong to one event loop (lesson planner runs its own).
_loop_state: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, tuple[httpx.AsyncClient, asyncio.Semaphore, asyncio.Semaphore]] = (
    weakref.WeakKeyDictionary()
)


def _async_state() -> tuple[httpx.AsyncClient, asyncio.Semaphore, asyncio.Semaphore]:
    loop = asyncio.get_running_loop()
    state = _loop_state.get(loop)
    if state is None:
        # Kept open between turns: a new secure connection makes the student wait longer.
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=120)
        client = httpx.AsyncClient(timeout=120.0, transport=_TRANSPORT, limits=limits)
        state = _loop_state[loop] = (client, asyncio.Semaphore(_LLM_MAX_CONCURRENCY), asyncio.Semaphore(1))
    return state


async def warm(feature: str) -> None:
    """Open the connection before the first question. Costs no tokens."""
    await _async_state()[0].head(llm_base_url_for(feature), timeout=5.0)


def _async_slot(feature: str) -> asyncio.Semaphore:
    _client, answers, side = _async_state()
    return side if feature in _SIDE_FEATURES else answers


def llm_slot_free(feature: str = "chat") -> bool:
    """True when a call for ``feature`` would start without queueing (drives the 'waiting' status)."""
    return not _async_slot(feature).locked()


def _chat_url(feature: str) -> str:
    return f"{llm_base_url_for(feature)}/chat/completions"


def _headers(feature: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {llm_api_key_for(feature)}",
        "Content-Type": "application/json",
    }


def ensure_llm_config(feature: str = "chat") -> None:
    if not llm_api_key_for(feature):
        raise FileNotFoundError(
            "Missing LLM_API_KEY (or MISTRAL_API_KEY / per-feature key) env var. "
            "Set it to enable AI answers."
        )


def _payload(
    messages: list[dict[str, Any]],
    *,
    feature: str,
    max_tokens: int | None,
    stream: bool = False,
    temperature: float | None = None,
) -> dict[str, Any]:
    token_limit = max_tokens if max_tokens is not None else LLM_MAX_TOKENS
    body: dict[str, Any] = {
        "model": llm_model_for(feature),
        "messages": messages,
        "max_tokens": token_limit,
        "temperature": LLM_TEMPERATURE if temperature is None else temperature,
    }
    body.update(model_extra_params(body["model"]))
    body.update(model_chat_template_params(body["model"]))
    if stream:
        body["stream"] = True
    return body


# ponytail: range strip (no `regex` dep); widen blocks if a model invents outliers
_EMOJI_RE = re.compile(
    "["
    "\U0001F1E0-\U0001F1FF"  # flags
    "\U0001F300-\U0001FAFF"  # pictographs … Extended-A
    "\U00002600-\U000026FF"  # misc symbols
    "\U00002700-\U000027BF"  # dingbats
    "\U0000FE00-\U0000FE0F"  # variation selectors
    "\U0000200D"  # ZWJ
    "]+"
)


def strip_emojis(text: str) -> str:
    """Remove emoji / pictographs from LLM text so they never reach the UI."""
    if not text:
        return text
    out = _EMOJI_RE.sub("", text)
    return re.sub(r"[ \t]{2,}", " ", out)


_THINK_RE = re.compile(r"<think>.*?</think>\s*", re.S)


def _content_from_response(payload: dict[str, Any]) -> str:
    return _THINK_RE.sub("", strip_emojis(
        payload.get("choices", [{}])[0]
        .get("message", {})
        .get("content")
        or ""  # a reply with no text arrives as "content": null
    )).strip()


def _max_attempts(feature: str) -> int:
    if feature in _NO_RETRY_FEATURES:
        return 1
    return len(_RETRY_WAITS_SEC) + 1


def _retry_wait_sec(resp: httpx.Response, attempt: int) -> float:
    ra = (resp.headers.get("Retry-After") or "").strip()
    if ra.isdigit():
        return float(ra)
    try:
        return float(ra)
    except ValueError:
        pass
    base = _RETRY_WAITS_SEC[min(attempt, len(_RETRY_WAITS_SEC) - 1)]
    return base + random.uniform(0.0, 0.5)


# A parked key is tried last; never make a student wait out a long Retry-After for it.
_MAX_PACE_WAIT_SEC = float(os.environ.get("LLM_MAX_PACE_WAIT_SEC", "3"))
# complete_sync waits out a per-minute limit, but not a daily one: Groq then answers with a
# Retry-After of up to 30 minutes, and a student opening a lesson sat in silence for all of it.
_SYNC_MAX_WAIT_SEC = float(os.environ.get("LLM_SYNC_MAX_WAIT_SEC", "20"))
# A primary key free again within this many seconds is still tried before the secondary provider.
_PRIMARY_WAIT_SEC = min(_MAX_PACE_WAIT_SEC, float(os.environ.get("LLM_PRIMARY_WAIT_SEC", "2")))
# One key rejected (revoked, no access, request over its token limit): try the next key.
# 402 = the provider account has no credit (OpenRouter / Mistral): same as a dead key — fail over.
# Without it the "lesson" feature (panel grounding, worked boards) died on OpenRouter 402 every turn.
_KEY_FAIL_STATUSES = frozenset({401, 402, 403, 413})
_BAD_KEY_PARK_SEC = 300.0

# Last successful route per feature (no raw secrets) — for Master Admin monitoring.
_last_used_lock = threading.Lock()
_last_used: dict[str, dict[str, Any]] = {}


def _record_last_used(feature: str, target: dict[str, str], *, status_code: int) -> None:
    from datetime import UTC, datetime

    from app.config import LLM_FALLBACK_PROVIDER, LLM_PROVIDER, provider_keys
    from app.modules.monitoring.activity import touch_user_activity
    from app.services.token_usage import current_user_id

    provider = _provider_name_for_base(target.get("base_url") or "")
    role = "primary" if provider == LLM_PROVIDER else ("secondary" if provider == LLM_FALLBACK_PROVIDER else provider)
    keys = provider_keys(provider) if provider else []
    key = target.get("key") or ""
    key_index = keys.index(key) + 1 if key in keys else None
    api_key_label = f"Key {key_index}" if key_index else key_pool.label(key)
    payload = {
        "feature": feature,
        "role": role,
        "provider": provider or "unknown",
        "model": target.get("model"),
        "api_key": api_key_label,
        "api_key_index": key_index,
        "key_tail": key_pool.label(key),
        "status_code": status_code,
        "user_id": current_user_id.get(),
        "at": datetime.now(UTC).isoformat(),
    }
    with _last_used_lock:
        _last_used[feature] = payload
    try:
        from app.modules.monitoring.activity import current_agent_mode

        touch_user_activity(
            user_id=current_user_id.get(),
            feature=feature,
            role=role,
            provider=provider or "unknown",
            model=target.get("model"),
            api_key=api_key_label,
            api_key_index=key_index,
            key_tail=key_pool.label(key),
            agent_mode=current_agent_mode.get(),
            voice_mode=feature == "voice",
        )
    except Exception:
        pass


def _provider_name_for_base(base_url: str) -> str:
    from app.config import _PROVIDERS

    base = (base_url or "").rstrip("/")
    for name, meta in _PROVIDERS.items():
        if (meta.get("base_url") or "").rstrip("/") == base:
            return name
    if "groq.com" in base:
        return "groq"
    if "mistral.ai" in base:
        return "mistral"
    if "googleapis.com" in base:
        return "gemini"
    return ""


def routing_snapshot(features: list[str] | None = None) -> dict[str, Any]:
    """Live primary/secondary + API key cooldown view for monitoring (no secrets)."""
    from app.config import (
        LLM_FALLBACK_PROVIDER,
        LLM_PROVIDER,
        llm_base_url_for,
        llm_fallback_for,
        llm_key_pool_for,
        llm_model_for,
    )

    features = features or ["chat", "voice", "assistant", "lesson", "vision"]
    with _last_used_lock:
        last_used = {k: dict(v) for k, v in _last_used.items()}

    out_features: list[dict[str, Any]] = []
    for feature in features:
        primary_name = LLM_PROVIDER
        try:
            from app.config import _provider_for

            primary_name = _provider_for(feature)
        except Exception:
            primary_name = LLM_PROVIDER
        primary_keys = llm_key_pool_for(feature)
        primary_model = llm_model_for(feature)
        primary_base = llm_base_url_for(feature)
        fb = llm_fallback_for(feature)

        def _key_rows(provider: str, keys: list[str], role: str, model: str, base_url: str) -> list[dict[str, Any]]:
            rows: list[dict[str, Any]] = []
            for i, key in enumerate(keys, start=1):
                cool_s = key_pool.seconds_until_ready(base_url, key)
                rows.append(
                    {
                        "role": role,
                        "provider": provider,
                        "model": model,
                        "api_key": f"Key {i}",
                        "api_key_index": i,
                        "key_tail": key_pool.label(key),
                        "status": "cooling" if cool_s > 0 else "ready",
                        "cooldown_seconds": round(cool_s, 1) if cool_s > 0 else 0,
                    }
                )
            return rows

        keys_view = _key_rows(primary_name, primary_keys, "primary", primary_model, primary_base)
        if fb and (fb.get("keys") or fb.get("key")):
            fb_keys = list(fb.get("keys") or ([fb["key"]] if fb.get("key") else []))
            keys_view.extend(
                _key_rows(
                    str(fb.get("name") or LLM_FALLBACK_PROVIDER or "secondary"),
                    fb_keys,
                    "secondary",
                    str(fb.get("model") or ""),
                    str(fb.get("base_url") or ""),
                )
            )

        next_target = None
        try:
            targets = _targets(feature)
            if targets:
                t0 = targets[0]
                next_provider = _provider_name_for_base(t0.get("base_url") or "")
                next_role = (
                    "primary"
                    if next_provider == primary_name
                    else ("secondary" if next_provider == (fb or {}).get("name") else next_provider)
                )
                pool = primary_keys if next_role == "primary" else list((fb or {}).get("keys") or [])
                idx = pool.index(t0["key"]) + 1 if t0.get("key") in pool else None
                next_target = {
                    "role": next_role,
                    "provider": next_provider or "unknown",
                    "model": t0.get("model"),
                    "api_key": f"Key {idx}" if idx else key_pool.label(t0.get("key") or ""),
                    "api_key_index": idx,
                    "key_tail": key_pool.label(t0.get("key") or ""),
                }
        except Exception:
            next_target = None

        out_features.append(
            {
                "feature": feature,
                "primary_provider": primary_name,
                "primary_model": primary_model,
                "secondary_provider": (fb or {}).get("name") if fb else None,
                "secondary_model": (fb or {}).get("model") if fb else None,
                "keys": keys_view,
                "next": next_target,
                "last_used": last_used.get(feature),
            }
        )

    return {
        "primary_provider": LLM_PROVIDER,
        "secondary_provider": LLM_FALLBACK_PROVIDER or None,
        "features": out_features,
        "last_used": last_used,
    }


def _reserve_start(provider: str = "") -> float:
    """Claim the next start time for a provider; returns seconds to wait for it."""
    with _pace_lock:
        now = time.monotonic()
        start = max(now, _next_start_at.get(provider, 0.0))
        _next_start_at[provider] = start + _LLM_MIN_INTERVAL_SEC
        return start - now


def _cool_down(wait: float, provider: str = "") -> None:
    """After a 429/503 nobody starts a new call to *that provider* for ``wait`` seconds."""
    with _pace_lock:
        _next_start_at[provider] = max(_next_start_at.get(provider, 0.0), time.monotonic() + wait)


async def _pace_async(provider: str = "") -> None:
    delay = _reserve_start(provider)
    if delay > 0:
        await asyncio.sleep(min(delay, _MAX_PACE_WAIT_SEC))


def _pace_sync(provider: str = "") -> None:
    delay = _reserve_start(provider)
    if delay > 0:
        time.sleep(min(delay, _SYNC_MAX_WAIT_SEC))


@contextlib.contextmanager
def _mode_scope(mode: str | None):
    """Set the answer mode (fast / reason / hard) for one request; None keeps the current one."""
    if not mode:
        yield
        return
    token = ANSWER_MODE.set(mode)
    try:
        yield
    finally:
        ANSWER_MODE.reset(token)


def _failover_model(default: str) -> str:
    """Model the secondary provider serves when the primary is rate-limited.

    Set LLM_FALLBACK_MODEL to the primary's model as named on the secondary (e.g. the same
    Qwen on OpenRouter) so a student's session keeps one model, one style and one quality
    level when Groq's daily or per-minute limit is hit. Unset: the secondary's own model.
    """
    return os.environ.get("LLM_FALLBACK_MODEL", "").strip() or default


def _hard_routing_on() -> bool:
    return os.environ.get("ANSWER_HARD_ROUTING", "1").strip().lower() not in ("0", "false", "no")


class ThinkFilter:
    """Drops <think>…</think> from a token stream (providers that inline their reasoning)."""

    def __init__(self) -> None:
        self._buf = ""
        self._inside = False

    def feed(self, token: str) -> str:
        self._buf += token
        out: list[str] = []
        while self._buf:
            if self._inside:
                end = self._buf.find("</think>")
                if end < 0:
                    self._buf = self._buf[-8:]  # keep a possible partial closing tag
                    return "".join(out)
                self._buf = self._buf[end + 8 :].lstrip()
                self._inside = False
                continue
            start = self._buf.find("<think>")
            if start >= 0:
                out.append(self._buf[:start])
                self._buf = self._buf[start + 7 :]
                self._inside = True
                continue
            # Hold back a trailing "<", "<th"… that may be the start of a tag.
            cut = self._buf.rfind("<")
            if cut >= 0 and "<think>".startswith(self._buf[cut:]):
                out.append(self._buf[:cut])
                self._buf = self._buf[cut:]
            else:
                out.append(self._buf)
                self._buf = ""
            return "".join(out)
        return "".join(out)

    def flush(self) -> str:
        rest, self._buf = ("" if self._inside else self._buf), ""
        return rest


def _key_targets(base_url: str, keys: list[str], model: str, scope: str = "") -> list[dict[str, str]]:
    """One target per API key (round-robin start, rate-limited keys last)."""
    scope = scope or base_url
    return [
        {
            "name": f"{scope}#{key_pool.label(k)}",
            "scope": scope,
            "base_url": base_url,
            "key": k,
            "model": model,
        }
        for k in key_pool.ordered(scope, keys)
    ]


def _targets(feature: str) -> list[dict[str, str]]:
    """Every primary key that is usable now or within a moment, then the secondary's keys."""
    primary = _key_targets(llm_base_url_for(feature), llm_key_pool_for(feature), llm_model_for(feature), _limit_scope(feature))
    soon = [t for t in primary if key_pool.seconds_until_ready(t["scope"], t["key"]) <= _PRIMARY_WAIT_SEC]
    parked = [t for t in primary if t not in soon]
    out = soon
    fb = llm_fallback_for(feature)
    if fb and fb["key"]:
        hard = ANSWER_MODE.get() == "hard" and _hard_routing_on() and feature != "chat_chapter"  # its backup is no stronger
        secondary = _key_targets(
            fb["base_url"], fb.get("keys") or [fb["key"]], fb["model"] if hard else _failover_model(fb["model"])
        )
        # A secondary parked for no credit (402) or a bad key stays last: live audit 2026-12-14 saw
        # every Groq 429 spend an attempt on an OpenRouter key already known to be out of credit.
        dead = [t for t in secondary if key_pool.seconds_until_ready(t["scope"], t["key"]) > _PRIMARY_WAIT_SEC]
        secondary = [t for t in secondary if t not in dead]
        # Hard questions (proofs, unsolved multi-step problems) go to the stronger model first;
        # the primary stays behind it as the failover.
        out = secondary + out if hard else out + secondary
        parked = parked + dead
    spare = llm_spare_model_for(feature)
    if spare:
        base = llm_base_url_for(feature)
        extra = _key_targets(base, llm_key_pool_for(feature), spare, f"{base}#{spare}")
        out = out + [t for t in extra if key_pool.seconds_until_ready(t["scope"], t["key"]) <= _PRIMARY_WAIT_SEC]
    # Long rate-limited keys are a last resort: the secondary answers before we retry them.
    return out + parked


def _park(target: dict[str, str], wait: float) -> None:
    """Rate-limited/failing key: nobody uses it for ``wait`` s; traffic moves to the next key."""
    _cool_down(wait, target["name"])
    key_pool.cool(target.get("scope", target["base_url"]), target["key"], wait)


def _target_body(body: dict[str, Any], target: dict[str, str]) -> dict[str, Any]:
    # Model-specific knobs belong to the original model: Groq rejects Nemotron's
    # chat_template_kwargs with 400, which killed every failover from OpenRouter.
    out = {
        k: v
        for k, v in body.items()
        if k not in ("reasoning_effort", "reasoning_format", "chat_template_kwargs")
    }
    return {
        **out,
        "model": target["model"],
        **model_extra_params(target["model"]),
        **model_chat_template_params(target["model"]),
    }


def _target_request(client: httpx.AsyncClient, target: dict[str, str], body: dict[str, Any], *, stream: bool, timeout: float):
    headers = {"Authorization": f"Bearer {target['key']}", "Content-Type": "application/json"}
    url = f"{target['base_url']}/chat/completions"
    payload = _target_body(body, target)
    if stream:
        return client.send(client.build_request("POST", url, headers=headers, json=payload), stream=True)
    return client.post(url, headers=headers, json=payload, timeout=timeout)


async def _send_with_retries(
    feature: str, body: dict[str, Any], *, stream: bool = False, timeout: float = 90.0
) -> httpx.Response:
    """Send under a concurrency slot with instant provider failover.

    Every usable primary key is tried before the fallback provider: a 429/5xx or a
    rejected key (401/403) moves to the next key. A timeout or a request too large
    for the provider (413) is the same for all its keys, so the rest are skipped.
    We only back off once every provider has failed.
    For ``stream=True`` the slot stays held on return; caller must release it.
    """
    client, *_ = _async_state()
    slot = _async_slot(feature)
    targets = _targets(feature)
    attempts = max(_max_attempts(feature), len(targets))
    last_exc: BaseException | None = None
    skip_scopes: set[str] = set()
    for attempt in range(attempts):
        target = targets[attempt % len(targets)]
        scope = target["base_url"]  # the spare model shares its provider's outage
        others_left = any(t["base_url"] not in skip_scopes for t in targets)
        if scope in skip_scopes and others_left and attempt + 1 < attempts:
            continue
        await slot.acquire()
        try:
            await _pace_async(target["name"])
            # Streaming: bound the wait for response headers/first byte so a stalled provider fails over.
            if stream and len(targets) > 1:
                resp = await asyncio.wait_for(
                    _target_request(client, target, body, stream=True, timeout=timeout),
                    timeout=_FIRST_TOKEN_TIMEOUT_SEC,
                )
            else:
                resp = await _target_request(client, target, body, stream=stream, timeout=timeout)
        except (asyncio.TimeoutError, httpx.TransportError) as exc:
            slot.release()
            last_exc = exc
            logger.warning("LLM feature=%s provider=%s %s — failing over", feature, target["name"], exc.__class__.__name__)
            _park(target, 2.0)
            skip_scopes.add(scope)
            if attempt + 1 >= attempts:
                raise
            continue
        except BaseException:
            slot.release()
            raise
        code = resp.status_code
        failed = code in _RETRY_STATUSES or code in _KEY_FAIL_STATUSES or code >= 500
        if not failed or attempt + 1 >= attempts:
            if failed and code != 413:
                _park(target, _retry_wait_sec(resp, attempt))
            if not failed:
                try:
                    _record_last_used(feature, target, status_code=code)
                except Exception:
                    pass
            if not stream:
                slot.release()
            return resp
        wait = _retry_wait_sec(resp, attempt)
        if code == 413:
            skip_scopes.add(scope)
        elif code in (401, 402, 403):
            _park(target, _BAD_KEY_PARK_SEC)
        else:
            _park(target, wait)
        if stream:
            await resp.aclose()
        slot.release()
        logger.warning(
            "LLM feature=%s provider=%s status=%s attempt=%d", feature, target["name"], resp.status_code, attempt + 1
        )
        # Another provider is available -> switch immediately; otherwise back off.
        if len(targets) == 1 or (attempt + 1) % len(targets) == 0:
            await asyncio.sleep(min(wait, 5.0))
    if last_exc:
        raise last_exc
    raise AssertionError("unreachable")


async def complete(
    messages: list[dict[str, Any]],
    *,
    feature: str = "chat",
    max_tokens: int | None = None,
    empty_fallback: str = "",
    temperature: float | None = None,
    timeout: float | None = None,
    mode: str | None = None,
) -> str:
    ensure_llm_config(feature)
    with _mode_scope(mode):
        body = _payload(messages, feature=feature, max_tokens=max_tokens, temperature=temperature)
        logger.debug("LLM request feature=%s model=%s max_tokens=%s mode=%s", feature, body["model"], body["max_tokens"], ANSWER_MODE.get())
        client_timeout = 60.0 if timeout is None else float(timeout)
        if ANSWER_MODE.get() != "fast":
            client_timeout = max(client_timeout, 90.0)  # thinking takes longer
        mode_used = ANSWER_MODE.get()
        resp = await _send_with_retries(feature, body, timeout=client_timeout)
    resp.raise_for_status()
    data = resp.json()
    _track(feature, body["model"], data, in_loop=True, mode=mode_used)
    text = _content_from_response(data)
    return text or empty_fallback


async def stream(
    messages: list[dict[str, Any]],
    *,
    feature: str = "chat",
    max_tokens: int | None = None,
    temperature: float | None = None,
    mode: str | None = None,
    finish: dict[str, Any] | None = None,
) -> AsyncIterator[str]:
    """Yield the answer's text. ``finish["reason"]`` is the provider's stop reason: "length" means
    the token limit cut the answer off; missing means the connection ended before the answer did."""
    ensure_llm_config(feature)
    # The mode is applied only while building and sending the request (no yield inside),
    # so the ContextVar never leaks across the generator's suspension points.
    with _mode_scope(mode):
        body = _payload(
            messages, feature=feature, max_tokens=max_tokens, stream=True, temperature=temperature
        )
        logger.debug("LLM streaming request feature=%s model=%s mode=%s", feature, body["model"], ANSWER_MODE.get())
        mode_used = ANSWER_MODE.get()
        response = await _send_with_retries(feature, body, stream=True)
    think = ThinkFilter()
    try:
        response.raise_for_status()
        async for line in response.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            try:
                chunk = json.loads(data)
                _track(feature, body["model"], chunk, in_loop=True, mode=mode_used)
                choice = chunk["choices"][0]
                if finish is not None and choice.get("finish_reason"):
                    finish["reason"] = choice["finish_reason"]
                delta = (choice.get("delta") or {}).get("content", "")
                if delta:
                    cleaned = strip_emojis(think.feed(delta))
                    if cleaned:
                        yield cleaned
            except Exception:
                continue
        rest = strip_emojis(think.flush())
        if rest:
            yield rest
    finally:
        try:
            await response.aclose()
        finally:
            _async_slot(feature).release()


def seconds_until_available(feature: str) -> float:
    """Seconds until some key for ``feature``, or its backup provider, may be used again (0 = now)."""
    base = _limit_scope(feature)
    waits = [key_pool.seconds_until_ready(base, k) for k in llm_key_pool_for(feature)]
    fb = llm_fallback_for(feature)
    if fb and fb["key"]:
        waits += [key_pool.seconds_until_ready(fb["base_url"], k) for k in fb.get("keys") or [fb["key"]]]
    return min(waits, default=0.0)


def _limit_scope(feature: str) -> str:
    """Whose rate limit a call counts against. Groq limits each model on its own, so the lesson
    editor running out must not park the keys students' chats use."""
    base = llm_base_url_for(feature)
    return f"{base}#{llm_model_for(feature)}" if feature in ("lesson_clarity", "voice_front") else base


def complete_sync(messages: list[dict[str, Any]], *, feature: str = "lesson", **kw: Any) -> str:
    """One whole reply. When the provider is out of requests (Groq gives 100 a day), its backup answers:
    a lesson nobody had opened yet used to fail until the next day."""
    try:
        return _complete_sync_primary(messages, feature=feature, **kw)
    except httpx.HTTPStatusError as exc:
        fb = llm_fallback_for(feature) if feature != "vision" and exc.response.status_code in _RETRY_STATUSES else None
        if not fb or not fb["key"]:
            raise
        target = _key_targets(fb["base_url"], fb.get("keys") or [fb["key"]], _failover_model(fb["model"]))[0]
        body = _payload(messages, feature=feature, max_tokens=kw.get("max_tokens"), temperature=kw.get("temperature"))
        logger.warning("LLM sync feature=%s: answered by the backup %s", feature, fb["name"])
        with _sync_gate:
            resp = _sync_client.post(
                f"{target['base_url'].rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {target['key']}", "Content-Type": "application/json"},
                json=_target_body(body, target),
                timeout=kw.get("timeout") or 180.0,
            )
        if resp.is_error:
            key_pool.cool(target["scope"], target["key"], 30.0)
            raise exc
        return _content_from_response(resp.json())


def _complete_sync_primary(
    messages: list[dict[str, Any]],
    *,
    feature: str = "lesson",
    max_tokens: int | None = None,
    timeout: float = 180.0,
    temperature: float | None = None,
) -> str:
    ensure_llm_config(feature)
    body = _payload(messages, feature=feature, max_tokens=max_tokens, temperature=temperature)
    logger.debug(
        "LLM sync request feature=%s model=%s base=%s max_tokens=%s",
        feature,
        body["model"],
        llm_base_url_for(feature),
        body["max_tokens"],
    )

    pool = llm_key_pool_for(feature)
    scope = _limit_scope(feature)
    attempts = _max_attempts(feature)
    if attempts > 1:
        attempts = max(attempts, len(pool) + 1)  # every key gets a try
    for attempt in range(attempts):
        key = key_pool.ordered(scope, pool)[0] if pool else llm_api_key_for(feature)
        with _sync_gate:
            _pace_sync(scope)
            resp = _sync_client.post(
                _chat_url(feature),
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=body,
                timeout=timeout,
            )
        if resp.status_code not in _RETRY_STATUSES:
            resp.raise_for_status()
            data = resp.json()
            _track(feature, body["model"], data, in_loop=False)
            return _content_from_response(data)
        wait = _retry_wait_sec(resp, attempt)
        if key:
            key_pool.cool(scope, key, wait)
        other_ready = any(
            not key_pool.is_cooling(scope, k) for k in pool if k != key
        )
        if other_ready:
            wait = 0.0  # another key is free: switch immediately, no pacing cooldown
        else:
            # The key that frees up first decides the wait, not the one that failed last.
            wait = min([wait, *(key_pool.seconds_until_ready(scope, k) for k in pool)])
            if wait > _SYNC_MAX_WAIT_SEC:
                logger.warning("LLM sync feature=%s: every key is limited for %.0fs, giving up", feature, wait)
                resp.raise_for_status()
            _cool_down(wait, scope)
        if attempt + 1 >= attempts:
            resp.raise_for_status()
        logger.warning(
            "LLM sync feature=%s status=%s attempt=%d retry_in=%.1fs",
            feature,
            resp.status_code,
            attempt + 1,
            wait,
        )
        time.sleep(wait)
    return ""


# ponytail: self-check only; ceiling = import-time assert, upgrade = pytest if suite grows
def _self_check() -> None:
    from app.config import _provider_for

    for feat in ("chat", "voice", "assistant"):
        if _provider_for(feat) != LLM_PROVIDER:
            continue  # sent to the other provider on purpose (LLM_CHAT_PROVIDER=secondary)
        assert llm_model_for(feat) == LLM_MODEL, f"default override leak for {feat}"
        assert llm_base_url_for(feat) == LLM_BASE_URL, f"default base leak for {feat}"
        assert llm_api_key_for(feat) == LLM_API_KEY, f"default key leak for {feat}"
    # Vision uses a dedicated default — must not silently reuse a text-only chat model.
    assert llm_model_for("vision"), "vision model missing"
    assert _retry_wait_sec(httpx.Response(429, headers={"Retry-After": "3"}), 0) == 3.0
    assert _max_attempts("image_select") == 1
    assert _max_attempts("chat") == len(_RETRY_WAITS_SEC) + 1
    assert "Concept" in strip_emojis("🌱 Concept 💡 tip ✅")
    assert "🌱" not in strip_emojis("🌱 Concept") and "💡" not in strip_emojis("💡 tip")
    # Multimodal payload shape accepted
    body = _payload(
        [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
        feature="vision",
        max_tokens=10,
    )
    assert isinstance(body["messages"][0]["content"], list)


_self_check()
logger.info(
    "LLM provider=%s keys=%d model=%s fallback=%s",
    LLM_PROVIDER,
    len(llm_key_pool_for("chat")),
    LLM_MODEL,
    LLM_FALLBACK_PROVIDER or "none",
)
