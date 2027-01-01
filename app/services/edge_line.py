"""Open lines to Edge's voice service, kept ready so a sentence starts ~0.4 s sooner.

edge-tts opens a new connection for every sentence, and being accepted takes most of the time to
the first sound. This speaks the same protocol, with edge-tts's own helpers, over connections that
are opened ahead and used again. Any doubt (none ready, a line that died) raises ``LineDown`` before
the first sound, and the caller uses edge-tts as before.
"""

from __future__ import annotations

import asyncio
import logging
import time
import weakref
from collections.abc import AsyncIterator

import aiohttp
from edge_tts import communicate as _edge
from edge_tts.constants import SEC_MS_GEC_VERSION, WSS_HEADERS, WSS_URL
from edge_tts.data_classes import TTSConfig

logger = logging.getLogger(__name__)

# The first two sentences of an answer are made at the same time.
READY = 2
MAX_IDLE_SEC = 45.0
_TIMEOUT_SEC = 8.0
_MAX_BYTES = 3000
_CONFIG = (
    "Content-Type:application/json; charset=utf-8\r\nPath:speech.config\r\n\r\n"
    '{"context":{"synthesis":{"audio":{"metadataoptions":{"sentenceBoundaryEnabled":"false",'
    '"wordBoundaryEnabled":"false"},"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n'
)


class LineDown(Exception):
    """No sound came; nothing was spoken."""


class _Lines:
    def __init__(self) -> None:
        self.session = aiohttp.ClientSession(trust_env=True)
        self.idle: list[tuple[aiohttp.ClientWebSocketResponse, float]] = []
        self.opening = 0
        self.tasks: set[asyncio.Task] = set()

    def spawn(self, coro) -> None:
        task = asyncio.ensure_future(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    def take(self) -> aiohttp.ClientWebSocketResponse | None:
        while self.idle:
            ws, since = self.idle.pop()
            if not ws.closed and time.monotonic() - since < MAX_IDLE_SEC:
                return ws
            self.spawn(ws.close())
        return None

    def give(self, ws: aiohttp.ClientWebSocketResponse) -> None:
        if ws.closed or len(self.idle) >= READY:
            self.spawn(ws.close())
        else:
            self.idle.append((ws, time.monotonic()))

    async def open(self) -> None:
        self.opening += 1
        try:
            ws = await asyncio.wait_for(
                self.session.ws_connect(
                    f"{WSS_URL}&ConnectionId={_edge.connect_id()}"
                    f"&Sec-MS-GEC={_edge.DRM.generate_sec_ms_gec()}&Sec-MS-GEC-Version={SEC_MS_GEC_VERSION}",
                    compress=15,
                    headers=_edge.DRM.headers_with_muid(WSS_HEADERS),
                    ssl=_edge._SSL_CTX,
                ),
                _TIMEOUT_SEC,
            )
            await ws.send_str(f"X-Timestamp:{_edge.date_to_string()}\r\n{_CONFIG}")
            self.give(ws)
        except Exception as exc:
            logger.debug("edge line not opened: %s", exc)
        finally:
            self.opening -= 1


_by_loop: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _Lines] = weakref.WeakKeyDictionary()


def warm() -> None:
    """Have lines ready for the next sentences. Returns at once; never raises."""
    loop = asyncio.get_running_loop()
    lines = _by_loop.get(loop)
    if lines is None:
        lines = _by_loop[loop] = _Lines()
    now = time.monotonic()
    for ws, since in [x for x in lines.idle if x[0].closed or now - x[1] >= MAX_IDLE_SEC]:
        lines.idle.remove((ws, since))
        lines.spawn(ws.close())
    for _ in range(READY - len(lines.idle) - lines.opening):
        lines.spawn(lines.open())


async def speak(text: str, *, voice: str, rate: str, pitch: str, volume: str) -> AsyncIterator[bytes]:
    """MP3 pieces of ``text`` over a ready line."""
    lines = _by_loop.get(asyncio.get_running_loop())
    body = _edge.escape(_edge.remove_incompatible_characters(text))
    ws = lines.take() if lines and len(body.encode("utf-8")) <= _MAX_BYTES else None
    if lines is None or ws is None:
        raise LineDown("no line ready")
    config = TTSConfig(voice, rate, volume, pitch, "SentenceBoundary")
    sounded = finished = False
    try:
        await ws.send_str(
            _edge.ssml_headers_plus_data(_edge.connect_id(), _edge.date_to_string(), _edge.mkssml(config, body))
        )
        while not finished:
            msg = await asyncio.wait_for(ws.receive(), _TIMEOUT_SEC)
            if msg.type == aiohttp.WSMsgType.BINARY:
                head = int.from_bytes(msg.data[:2], "big")
                if mp3 := msg.data[head + 2 :]:
                    sounded = True
                    yield mp3
            elif msg.type == aiohttp.WSMsgType.TEXT:
                finished = "Path:turn.end" in msg.data
            else:
                raise ConnectionError(f"edge line closed ({ws.close_code})")
        if not sounded:
            raise LineDown("no audio")
    except LineDown:
        raise
    except Exception as exc:
        if sounded:
            raise
        raise LineDown(str(exc) or type(exc).__name__) from exc
    finally:
        # A line left in the middle of a sentence would put its rest into the next one.
        if finished:
            lines.give(ws)
        else:
            lines.spawn(ws.close())
