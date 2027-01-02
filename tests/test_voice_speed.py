"""The tutor's voice starts while it is being made, over a line that is already open."""

import asyncio

import aiohttp

from app.services import edge_line, edge_tts_service as edge


def _tone(ms, level):
    return (level).to_bytes(2, "little", signed=True) * (16 * ms)


def test_long_silences_are_cut_and_every_word_is_kept():
    trim = edge._Trim()
    word, out = _tone(300, 5000), b""
    for piece in (_tone(230, 0), word, _tone(400, 0), word, _tone(500, 0), _tone(300, 0)):
        out += trim.feed(piece)
    out += trim.end()
    assert out == _tone(40, 0) + word + _tone(400, 0) + word + _tone(200, 0)  # a pause inside stays


class _Line:
    """A voice connection that answers each sentence with `replies`."""

    def __init__(self, replies):
        self.replies, self.closed, self.close_code, self.said = list(replies), False, None, 0

    async def send_str(self, _):
        self.said += 1

    async def receive(self):
        kind, data = self.replies.pop(0)
        return aiohttp.WSMessage(kind, data, None)

    async def close(self):
        self.closed = True


AUDIO = (aiohttp.WSMsgType.BINARY, b"\x00\x02hhMP3")
END = (aiohttp.WSMsgType.TEXT, "X\r\nPath:turn.end\r\n\r\n{}")
CLOSED = (aiohttp.WSMsgType.CLOSED, None)


def _with_line(monkeypatch, line, body):
    async def fallback(text, **_):
        yield b"usual way"

    monkeypatch.setattr(edge, "iter_edge_tts_mp3", fallback)
    monkeypatch.setattr(edge_line, "warm", lambda: None)

    async def go():
        lines = edge_line._by_loop[asyncio.get_running_loop()] = edge_line._Lines()
        if line:
            lines.give(line)
        try:
            return await body(lines)
        finally:
            await asyncio.sleep(0)
            await lines.session.close()

    return asyncio.run(go())


async def _all(text="Hello there."):
    return [b async for b in edge._mp3_fast(text, voice=edge.PRIMARY_VOICE, rate_offset=0)]


def test_one_line_speaks_many_sentences(monkeypatch):
    line = _Line([AUDIO, END, AUDIO, END])

    async def body(lines):
        return await _all(), await _all(), len(lines.idle)

    assert _with_line(monkeypatch, line, body) == ([b"MP3"], [b"MP3"], 1)
    assert line.said == 2


def test_no_line_or_a_dead_one_uses_the_usual_way(monkeypatch):
    async def body(_lines):
        return await _all()

    assert _with_line(monkeypatch, None, body) == [b"usual way"]
    dead = _Line([CLOSED])
    assert _with_line(monkeypatch, dead, body) == [b"usual way"]
    assert dead.closed


def test_a_sentence_cut_off_halfway_never_leaks_into_the_next(monkeypatch):
    line = _Line([AUDIO, AUDIO, END])

    async def body(lines):
        gen = edge_line.speak("Hi", voice=edge.PRIMARY_VOICE, rate="+0%", pitch="+0Hz", volume="+0%")
        await anext(gen)
        await gen.aclose()
        await asyncio.sleep(0)
        return len(lines.idle)

    assert _with_line(monkeypatch, line, body) == 0
    assert line.closed
