"""Check an answer sentence by sentence, before the student sees or hears it.

The checks used to run on the finished answer: chat changed text the student was already reading,
voice had already spoken the mistake, and maths in voice stayed silent until everything was written.
Now a right sentence goes out at once. A wrong number is put right first. From a step that cannot be
put right, the rest is held back, worked out again, and only then sent.
"""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable


class LiveCheck:
    def __init__(
        self,
        *,
        query: str = "",
        verdict=None,
        docs: list | None = None,
        chapter_ids: list[str] | None = None,
        chapter_names: list[str] | None = None,
        hold: bool = False,
    ) -> None:
        self.query, self.verdict, self.docs = query, verdict, docs
        self.chapter_ids, self.chapter_names = chapter_ids, chapter_names
        self.sent = ""
        self.held = ""
        self.holding = hold
        self.praise_removed = False

    async def feed(self, piece: str) -> str:
        """The part of ``piece`` (whole sentences or lines) that may go out now."""
        if self.holding:
            self.held += piece
            return ""
        from app.services.equation_check import check_equations

        text = await self._clean(piece)
        if "=" in text:
            # Read with what came before: "x = 4" is only wrong next to "2x + 3 = 9".
            report = check_equations(self.sent + text)
            if not report.ok or not report.text.startswith(self.sent):
                self.holding, self.held = True, piece
                return ""
            text = report.text[len(self.sent):]
        self.sent += text
        return text

    async def _clean(self, piece: str) -> str:
        from app.services.answer_guard import scrub_false_praise
        from app.services.arithmetic_check import fix_arithmetic_claims
        from app.services.chapter_scope import scrub_wrong_premise_echo

        body = piece.rstrip()
        gap = piece[len(body):]
        text = scrub_wrong_premise_echo(
            fix_arithmetic_claims(body), self.query, docs=self.docs, chapter_names=self.chapter_names
        )
        kept = scrub_false_praise(text, self.verdict, self.query, lead=not self.praise_removed and not re.search(r"\bnot\b", self.sent, re.I))
        if kept != text:
            self.praise_removed = True
        text = kept
        if self.chapter_ids and re.search(r"\bfig", text, re.I):
            from app.services.chat_service.images import scrub_unknown_figure_cites

            text = await asyncio.to_thread(
                scrub_unknown_figure_cites, text, self.chapter_ids, question=self.query
            )
        return text + gap if text.strip() else ""

    async def finish(self, resolve: Callable[[str, str], Awaitable[str]]) -> str:
        """What was held back, after ``resolve(sent, held)`` has put it right."""
        if not self.held.strip():
            return ""
        rest = await self._clean(await resolve(self.sent, self.held))
        self.sent += rest
        self.held = ""
        return rest


def rest_of_answer(sent: str, again: str) -> str:
    """``again`` without an opening it repeats from ``sent``."""
    tail = again.lstrip()
    if sent.strip() and tail.startswith(sent.strip()):
        return tail[len(sent.strip()):].lstrip()
    return tail
