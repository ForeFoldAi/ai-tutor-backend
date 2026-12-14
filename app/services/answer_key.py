"""Official NCERT answers for textbook questions.

Several NCERT books print their answers inside the chapter PDF ("Page No. 2 / <question> /
Ans. <answer>" in Ganita Prakash, for example). When a student asks one of those questions,
the official answer goes into the prompt, and the tutor's final answer is checked against
it: a disagreement triggers one re-solve. ChatGPT cannot show "matches the NCERT answer";
our tutor can.

Answers are read from the chapter's own indexed text — no extra upload, no LLM call.
Nothing happens for chapters without printed answers.
"""

from __future__ import annotations

import logging
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

_SEG_SPLIT_RE = re.compile(r"\s{2,}|\n")
_ANS_START_RE = re.compile(r"^A\s?ns\s*\.\s*", re.I)
_PAGE_SEG_RE = re.compile(r"^#*\s*page\s*no\.?\s*\d+", re.I)
_HEADING_SEG_RE = re.compile(r"^#+\s*|^(?:figure it out|exercises?\s*[\d.]*|try this)\b", re.I)
_WORD_RE = re.compile(r"[a-z]{3,}")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_STOP = frozenset(
    "the and for are with that this what which how many find from into does have has will can "
    "you your its their there these those then than also each such whose when where who why "
    "following given number numbers value".split()
)
_HEADER = "NCERT ANSWER KEY"


@dataclass(frozen=True)
class KeyEntry:
    question: str
    answer: str


def _dedupe_halves(s: str) -> str:
    """'Page No. 2 Page No. 2' / 'Write the … open Write the … open' → one copy (PDF repeats)."""
    s = re.sub(r"\s+", " ", s).strip()
    half = len(s) // 2
    for cut in range(max(0, half - 3), min(len(s), half + 4)):
        left, right = s[:cut].strip(), s[cut:].strip()
        if left and left == right:
            return left
    return s


def extract_entries(text: str) -> list[KeyEntry]:
    """Question/answer pairs from an answers section ('<question>  Ans. <answer>').

    Works on both the raw PDF layout (one line per row) and the indexed text, where the
    cleaner joins rows with double spaces.
    """
    text = re.sub(r"\bA\s*\n\s*ns\s*\.", "Ans.", text or "")
    if len(re.findall(r"\bAns\s*\.", text)) < 3:
        return []
    out: list[KeyEntry] = []
    buf: list[str] = []
    last_answer = ""
    for raw in _SEG_SPLIT_RE.split(text):
        seg = raw.strip()
        if not seg:
            continue
        if _PAGE_SEG_RE.match(seg) or re.match(r"^#+\s*$", seg):
            buf = []
            continue
        if _HEADING_SEG_RE.match(seg) and not _ANS_START_RE.match(seg):
            seg = _HEADING_SEG_RE.sub("", seg).strip()
            if not seg:
                buf = []
                continue
        m = _ANS_START_RE.match(seg)
        if not m:
            # An "Ans." in the middle of a segment: split it there.
            inner = re.search(r"\s(A\s?ns\s*\.\s*)", seg)
            if inner:
                buf.append(seg[: inner.start()])
                seg = seg[inner.start():].strip()
                m = _ANS_START_RE.match(seg)
        if m:
            answer = _dedupe_halves(re.sub(r"\s+A\s?ns\s*\.\s*", " ", seg[m.end():]))[:300]
            question = _dedupe_halves(" ".join(buf))[-500:]
            if len(question) >= 12 and answer and answer != last_answer:
                out.append(KeyEntry(question=question, answer=answer))
                last_answer = answer
            buf = []
            continue
        buf.append(seg)
        if len(buf) > 12:
            buf = buf[-12:]
    return out


def _words(s: str) -> set[str]:
    return {w for w in _WORD_RE.findall((s or "").lower()) if w not in _STOP}


def _nums(s: str) -> list[str]:
    return [n.lstrip("0") or "0" for n in _NUM_RE.findall((s or "").replace(",", ""))]


def match_score(query: str, question: str) -> float:
    """How surely the student's question is this textbook question (0–1)."""
    qw, kw = _words(query), _words(question)
    if len(qw) < 3 or not kw:
        return 0.0
    word_recall = len(qw & kw) / len(qw)
    word_cover = len(qw & kw) / len(kw)
    qn = _nums(query)
    if qn:
        kn = set(_nums(question))
        # PDF text loses superscripts (64² → "642"), so a number may sit inside a longer one.
        hits = sum(1 for n in qn if n in kn or any(n in k for k in kn))
        num_recall = hits / len(qn)
        if num_recall < 0.8:  # same wording, different numbers = a different problem
            return 0.0
        return 0.45 * word_recall + 0.2 * word_cover + 0.35 * num_recall
    return 0.7 * word_recall + 0.3 * word_cover


_cache: "OrderedDict[str, list[KeyEntry]]" = OrderedDict()
_lock = threading.Lock()


def chapter_entries(chapter_chunks: list[Any]) -> list[KeyEntry]:
    if not chapter_chunks:
        return []
    meta0 = getattr(chapter_chunks[0], "metadata", None) or {}
    key = f"{meta0.get('textbook_upload_id') or meta0.get('source')}:{len(chapter_chunks)}"
    with _lock:
        if key in _cache:
            return _cache[key]
    from app.services.chapter_brief import chapter_text
    from app.services.context_builder import order_chunks

    entries = extract_entries(chapter_text(order_chunks(chapter_chunks)))
    with _lock:
        _cache[key] = entries
        while len(_cache) > 64:
            _cache.popitem(last=False)
    if entries:
        logger.info("[ANSWER-KEY] %s: %d official answers", key, len(entries))
    return entries


def find_answer(query: str, chapter_chunks: list[Any]) -> KeyEntry | None:
    entries = chapter_entries(chapter_chunks)
    if not entries:
        return None
    threshold = float(os.environ.get("ANSWER_KEY_MIN_SCORE", "0.72"))
    best, score = None, 0.0
    for e in entries:
        s = match_score(query, e.question)
        if s > score:
            best, score = e, s
    return best if best is not None and score >= threshold else None


def answer_key_block(query: str, chapter_chunks: list[Any]) -> str:
    """Prompt block with the official answer, or '' when the question is not a book question."""
    if os.environ.get("ANSWER_KEY", "1").strip().lower() in ("0", "false", "no", "off"):
        return ""
    hit = find_answer(query, chapter_chunks)
    if hit is None:
        return ""
    return (
        f"{_HEADER} (official answer printed in the textbook for this question — your final answer "
        "must agree with it; still show the full working, and say it matches the NCERT answer):\n"
        f"Textbook question: {hit.question}\nOfficial answer: {hit.answer}"
    )


def official_answer_from_messages(messages: list[dict]) -> str:
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        text = m.get("content") or ""
        at = text.find(_HEADER)
        if at < 0:
            return ""
        line = re.search(r"Official answer:\s*(.+)", text[at:])
        return line.group(1).strip() if line else ""
    return ""


def _final_part(answer: str) -> str:
    m = re.search(r"(?is)\*\*final answer\*\*(.{0,400})", answer or "")
    return m.group(1) if m else (answer or "")[-500:]


def disagrees(answer: str, official: str) -> bool:
    """True when the official answer has numbers and none of them is in the tutor's final answer."""
    want = [n for n in _nums(official) if n not in ("0", "1")]
    if not want or not (answer or "").strip():
        return False
    got = set(_nums(_final_part(answer)))
    return not any(n in got for n in want)


def correction_note(messages: list[dict], answer: str) -> str:
    """Re-solve instruction when the tutor's answer disagrees with the NCERT answer, else ''."""
    official = official_answer_from_messages(messages)
    if not official or not disagrees(answer, official):
        return ""
    return (
        f"Your final answer does not match the official NCERT answer ({official}). Re-check the "
        "question and every step, find the mistake, and write the full corrected answer in the same "
        "format. The final answer must match the NCERT answer."
    )
