"""Encyclopedia lookup for factual questions in Ask Learn Mastro's free mode (no API key).

The model answers "who/what/when" questions from memory, and a mid-size model gets the
specific fact wrong (asked for Gandhi's guru it listed Tolstoy, Tagore and Vivekananda
and missed Gokhale). Textbook text doesn't always use the question's words either (the
book says "at Gokhale's advice", never "guru").

So for factual questions we read Wikipedia's public API:
  1. search for the subject and take its main article,
  2. keep the sentences that match the question (with relation words expanded:
     guru → mentor, teacher, influenced, advice …),
  3. read the opening paragraph of the people/things those sentences name, keeping only
     the ones that mention the subject ("…political guru of … Mahatma Gandhi").
Only the question text is sent; failures fall back to a normal answer.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import dataclass, field

import httpx

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("REFERENCE_LOOKUP", "true").lower() not in ("0", "false", "no")
API = os.environ.get("WIKIPEDIA_API_URL", "https://en.wikipedia.org/w/api.php")
USER_AGENT = os.environ.get("WIKIPEDIA_USER_AGENT", "LearnMastroTutor/1.0 (educational tutoring app)")
TIMEOUT_SEC = float(os.environ.get("REFERENCE_LOOKUP_TIMEOUT_SEC", "4"))

_FACT_RE = re.compile(
    r"\b(?:who|whom|whose|when|where|which|"
    r"what\s+(?:is|was|are|were)\s+(?:the\s+)?(?:name|capital|meaning|full\s+form|date|year|population|height)|"
    r"how\s+(?:many|old|tall|long|far)|"
    r"guru|teacher|mentor|father\s+of|mother\s+of|founder|founded|invented|discovered|"
    r"born|died|wrote|author\s+of|written\s+by|capital\s+of|first\s+(?:person|man|woman|indian)|"
    r"known\s+as|called|title\s+of)\b",
    re.I,
)
_NOT_FACT_RE = re.compile(
    r"\b(?:my\s+(?:progress|marks|subjects?|streak|homework)|how\s+am\s+i|"
    r"solve|calculate|simplify|\d+\s*[+\-×x*/÷^]\s*\d+)\b",
    re.I,
)
_QUESTION_WORDS = {
    "who", "whom", "whose", "what", "when", "where", "which", "why", "how", "is", "was", "are", "were",
    "the", "a", "an", "of", "in", "on", "for", "to", "did", "does", "do", "tell", "me", "about", "please",
    "pls", "can", "you", "explain", "name", "s",
}
# Relation words in the question → words the encyclopedia uses for the same idea, weighted:
# exact relation words count most; loose ones ("influenced") barely count, so they never
# crowd out the real answer ("political guru", "at the request of Gokhale").
_EXPAND: dict[str, tuple[tuple[str, float], ...]] = {
    "guru": (("guru", 3), ("mentor", 3), ("teacher", 2), ("disciple", 2), ("advice", 1.5), ("request", 1.5),
             ("introduced", 1.5), ("consulted", 1.5), ("guide", 1.5), ("influenced", 0.5), ("inspired", 0.5)),
    "teacher": (("teacher", 3), ("taught", 2.5), ("mentor", 2), ("studied under", 2), ("guru", 2)),
    "mentor": (("mentor", 3), ("guru", 3), ("teacher", 2), ("advice", 1.5), ("guide", 1.5)),
    "father": (("father", 3), ("son of", 2), ("parents", 1)),
    "mother": (("mother", 3), ("son of", 1.5), ("daughter of", 1.5), ("parents", 1)),
    "founder": (("founded", 3), ("founder", 3), ("established", 2.5), ("formed", 2), ("set up", 2)),
    "founded": (("founded", 3), ("founder", 2.5), ("established", 2.5), ("formed", 2), ("set up", 2)),
    "invented": (("invented", 3), ("inventor", 3), ("invention", 2), ("developed", 1.5), ("discovered", 1.5)),
    "discovered": (("discovered", 3), ("discovery", 2.5), ("found", 1), ("invented", 1.5)),
    "born": (("born", 3), ("birth", 2)),
    "died": (("died", 3), ("death", 2.5), ("assassinated", 2.5), ("killed", 2)),
    "wrote": (("wrote", 3), ("written", 3), ("author", 2.5), ("composed", 2.5), ("lyrics", 2), ("published", 1)),
    "written": (("wrote", 3), ("written", 3), ("author", 2.5), ("composed", 2.5), ("lyrics", 2)),
    "capital": (("capital", 3),),
    "wife": (("wife", 3), ("married", 2.5), ("spouse", 2.5)),
    "husband": (("husband", 3), ("married", 2.5), ("spouse", 2.5)),
    "first": (("first", 3),),
}


@dataclass
class ReferenceNotes:
    subject: str
    sentences: list[str] = field(default_factory=list)
    related: list[tuple[str, str]] = field(default_factory=list)  # (title, opening lines)

    @property
    def titles(self) -> list[str]:
        return [self.subject] + [t for t, _ in self.related]


def needs_reference(question: str) -> bool:
    q = (question or "").strip()
    if not ENABLED or not q or len(q) > 300 or _NOT_FACT_RE.search(q):
        return False
    return bool(_FACT_RE.search(q))


def _content_words(question: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z\-]+", question.replace("'s", " "))
    return [w for w in words if w.lower() not in _QUESTION_WORDS]


def _weights(words: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for w in words:
        lw = w.lower()
        for term, wt in _EXPAND.get(lw, ((lw, 2.0),)):
            out[term] = max(out.get(term, 0), wt)
    return out


def _get(client: httpx.Client, **params) -> dict:
    resp = client.get(API, params={"format": "json", "formatversion": 2, **params})
    resp.raise_for_status()
    return resp.json()


def _sentences(text: str) -> list[str]:
    text = re.sub(r"\n=+[^=\n]+=+\n", "\n", text)  # drop section headings
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(])", re.sub(r"\s+", " ", text))
    return [p.strip() for p in parts if 30 <= len(p.strip()) <= 400]


_NAME_RE = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:[A-Z][a-z]+|[A-Z]\.)){0,3})\b")

_cache: dict[str, tuple[float, ReferenceNotes | None]] = {}
_backoff_until = 0.0
_TTL = 3600.0


def lookup(question: str) -> ReferenceNotes | None:
    if not needs_reference(question):
        return None
    key = question.strip().lower()
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < _TTL:
        return hit[1]
    global _backoff_until
    if time.monotonic() < _backoff_until:
        return None
    try:
        notes = _lookup(question)
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 429:
            # Wikipedia asked us to slow down: answer without notes for a minute.
            _backoff_until = time.monotonic() + 60
        logger.info("[REF] lookup failed: %s", exc)
        return None  # never cache a failure
    except Exception as exc:
        logger.info("[REF] lookup failed: %s", exc)
        return None
    _cache[key] = (time.monotonic(), notes)
    if len(_cache) > 2000:
        _cache.pop(next(iter(_cache)))
    return notes


def _lookup(question: str) -> ReferenceNotes | None:
    words = _content_words(question)
    if not words:
        return None
    relation = [w for w in words if w.lower() in _EXPAND]
    subject_words = [w for w in words if w.lower() not in _EXPAND] or words
    with httpx.Client(timeout=TIMEOUT_SEC, headers={"User-Agent": USER_AGENT}) as client:
        # 1. Wikipedia's own ranking on all the question's words picks the article
        #    ("wrote national anthem India" -> Jana Gana Mana, "capital Australia" -> ...).
        found = _get(client, action="query", list="search", srsearch=" ".join(words), srlimit=5)
        titles = [
            r["title"] for r in found.get("query", {}).get("search", [])
            if not re.match(r"(?i)^(list of|index of|outline of)|\(disambiguation\)$", r["title"])
        ]
        if not titles:
            return None
        subject = titles[0]
        page = _get(client, action="query", prop="extracts", explaintext=1, titles=subject, redirects=1)
        pages = page.get("query", {}).get("pages", [])
        text = (pages[0].get("extract") if pages else "") or ""
        if not text:
            return None
        # 2. Sentences that match the question, relation words weighted; naming the subject helps.
        weights = _weights(relation) if relation else _weights(words)
        subj_tokens = {w.lower() for w in subject_words} | {
            t.lower() for t in re.findall(r"[A-Za-z]{3,}", subject.split(" (")[0])
        }
        scored = []
        for i, sent in enumerate(_sentences(text)):
            low = sent.lower()
            score = sum(wt for term, wt in weights.items() if re.search(rf"\b{re.escape(term)}", low))
            if score <= 0:
                continue
            if any(re.search(rf"\b{re.escape(t)}\b", low) for t in subj_tokens):
                score += 1
            scored.append((score, i, sent))
        top = sorted(scored, key=lambda x: (-x[0], x[1]))[:6]
        # The article's opening lines carry its key facts ("…formed in 1969"): always include them.
        opening = _sentences(text.split("\n\n", 1)[0])[:2] or _sentences(text)[:2]
        chosen = sorted(top, key=lambda x: x[1])
        sentences = opening + [x[2] for x in chosen if x[2] not in opening]
        # 3. Opening lines of the next search hit and of people/things the best sentences
        #    name — kept only if they mention the subject ("…political guru of … Gandhi").
        subject_key = subject.split(" (")[0].split()[-1].lower()
        names: list[str] = [t for t in titles[1:3] if t != subject]
        for sent in sentences:
            for m in _NAME_RE.finditer(sent):
                name = m.group(1)
                if (
                    len(name) > 3
                    and name.lower() not in subject.lower()
                    and name.split()[0].lower() not in _QUESTION_WORDS
                    and name not in names
                ):
                    names.append(name)
        related: list[tuple[str, str]] = []
        if names:
            intro = _get(
                client, action="query", prop="extracts", exintro=1, explaintext=1, exlimit=8,
                titles="|".join(names[:8]), redirects=1,
            )
            for p in intro.get("query", {}).get("pages", []):
                ext = re.sub(r"\s+", " ", p.get("extract") or "").strip()
                low = ext.lower()
                if not ext or subject_key not in low:
                    continue
                rel = sum(wt for term, wt in weights.items() if term in low)
                related.append((rel, p.get("title") or "", (" ".join(_sentences(ext)[:2]) or ext[:400])[:500]))
        related.sort(key=lambda x: -x[0])
    notes = ReferenceNotes(subject=subject, sentences=sentences, related=[(t, x) for _, t, x in related[:3]])
    logger.info("[REF] %r -> %s (+%s)", question[:60], subject, [t for t, _ in notes.related])
    return notes


def prompt_block(notes: ReferenceNotes) -> str:
    lines = [f"REFERENCE NOTES (Wikipedia, '{notes.subject}' and related articles):"]
    lines += [f"- {s}" for s in notes.sentences]
    for title, text in notes.related:
        lines.append(f"- {title}: {text}")
    lines.append(
        "Use these notes for the facts in your answer when they cover the question; they beat your memory. "
        "If they don't cover it, answer carefully and say you're not certain rather than guessing."
    )
    return "\n".join(lines)
