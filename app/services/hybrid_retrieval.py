"""Hybrid retrieval for the chapter tutor: keyword (BM25) + dense hits, fused, then reranked.

Dense-only search (BGE) misses exact textbook terms — "Fig. 9.3", "emergent ray", names,
dates, formula words. We already pull every chunk of the selected chapter (cached) for
heading scope, so BM25 runs over those in memory: no re-index of Qdrant needed.

Pipeline per query:
  dense hits (Qdrant)  ─┐
                        ├─ reciprocal-rank fusion ─ cross-encoder rerank ─ ranked list
  BM25 over chapter  ───┘

Every stage fails open: any error returns the dense list unchanged.
"""
from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*", re.I)
_STOP = frozenset(
    """a an the and or but if then so of to in on at by for with from as is are was were be been
    being am do does did doing have has had having i me my we our you your he she it its they them
    their this that these those there here what which who whom whose why how when where can could
    should would will shall may might must not no yes ok okay please tell explain show give me us
    about into over under than too very just also more most some any all each other such only own
    same few both again further once like really chapter lesson topic book textbook tho na pls
    want know mean means meaning understand""".split()
)


def _env_bool(name: str, default: str) -> bool:
    return os.environ.get(name, default).lower() not in ("0", "false", "no", "off")


HYBRID_ENABLED = _env_bool("HYBRID_RETRIEVAL", "true")
RERANK_ENABLED = _env_bool("RERANKER_ENABLED", "true")
RERANKER_MODEL = os.environ.get("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
RERANK_CANDIDATES = int(os.environ.get("RERANK_CANDIDATES", "24"))
BM25_TOP_N = int(os.environ.get("BM25_TOP_N", "12"))
_RRF_K = 60


def tokenize(text: str) -> list[str]:
    return [t.lower() for t in _WORD_RE.findall(text or "") if t.lower() not in _STOP and len(t) > 1]


def doc_key(doc: Any) -> str:
    meta = getattr(doc, "metadata", None) or {}
    body = (getattr(doc, "page_content", "") or "")[:400]
    raw = f"{meta.get('textbook_upload_id', '')}|{meta.get('page', '')}|{body}"
    return hashlib.sha1(raw.encode("utf-8", "ignore")).hexdigest()


# ---------------------------------------------------------------------------
# BM25 over the chapter's own chunks (index cached per chapter selection)
# ---------------------------------------------------------------------------
_bm25_cache: "OrderedDict[str, tuple[float, Any, list[Any]]]" = OrderedDict()
_bm25_lock = threading.Lock()
_BM25_TTL = 600.0


def _bm25_index(cache_key: str, docs: list[Any]):
    from rank_bm25 import BM25Okapi

    now = time.monotonic()
    with _bm25_lock:
        hit = _bm25_cache.get(cache_key)
        if hit and now - hit[0] < _BM25_TTL and len(hit[2]) == len(docs):
            _bm25_cache.move_to_end(cache_key)
            return hit[1], hit[2]
    corpus = [tokenize(getattr(d, "page_content", "") or "") or ["_"] for d in docs]
    index = BM25Okapi(corpus)
    with _bm25_lock:
        _bm25_cache[cache_key] = (now, index, docs)
        while len(_bm25_cache) > 64:
            _bm25_cache.popitem(last=False)
    return index, docs


def bm25_search(query: str, docs: list[Any], *, cache_key: str, top_n: int = BM25_TOP_N, min_coverage: float = 0.5) -> list[Any]:
    """Top keyword matches. A chunk must contain at least *min_coverage* of the query's
    content words, so a question that only shares one common word pulls in nothing."""
    terms = list(dict.fromkeys(tokenize(query)))
    if not terms or not docs:
        return []
    index, indexed = _bm25_index(cache_key, docs)
    scores = index.get_scores(terms)
    need = max(1, math.ceil(len(terms) * min_coverage))
    ranked = sorted(range(len(indexed)), key=lambda i: -scores[i])
    out: list[Any] = []
    for i in ranked:
        if scores[i] <= 0 or len(out) >= top_n:
            break
        body = set(tokenize(getattr(indexed[i], "page_content", "") or ""))
        if sum(1 for t in terms if t in body) < need:
            continue
        src = indexed[i]  # cached across turns: hand out a copy, never the shared object
        d = type(src)(page_content=src.page_content, metadata=dict(src.metadata or {}))
        d.metadata["_bm25_score"] = float(scores[i])
        out.append(d)
    return out


def rrf_fuse(*ranked_lists: list[Any], k: int = _RRF_K) -> list[Any]:
    scores: dict[str, float] = {}
    first: dict[str, Any] = {}
    for lst in ranked_lists:
        for rank, d in enumerate(lst):
            key = doc_key(d)
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank + 1)
            if key not in first:
                first[key] = d
            else:  # keep the dense score when the same chunk came back from both
                for mk in ("_retrieval_score", "_bm25_score"):
                    if mk in d.metadata and mk not in first[key].metadata:
                        first[key].metadata[mk] = d.metadata[mk]
    return [first[key] for key in sorted(scores, key=lambda x: -scores[x])]


# ---------------------------------------------------------------------------
# Cross-encoder reranker (lazy, shared, CPU-friendly default)
# ---------------------------------------------------------------------------
_reranker = None
_reranker_failed = False
_reranker_lock = threading.Lock()


def _get_reranker():
    global _reranker, _reranker_failed
    if _reranker is not None or _reranker_failed or not RERANK_ENABLED:
        return _reranker
    with _reranker_lock:
        if _reranker is None and not _reranker_failed:
            try:
                from sentence_transformers import CrossEncoder

                _reranker = CrossEncoder(RERANKER_MODEL, max_length=384)
                logger.info("[RERANK] loaded %s", RERANKER_MODEL)
            except Exception as exc:
                _reranker_failed = True
                logger.warning("[RERANK] disabled — could not load %s: %s", RERANKER_MODEL, exc)
    return _reranker


def warm_reranker() -> None:
    """Load the reranker at startup so the first student does not pay for it."""
    model = _get_reranker()
    if model is not None:
        try:
            model.predict([("warm up", "warm up passage")])
        except Exception:
            pass


def rerank(query: str, docs: list[Any], *, top_n: int | None = None) -> list[Any]:
    if not docs or not (query or "").strip():
        return docs
    model = _get_reranker()
    if model is None:
        return docs
    head = docs[:RERANK_CANDIDATES]
    tail = docs[RERANK_CANDIDATES:]
    try:
        t0 = time.monotonic()
        pairs = [(query, (getattr(d, "page_content", "") or "")[:1500]) for d in head]
        scores = model.predict(pairs, batch_size=16, show_progress_bar=False)
        for d, s in zip(head, scores):
            d.metadata["_rerank_score"] = float(s)
        head = [d for _s, d in sorted(zip(scores, head), key=lambda x: -float(x[0]))]
        logger.debug("[RERANK] %d docs in %.0fms", len(pairs), (time.monotonic() - t0) * 1000)
    except Exception as exc:
        logger.warning("[RERANK] failed, keeping fused order: %s", exc)
        return docs
    out = head + tail
    return out[:top_n] if top_n else out


def hybrid_rank(
    query: str,
    dense: list[Any],
    chapter_chunks: list[Any],
    *,
    cache_key: str,
    limit: int,
) -> list[Any]:
    """Fuse dense hits with BM25 over the chapter, then rerank. Returns at most *limit* docs."""
    if not HYBRID_ENABLED:
        return dense
    try:
        keyword: list[Any] = []
        if chapter_chunks:
            # Dense found nothing above its floor (often an off-topic ask): only let in
            # keyword hits that cover most of the question, so off-topic stays off-topic.
            keyword = bm25_search(
                query,
                chapter_chunks,
                cache_key=cache_key,
                min_coverage=0.5 if dense else 0.67,
            )
        fused = rrf_fuse(dense, keyword) if keyword else list(dense)
        ranked = rerank(query, fused)
        return ranked[: max(limit, 1)]
    except Exception as exc:
        logger.warning("[HYBRID] failed, using dense hits: %s", exc)
        return dense
