"""Qdrant text RAG adapter (BGE 768-d). Call via vector_service when VECTOR_BACKEND=qdrant."""

from __future__ import annotations

import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any

from langchain_core.documents import Document

from app.services.vector_backend.qdrant_common import (
    TEXT_VECTOR_SIZE,
    _is_not_found,
    deterministic_text_point_id,
    ensure_collection,
    get_qdrant_client,
    textbook_upload_filter,
)

logger = logging.getLogger(__name__)


def _embed_docs(docs: list[Document]) -> list[list[float]] | None:
    from app.services.vector_service import _get_embedding_model

    model = _get_embedding_model()
    if model is None:
        return None
    texts = [d.page_content or "" for d in docs]
    return model.embed_documents(texts)


def _embed_query(query: str) -> list[float] | None:
    from app.services.vector_service import _get_embedding_model

    model = _get_embedding_model()
    if model is None:
        return None
    # BGE v1.5's retrieval instruction. Measured on our CBSE books (16 on/off-topic probes,
    # 2026-11-29) it lowered all scores by ~0.04 without separating topics better, so it is
    # off by default; BGE_QUERY_INSTRUCTION=true turns it on (re-tune RETRIEVAL_MIN_TOP_SCORE).
    if _BGE_QUERY_INSTRUCTION and (query or "").strip():
        query = _BGE_QUERY_PREFIX + query.strip()
    return model.embed_query(query)


_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
_BGE_QUERY_INSTRUCTION = os.environ.get("BGE_QUERY_INSTRUCTION", "false").lower() in ("1", "true", "yes")


def add_documents(
    docs: list[Document], *, collection_name: str, replace_existing: bool = True
) -> int:
    """Embed and upsert *docs*.

    replace_existing=True first deletes every vector of the docs' upload, so a
    one-shot re-index never duplicates. Callers that index one upload in several
    batches must clear it once themselves and pass False — otherwise each batch
    wipes the batches before it and only the last one survives.
    """
    if not docs:
        return 0
    from qdrant_client.http import models as qm

    embeddings = _embed_docs(docs)
    if embeddings is None:
        logger.error("Embedding model unavailable — cannot add documents to Qdrant")
        return 0

    ensure_collection(collection_name, vector_size=TEXT_VECTOR_SIZE, distance="Cosine")
    client = get_qdrant_client()

    upload_id = str((docs[0].metadata or {}).get("textbook_upload_id") or "")
    if upload_id and replace_existing:
        try:
            client.delete(
                collection_name=collection_name,
                points_selector=qm.FilterSelector(filter=textbook_upload_filter([upload_id])),
            )
            logger.info(
                "Dedup: removed existing Qdrant vectors for upload_id=%s in '%s'",
                upload_id,
                collection_name,
            )
        except Exception:
            pass

    points = []
    for i, (doc, emb) in enumerate(zip(docs, embeddings)):
        meta = dict(doc.metadata or {})
        uid = str(meta.get("textbook_upload_id") or upload_id or "0")
        # Always store sequential BIGINT string ids in payload
        meta["textbook_upload_id"] = uid
        page = meta.get("page", 0)
        pid = deterministic_text_point_id(uid, page, i, doc.page_content or "")
        payload = {**meta, "page_content": doc.page_content or ""}
        points.append(qm.PointStruct(id=pid, vector=list(emb), payload=payload))

    client.upsert(collection_name=collection_name, points=points)
    invalidate_collection_cache(collection_name)
    logger.info("Added %d documents to Qdrant collection '%s'", len(points), collection_name)
    return len(points)


# Every tutor turn used to scroll the whole subject collection (label map) and the whole chapter
# (chunks) several times over HTTPS. ponytail: per-process TTL caches; writes from the catalog worker
# process don't invalidate them, so a re-indexed chapter can serve old chunks for up to _CHUNKS_TTL_SEC.
# Upgrade path: publish invalidations over Redis if that window matters.
_LABEL_TTL_SEC = 300.0
_CHUNKS_TTL_SEC = 120.0
_CHUNKS_MAX = 32
_cache_lock = threading.Lock()
_label_cache: dict[str, tuple[float, dict[str, str]]] = {}
_chunks_cache: OrderedDict[tuple[str, tuple[str, ...], int], tuple[float, list[Document]]] = OrderedDict()


def invalidate_collection_cache(collection_name: str) -> None:
    with _cache_lock:
        _label_cache.pop(collection_name, None)
        for key in [k for k in _chunks_cache if k[0] == collection_name]:
            del _chunks_cache[key]


def _copy_docs(docs: list[Document]) -> list[Document]:
    # Callers enrich metadata in place; never hand out the cached objects.
    return [Document(page_content=d.page_content, metadata=dict(d.metadata or {})) for d in docs]


def resolve_upload_ids(
    chapter_ids: list[str] | None,
    chapter_names: list[str] | None,
    *,
    collection_name: str,
) -> list[str] | None:
    """Map sequential ids ↔ legacy UUID payloads via content_label scroll (like Chroma sqlite remap)."""
    if not chapter_ids:
        return chapter_ids
    label_to_uid = _label_to_upload_id(collection_name)
    if not label_to_uid:
        return chapter_ids

    known = set(label_to_uid.values())
    names = [str(n).strip() for n in (chapter_names or []) if n and str(n).strip()]
    resolved: list[str] = []
    for i, raw in enumerate(chapter_ids):
        cid = str(raw).strip()
        if not cid:
            continue
        if cid in known:
            resolved.append(cid)
            continue
        name = names[i] if i < len(names) else ""
        mapped = label_to_uid.get(name) if name else None
        if mapped:
            logger.info(
                "[RETRIEVE] mapped upload id %s -> %s via chapter name %r (qdrant)",
                cid,
                mapped,
                name,
            )
            resolved.append(mapped)
        else:
            resolved.append(cid)
    return resolved


def _label_to_upload_id(collection_name: str) -> dict[str, str]:
    with _cache_lock:
        hit = _label_cache.get(collection_name)
    if hit and time.monotonic() - hit[0] < _LABEL_TTL_SEC:
        return hit[1]
    client = get_qdrant_client()
    out: dict[str, str] = {}
    try:
        offset = None
        while True:
            records, offset = client.scroll(
                collection_name=collection_name,
                limit=256,
                offset=offset,
                with_payload=["content_label", "textbook_upload_id"],
                with_vectors=False,
            )
            for rec in records:
                payload = rec.payload or {}
                label = payload.get("content_label")
                uid = payload.get("textbook_upload_id")
                if label and uid:
                    out[str(label)] = str(uid)
            if offset is None:
                break
    except Exception as exc:
        logger.debug("Qdrant label lookup failed for %r: %s", collection_name, exc)
        return out  # don't cache a failed scan
    with _cache_lock:
        _label_cache[collection_name] = (time.monotonic(), out)
    return out


def similarity_search(
    query: str,
    *,
    collection_name: str,
    chapter_ids: list[str] | None = None,
    chapter_names: list[str] | None = None,
    k: int = 5,
) -> list[Document]:
    filter_ids = resolve_upload_ids(chapter_ids, chapter_names, collection_name=collection_name)
    vec = _embed_query(query)
    if vec is None:
        return []
    client = get_qdrant_client()
    try:
        qfilter = textbook_upload_filter(filter_ids) if filter_ids else None
        hits = client.search(
            collection_name=collection_name,
            query_vector=vec,
            query_filter=qfilter,
            limit=k,
            with_payload=True,
        )
    except Exception as exc:
        if _is_not_found(exc):  # subject with nothing indexed yet
            return []
        logger.exception("Qdrant search failed for %s: %s", collection_name, exc)
        return []

    docs: list[Document] = []
    for hit in hits:
        payload = dict(hit.payload or {})
        text = payload.pop("page_content", "") or ""
        # Cosine collections: Qdrant returns similarity (higher = closer), not distance.
        payload["_retrieval_score"] = float(hit.score or 0.0)
        docs.append(Document(page_content=text, metadata=payload))
    return docs


def fetch_chapter_chunks(
    collection_name: str,
    chapter_ids: list[str],
    *,
    chapter_names: list[str] | None = None,
    limit: int = 500,
) -> list[Document]:
    if not chapter_ids:
        return []
    filter_ids = resolve_upload_ids(chapter_ids, chapter_names, collection_name=collection_name)
    if not filter_ids:
        return []
    key = (collection_name, tuple(sorted(filter_ids)), limit)
    with _cache_lock:
        hit = _chunks_cache.get(key)
        if hit and time.monotonic() - hit[0] < _CHUNKS_TTL_SEC:
            _chunks_cache.move_to_end(key)
            return _copy_docs(hit[1])
    client = get_qdrant_client()
    qfilter = textbook_upload_filter(filter_ids)
    out: list[Document] = []
    try:
        offset = None
        while len(out) < limit:
            records, offset = client.scroll(
                collection_name=collection_name,
                scroll_filter=qfilter,
                limit=min(256, limit - len(out)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for rec in records:
                payload = dict(rec.payload or {})
                text = payload.pop("page_content", "") or ""
                if text:
                    out.append(Document(page_content=text, metadata=payload))
            if offset is None:
                break
    except Exception as exc:
        logger.warning("Qdrant fetch_chapter_chunks failed: %s", exc)
        return []
    out.sort(
        key=lambda d: (
            int((d.metadata or {}).get("page", 0) or 0),
            (d.metadata or {}).get("section_number") or "",
        )
    )
    out = out[:limit]
    with _cache_lock:
        _chunks_cache[key] = (time.monotonic(), out)
        while len(_chunks_cache) > _CHUNKS_MAX:
            _chunks_cache.popitem(last=False)
    return _copy_docs(out)


def delete_docs(collection_name: str, *, where_filter: dict | None = None) -> None:
    from qdrant_client.http import models as qm

    client = get_qdrant_client()
    try:
        if where_filter and "textbook_upload_id" in where_filter:
            raw = where_filter["textbook_upload_id"]
            if isinstance(raw, dict) and "$in" in raw:
                ids = [str(x) for x in raw["$in"]]
            else:
                ids = [str(raw)]
            flt = textbook_upload_filter(ids)
            if flt is None:
                return
            client.delete(
                collection_name=collection_name,
                points_selector=qm.FilterSelector(filter=flt),
            )
        else:
            # Full wipe: drop + recreate is safest across Qdrant versions.
            try:
                from app.config import IMAGE_COLLECTION_SUFFIX
                from app.services.vector_backend.qdrant_common import IMAGE_VECTOR_SIZE

                suffix = IMAGE_COLLECTION_SUFFIX or "_images"
                size = IMAGE_VECTOR_SIZE if collection_name.endswith(suffix) else TEXT_VECTOR_SIZE
                client.delete_collection(collection_name)
                ensure_collection(collection_name, vector_size=size)
            except Exception:
                try:
                    client.delete_collection(collection_name)
                except Exception:
                    pass
    except Exception as exc:
        if _is_not_found(exc):
            logger.debug("Qdrant collection '%s' does not exist yet; nothing to delete", collection_name)
            return
        logger.exception("Failed to delete Qdrant docs from '%s'", collection_name)
    invalidate_collection_cache(collection_name)


def collection_stats() -> dict[str, int]:
    client = get_qdrant_client()
    stats: dict[str, int] = {}
    try:
        for coll in client.get_collections().collections:
            info = client.get_collection(coll.name)
            stats[coll.name] = int(info.points_count or 0)
    except Exception:
        logger.exception("Failed to get Qdrant collection stats")
    return stats
