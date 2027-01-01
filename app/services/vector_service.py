import logging
import os
import shutil
import sqlite3
import sys
import threading
from collections import OrderedDict
from functools import lru_cache
from typing import List

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_community.embeddings import HuggingFaceEmbeddings
from app.config import CHROMA_PATH
from app.services.query_match import document_page, keyword_match_score

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Python 3.14 compat: pydantic v1 cannot infer types from deferred
# annotations (PEP 649). ChromaDB 1.x still uses pydantic.v1.BaseSettings
# which triggers ConfigError("unable to infer type …") on Py 3.14.
# We patch the single failing method so the fallback uses Any for fields
# whose type can't be resolved.  The patch is idempotent and only active
# on 3.14+.
# ---------------------------------------------------------------------------
if sys.version_info >= (3, 14):
    try:
        import pydantic.v1.fields as _pv1_fields
        import pydantic.v1.errors as _pv1_errors

        _orig_set_default_and_type = _pv1_fields.ModelField._set_default_and_type

        if not getattr(_orig_set_default_and_type, "_py314_patched", False):
            def _safe_set_default_and_type(self):  # type: ignore[override]
                try:
                    _orig_set_default_and_type(self)
                except _pv1_errors.ConfigError:
                    from typing import Any, Optional
                    self.type_ = type(self.default) if self.default is not None else Any
                    self.outer_type_ = Optional[self.type_]
                    self.required = self.default is ...
                    self.allow_none = True

            _safe_set_default_and_type._py314_patched = True  # type: ignore[attr-defined]
            _pv1_fields.ModelField._set_default_and_type = _safe_set_default_and_type  # type: ignore[assignment]
    except Exception:
        pass
# ---------------------------------------------------------------------------

_embedding_model = None

# One turn embeds the same question several times (main search, cross-chapter
# coverage check, intent classifier, affect); short texts are memoised.
_EMBED_CACHE_MAX = int(os.environ.get("EMBED_CACHE_MAX", "4096"))
_EMBED_CACHE_MAX_CHARS = 2000


class _CachedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings) -> None:
        self._inner = inner
        self._cache: OrderedDict[tuple[str, str], list[float]] = OrderedDict()
        self._lock = threading.Lock()

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._inner, name)

    def _get(self, key: tuple[str, str]) -> list[float] | None:
        with self._lock:
            vec = self._cache.get(key)
            if vec is not None:
                self._cache.move_to_end(key)
            return vec

    def _put(self, key: tuple[str, str], vec: list[float]) -> None:
        if len(key[1]) > _EMBED_CACHE_MAX_CHARS:
            return
        with self._lock:
            self._cache[key] = vec
            self._cache.move_to_end(key)
            while len(self._cache) > _EMBED_CACHE_MAX:
                self._cache.popitem(last=False)

    def embed_query(self, text: str) -> list[float]:
        key = ("q", text)
        vec = self._get(key)
        if vec is None:
            vec = self._inner.embed_query(text)
            self._put(key, vec)
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float] | None] = [self._get(("d", t)) for t in texts]
        missing = [i for i, v in enumerate(out) if v is None]
        if missing:
            fresh = self._inner.embed_documents([texts[i] for i in missing])
            for i, vec in zip(missing, fresh):
                out[i] = vec
                self._put(("d", texts[i]), vec)
        return out  # type: ignore[return-value]


_embedding_lock = threading.Lock()


def is_embedding_model_loaded() -> bool:
    """True when HuggingFace embeddings are already in memory (no load triggered)."""
    return _embedding_model is not None


def _get_embedding_model():
    """
    Lazily create embeddings to avoid crashing server startup when the
    HF Hub is blocked/unavailable.
    """
    if _embedding_model is not None:
        return _embedding_model
    with _embedding_lock:  # a question during start-up waits for the load, never starts a second one
        return _load_embedding_model()


def _load_embedding_model():
    global _embedding_model
    if _embedding_model is not None:
        return _embedding_model
    try:
        _embedding_model = _CachedEmbeddings(
            HuggingFaceEmbeddings(model_name="BAAI/bge-base-en-v1.5")
        )
        return _embedding_model
    except Exception:
        # If embeddings can't be created (e.g. HF download blocked),
        # fall back to keyword-only retrieval in-memory.
        logger.exception("Embedding model unavailable — semantic retrieval disabled")
        _embedding_model = None
        return None


class KeywordRetriever(BaseRetriever):
    docs: List[Document]
    k: int = 2

    def _get_relevant_documents(self, query: str, *, run_manager=None):
        if not (query or "").strip():
            return self.docs[: self.k]

        scored = []
        for d in self.docs:
            text = d.page_content or ""
            score = keyword_match_score(query, text)
            scored.append((score, document_page(d), d))

        # Higher score first; stable tie-break by page (deterministic across similar queries).
        scored.sort(key=lambda x: (-x[0], x[1]))
        top = [d for s, _p, d in scored if s > 0][: self.k]
        if top:
            return top
        return self.docs[: self.k]


class InMemoryDocVectorStore:
    def __init__(self, docs: List[Document]):
        self.docs = docs

    def as_retriever(self, search_kwargs=None):
        k = 2
        if isinstance(search_kwargs, dict):
            try:
                k = int(search_kwargs.get("k", 2))
            except Exception:
                k = 2
        return KeywordRetriever(docs=self.docs, k=k)


def _sanitize_chroma_env():
    # Some environments inject CHROMA_SERVER_NOFILE with values that break
    # chromadb settings parsing ("unable to infer type ...").
    os.environ.pop("CHROMA_SERVER_NOFILE", None)
    os.environ.pop("chroma_server_nofile", None)
    # Force embedded/local behavior and avoid server-mode flags leaking in.
    os.environ.setdefault("IS_PERSISTENT", "TRUE")
    os.environ.setdefault("ALLOW_RESET", "TRUE")


def create_vector_store(docs):
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        # Legacy wipe-all path is unsafe against a shared Qdrant; use add_documents_to_store.
        logger.warning("create_vector_store ignored under VECTOR_BACKEND=qdrant; use add_documents_to_store")
        from app.services.vector_backend import qdrant_text

        qdrant_text.add_documents(docs, collection_name="langchain")
        return load_vector_store()

    _sanitize_chroma_env()
    from langchain_community.vectorstores import Chroma

    embedding_model = _get_embedding_model()
    if embedding_model is None:
        return InMemoryDocVectorStore(docs)

    try:
        if os.path.isdir(CHROMA_PATH):
            shutil.rmtree(CHROMA_PATH, ignore_errors=True)
        vectorstore = Chroma.from_documents(
            docs,
            embedding_model,
            persist_directory=CHROMA_PATH
        )
        return vectorstore
    except Exception:
        logger.exception("Failed to create Chroma vector store, falling back to in-memory")
        return InMemoryDocVectorStore(docs)

def load_vector_store():
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        # Callers that need a LangChain-like object for legacy /ask use in-memory empty;
        # production RAG uses retrieve_from_collection.
        return InMemoryDocVectorStore([])

    _sanitize_chroma_env()
    from langchain_community.vectorstores import Chroma

    embedding_model = _get_embedding_model()
    if embedding_model is None:
        return InMemoryDocVectorStore([])

    try:
        return Chroma(
            persist_directory=CHROMA_PATH,
            embedding_function=embedding_model
        )
    except Exception:
        logger.exception("Failed to load Chroma vector store, falling back to in-memory")
        return InMemoryDocVectorStore([])


def add_documents_to_store(
    docs, *, collection_name: str = "textbooks", replace_existing: bool = True
) -> int:
    """Add documents to an existing collection (or create it).

    With replace_existing (default), any existing vectors that share the same
    ``textbook_upload_id`` metadata are deleted first so that re-processing a
    chapter never creates duplicate vectors. Batched indexing of one upload must
    clear it once up front and pass replace_existing=False for every batch —
    otherwise each batch deletes the previous ones.

    Returns the number of chunks added.
    """
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        from app.services.vector_backend import qdrant_text

        return qdrant_text.add_documents(
            docs, collection_name=collection_name, replace_existing=replace_existing
        )

    _sanitize_chroma_env()
    from langchain_community.vectorstores import Chroma

    embedding_model = _get_embedding_model()
    if embedding_model is None:
        logger.error("Embedding model unavailable — cannot add documents to store")
        return 0

    # Dedup: remove existing vectors for this upload before re-inserting.
    if docs and replace_existing:
        upload_id = (docs[0].metadata or {}).get("textbook_upload_id")
        if upload_id:
            try:
                import chromadb as _chromadb
                _client = _chromadb.PersistentClient(path=CHROMA_PATH)
                _existing = _client.get_collection(collection_name)
                _existing.delete(where={"textbook_upload_id": upload_id})
                logger.info(
                    "Dedup: removed existing vectors for upload_id=%s in collection '%s'",
                    upload_id, collection_name,
                )
            except Exception:
                pass  # Collection may not exist yet on first insert; that's fine.

    try:
        os.makedirs(CHROMA_PATH, exist_ok=True)
        vs = Chroma(
            collection_name=collection_name,
            persist_directory=CHROMA_PATH,
            embedding_function=embedding_model,
        )
        vs.add_documents(docs)
        logger.info("Added %d documents to collection '%s'", len(docs), collection_name)
        return len(docs)
    except Exception:
        logger.exception("Failed to add %d documents to collection '%s'", len(docs), collection_name)
        return 0


def get_collection_stats() -> dict:
    """Return per-collection document counts from the active vector backend."""
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        from app.services.vector_backend import qdrant_text

        return qdrant_text.collection_stats()

    _sanitize_chroma_env()
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        collections = client.list_collections()
        stats: dict = {}
        for coll in collections:
            stats[coll.name] = coll.count()
        return stats
    except Exception:
        logger.exception("Failed to get ChromaDB collection stats")
        return {}


@lru_cache(maxsize=64)
def _chroma_upload_id_by_content_label(collection_name: str) -> dict[str, str]:
    """Map Chroma ``content_label`` metadata to ``textbook_upload_id`` for one collection."""
    db_path = os.path.join(CHROMA_PATH, "chroma.sqlite3")
    if not os.path.isfile(db_path):
        return {}
    try:
        conn = sqlite3.connect(db_path)
        try:
            rows = conn.execute(
                """
                SELECT em1.string_value, em2.string_value
                FROM embedding_metadata em1
                JOIN embedding_metadata em2
                  ON em1.id = em2.id AND em2.key = 'content_label'
                JOIN embeddings e ON e.id = em1.id
                JOIN segments s ON s.id = e.segment_id
                JOIN collections c ON c.id = s.collection
                WHERE c.name = ? AND em1.key = 'textbook_upload_id'
                GROUP BY em1.string_value, em2.string_value
                """,
                (collection_name,),
            ).fetchall()
        finally:
            conn.close()
    except Exception as exc:
        logger.debug("Chroma label lookup failed for %r: %s", collection_name, exc)
        return {}
    return {label: uid for uid, label in rows if uid and label}


def resolve_chroma_upload_ids(
    chapter_ids: list[str] | None,
    chapter_names: list[str] | None,
    *,
    collection_name: str,
) -> list[str] | None:
    """
    Map API textbook upload IDs to the IDs stored in vector metadata.

    After UUID→bigint PK migration, the store may still hold legacy UUID
    ``textbook_upload_id`` values while clients send sequential DB ids.
    """
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        from app.services.vector_backend import qdrant_text

        return qdrant_text.resolve_upload_ids(
            chapter_ids, chapter_names, collection_name=collection_name
        )

    if not chapter_ids:
        return chapter_ids

    label_to_uid = _chroma_upload_id_by_content_label(collection_name)
    if not label_to_uid:
        return chapter_ids

    known_uids = set(label_to_uid.values())
    names = [str(n).strip() for n in (chapter_names or []) if n and str(n).strip()]
    resolved: list[str] = []

    for i, raw in enumerate(chapter_ids):
        cid = str(raw).strip()
        if not cid:
            continue
        if cid in known_uids:
            resolved.append(cid)
            continue
        name = names[i] if i < len(names) else ""
        chroma_uid = label_to_uid.get(name) if name else None
        if chroma_uid:
            logger.info(
                "[RETRIEVE] mapped upload id %s -> %s via chapter name %r",
                cid,
                chroma_uid,
                name,
            )
            resolved.append(chroma_uid)
            continue
        resolved.append(cid)

    return resolved


def retrieve_from_collection(
    query: str,
    *,
    collection_name: str,
    chapter_ids: list[str] | None = None,
    chapter_names: list[str] | None = None,
    k: int = 5,
) -> list:
    """Retrieve relevant chunks from a specific collection.

    When *chapter_ids* is given, only chunks whose ``textbook_upload_id``
    metadata matches one of the IDs are returned.
    """
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        from app.services.vector_backend import qdrant_text

        return qdrant_text.similarity_search(
            query,
            collection_name=collection_name,
            chapter_ids=chapter_ids,
            chapter_names=chapter_names,
            k=k,
        )

    _sanitize_chroma_env()
    from langchain_community.vectorstores import Chroma

    filter_ids = resolve_chroma_upload_ids(
        chapter_ids, chapter_names, collection_name=collection_name
    )

    embedding_model = _get_embedding_model()
    if embedding_model is None:
        print(f"[RETRIEVE] Embedding model unavailable — cannot retrieve documents")
        return []

    try:
        print(f"[RETRIEVE] collection={collection_name!r}, chapter_ids={chapter_ids}, k={k}")
        vs = Chroma(
            collection_name=collection_name,
            persist_directory=CHROMA_PATH,
            embedding_function=embedding_model,
        )

        where_filter = None
        if filter_ids:
            if len(filter_ids) == 1:
                where_filter = {"textbook_upload_id": filter_ids[0]}
            else:
                where_filter = {"textbook_upload_id": {"$in": filter_ids}}

        print(f"[RETRIEVE] where_filter={where_filter}")

        if where_filter:
            docs = vs.similarity_search(query, k=k, filter=where_filter)
        else:
            docs = vs.similarity_search(query, k=k)

        print(f"[RETRIEVE] got {len(docs)} docs")
        if docs:
            print(f"[RETRIEVE] first doc metadata: {docs[0].metadata}")
        return docs
    except Exception as exc:
        print(f"[RETRIEVE] EXCEPTION: {exc}")
        logger.exception(
            "Failed to retrieve from collection '%s' (chapter_ids=%s)",
            collection_name,
            chapter_ids,
        )
        return []


def fetch_chapter_chunks(
    collection_name: str,
    chapter_ids: list[str],
    *,
    chapter_names: list[str] | None = None,
    limit: int = 500,
) -> list:
    """Load all embedded chunks for the given textbook upload IDs (for heading-aware RAG)."""
    if not chapter_ids:
        return []

    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        from app.services.vector_backend import qdrant_text

        return qdrant_text.fetch_chapter_chunks(
            collection_name,
            chapter_ids,
            chapter_names=chapter_names,
            limit=limit,
        )

    filter_ids = resolve_chroma_upload_ids(
        chapter_ids, chapter_names, collection_name=collection_name
    )
    if not filter_ids:
        return []

    _sanitize_chroma_env()
    try:
        import chromadb
        from langchain_core.documents import Document

        client = chromadb.PersistentClient(path=CHROMA_PATH)
        coll = client.get_collection(collection_name)
        if len(filter_ids) == 1:
            where_filter = {"textbook_upload_id": filter_ids[0]}
        else:
            where_filter = {"textbook_upload_id": {"$in": filter_ids}}

        result = coll.get(
            where=where_filter,
            include=["documents", "metadatas"],
            limit=limit,
        )
        docs_raw = result.get("documents") or []
        metas = result.get("metadatas") or []
        out: list[Document] = []
        for text, meta in zip(docs_raw, metas):
            if text:
                out.append(Document(page_content=text, metadata=meta or {}))
        out.sort(
            key=lambda d: (
                int((d.metadata or {}).get("page", 0) or 0),
                (d.metadata or {}).get("section_number") or "",
            )
        )
        logger.debug(
            "[FETCH] collection=%r uploads=%d chunks=%d",
            collection_name,
            len(chapter_ids),
            len(out),
        )
        return out
    except Exception as exc:
        logger.warning("fetch_chapter_chunks failed: %s", exc)
        return []


def delete_collection_docs(collection_name: str, *, where_filter: dict | None = None) -> None:
    """Delete documents from a collection, optionally matching a metadata filter."""
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        from app.services.vector_backend import qdrant_text

        qdrant_text.delete_docs(collection_name, where_filter=where_filter)
        return

    _sanitize_chroma_env()
    try:
        import chromadb
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        coll = client.get_collection(collection_name)
        if where_filter:
            coll.delete(where=where_filter)
        else:
            ids = coll.get()["ids"]
            if ids:
                coll.delete(ids=ids)
    except Exception:
        logger.exception("Failed to delete docs from collection '%s'", collection_name)


def copy_collection(old: str, new: str) -> bool:
    """Copy all vectors of ``old`` into ``new``; False when ``old`` doesn't exist. ``old`` is left intact."""
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        from app.services.vector_backend import qdrant_common

        return qdrant_common.copy_collection(old, new)

    _sanitize_chroma_env()
    import chromadb

    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        src = client.get_collection(old)
    except Exception:
        return False
    # ponytail: loads the whole collection in one get(); fine for local Chroma, page it if subjects grow huge.
    data = src.get(include=["embeddings", "documents", "metadatas"])
    if data["ids"]:
        client.get_or_create_collection(new, metadata=src.metadata).upsert(
            ids=data["ids"], embeddings=data["embeddings"], documents=data["documents"], metadatas=data["metadatas"]
        )
    return True


def drop_collection(name: str) -> None:
    from app.services.vector_backend import use_qdrant

    if use_qdrant():
        from app.services.vector_backend.qdrant_common import get_qdrant_client
        from app.services.vector_backend.qdrant_text import invalidate_collection_cache

        get_qdrant_client().delete_collection(name)
        invalidate_collection_cache(name)
        return
    _sanitize_chroma_env()
    import chromadb

    chromadb.PersistentClient(path=CHROMA_PATH).delete_collection(name)


def vectorstore_has_documents(vs) -> bool:
    """True if the current store likely has chunks to retrieve (voice vs Jarvis routing)."""
    if vs is None:
        return False
    if isinstance(vs, InMemoryDocVectorStore):
        return bool(vs.docs)
    try:
        coll = getattr(vs, "_collection", None)
        if coll is not None:
            return int(coll.count()) > 0
    except Exception:
        pass
    # Unknown store shape — assume indexed so we never silently switch to non-RAG voice.
    return True
