import asyncio
import json
import logging
import os
import re
from typing import Annotated, Literal

logger = logging.getLogger(__name__)
# Keepalive cadence for NDJSON answer streams (voice server idle-times-out at 20 s).
_STREAM_HEARTBEAT_SEC = float(os.environ.get("STREAM_HEARTBEAT_SEC", "5"))

from fastapi import FastAPI, UploadFile, File, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from app.services.document_service import process_document
from app.services.vector_service import create_vector_store, load_vector_store
from app.config import RETRIEVAL_K
from app.services.chat_service import chapter_aware_qa, chapter_aware_qa_stream, get_qa_chain
from app.core.chat_rate_limit import check_chat_rate_limit
from app.core.student_messages import ANSWER_NOT_IN_CHAPTER, CHAT_ANSWER_FAILED, PDF_ONLY
from app.services.query_match import document_page, keyword_match_score
from app.voice_api import router as voice_router
from app.voice_ws import ws_router
from app.modules.auth.router import router as auth_router
from app.modules.auth.signup.router import router as signup_router, admin_router as signup_admin_router
from app.modules.auth.dependencies import get_current_user, get_current_user_released
from app.modules.users.models import User
from app.modules.auth.bootstrap import seed_test_users_if_missing
from app.modules.catalog.router import router as catalog_router, student_router as student_catalog_router
from app.modules.catalog.textbook_router import router as textbook_catalog_router
from app.modules.teacher.lesson_planner.router import router as lesson_planner_router
from app.modules.teacher.lesson_planner.metrics_router import metrics_router as lesson_planner_metrics_router
from app.modules.teacher.lesson_planner.ws import lesson_planner_ws_router
from app.modules.teacher.students.router import router as tutor_students_router
from app.modules.teacher.assignments.router import router as tutor_assignments_router
from app.modules.teacher.assignments.student_router import router as student_assignments_router
from app.modules.school_admin.router import router as school_admin_router
from app.modules.student_learning.router import router as student_learning_router
from app.modules.student_dashboard.router import router as student_dashboard_router
from app.modules.teacher.dashboard.router import router as tutor_dashboard_router
from app.modules.teacher.progress_analytics.router import router as tutor_progress_analytics_router
from app.modules.student_assistant.router import router as student_assistant_router
from app.modules.live_sessions.router import tutor_router as live_sessions_tutor_router
from app.modules.live_sessions.router import student_router as live_sessions_student_router
from app.modules.search.router import router as search_router
from app.modules.events.ws import events_ws_router
from app.modules.events.middleware import DomainEventMiddleware
from app.services.token_usage import UsageUserMiddleware
from app.modules.learning_intelligence.router import internal_router as lia_internal_router
from app.modules.learning_intelligence.router import tutor_router as lia_tutor_router
from app.modules.notifications.router import router as notifications_router
from app.modules.image_understanding.router import router as tutor_images_router
from app.modules.monitoring.router import router as monitoring_router
from app.modules.monitoring.ingestion.middleware import MonitoringMetricsMiddleware
from app.modules.monitoring.sentry_init import init_sentry

init_sentry()

app = FastAPI()

vectorstore = None
# A student's own uploaded PDF (general /ai-tutor chat) stays theirs: one store per user,
# never the shared default index (that leaked one student's PDF into everyone's answers).
_USER_VECTORSTORES: "dict[int, object]" = {}
_USER_VECTORSTORE_CAP = 200
# Text of one PDF kept in the database (about 1,000 pages).
_SAVED_PDF_CHARS = 3_000_000


def _keep_pdf(user_id: int, store: object) -> None:
    if len(_USER_VECTORSTORES) >= _USER_VECTORSTORE_CAP and user_id not in _USER_VECTORSTORES:
        _USER_VECTORSTORES.pop(next(iter(_USER_VECTORSTORES)))
    _USER_VECTORSTORES[user_id] = store


def _saved_pdf(user_id: int):
    """The student's PDF from the database, after a restart dropped it from memory."""
    from langchain_core.documents import Document

    from app.core.database import SessionLocal
    from app.modules.student_learning import saved_state
    from app.services.vector_service import InMemoryDocVectorStore

    with SessionLocal() as db:
        rows = saved_state.load(db, user_id, "pdf")
    if not rows:
        return None
    return InMemoryDocVectorStore([Document(page_content=r["text"], metadata={"page": r.get("page") or 0}) for r in rows])


def _save_pdf(user_id: int, docs: list) -> bool:
    from app.core.database import SessionLocal
    from app.modules.student_learning import saved_state

    rows, room = [], _SAVED_PDF_CHARS
    for d in docs:
        # PostgreSQL text cannot hold NUL, which some PDFs contain.
        text = (d.page_content or "").replace("\x00", "")
        room -= len(text)
        if room < 0:
            break
        rows.append({"text": text, "page": document_page(d)})
    with SessionLocal() as db:
        return saved_state.save(db, user_id, "pdf", rows)


def _store_for_user(user_id: int | None):
    global vectorstore
    if user_id is not None and user_id in _USER_VECTORSTORES:
        return _USER_VECTORSTORES[user_id]
    if user_id is not None and (saved := _saved_pdf(user_id)) is not None:
        _keep_pdf(user_id, saved)
        return saved
    if vectorstore is None:
        vectorstore = load_vector_store()
    return vectorstore


@app.get("/health")
def health() -> dict[str, str]:
    """Lightweight liveness probe for Railway/Docker (no model loading)."""
    return {"status": "ok"}


# Browsers reject Allow-Origin: * when credentials are on — list frontends explicitly.
_DEFAULT_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:5173,http://127.0.0.1:5173"
_raw_origins = os.environ.get("ALLOWED_ORIGINS", _DEFAULT_ORIGINS).strip()
_ALLOWED_ORIGINS = [o.strip() for o in _raw_origins.split(",") if o.strip() and o.strip() != "*"]
if "*" in _raw_origins and not _ALLOWED_ORIGINS:
    logger.warning(
        "ALLOWED_ORIGINS=* is ignored with credentials — set explicit frontend URLs in production"
    )
_ALLOW_ORIGIN_REGEX = os.environ.get(
    "ALLOWED_ORIGIN_REGEX",
    # Anyone can open an ngrok address, so tunnels are not trusted: list yours in ALLOWED_ORIGINS.
    r"https?://(localhost|127\.0\.0\.1)(:\d+)?",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_ALLOWED_ORIGINS,
    allow_origin_regex=_ALLOW_ORIGIN_REGEX,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(DomainEventMiddleware)
app.add_middleware(UsageUserMiddleware)
app.add_middleware(MonitoringMetricsMiddleware)

app.include_router(voice_router)
# Retired FastAPI voice websocket (/ws/voice): voice runs on the Nest RTC server now.
# Kept behind a flag for old clients only; off by default so it is not open attack surface.
if os.environ.get("ENABLE_LEGACY_WS_VOICE", "false").lower() in ("1", "true", "yes"):
    app.include_router(ws_router)
app.include_router(auth_router)
app.include_router(signup_router)
app.include_router(signup_admin_router)
app.include_router(catalog_router)
app.include_router(textbook_catalog_router)
app.include_router(student_catalog_router)
app.include_router(lesson_planner_router)
app.include_router(lesson_planner_metrics_router)
app.include_router(lesson_planner_ws_router)
app.include_router(tutor_students_router)
app.include_router(tutor_assignments_router)
app.include_router(student_assignments_router)
app.include_router(school_admin_router)
app.include_router(student_learning_router)
app.include_router(student_dashboard_router)
app.include_router(tutor_dashboard_router)
app.include_router(tutor_progress_analytics_router)
app.include_router(student_assistant_router)
app.include_router(live_sessions_tutor_router)
app.include_router(live_sessions_student_router)
app.include_router(search_router)
app.include_router(events_ws_router)
app.include_router(lia_internal_router)
app.include_router(lia_tutor_router)
app.include_router(notifications_router)
app.include_router(tutor_images_router)
app.include_router(monitoring_router)


@app.on_event("startup")
def _startup() -> None:
    from app.core.production_checks import validate_production_settings

    validate_production_settings()
    seed_test_users_if_missing()
    try:
        from app.services.catalog_pipeline.dispatcher import _can_use_celery
        from app.services.catalog_pipeline.handlers.chapter_handler import fail_interrupted_jobs

        if not _can_use_celery():  # this process runs catalog jobs, so any left "running" died with it
            fail_interrupted_jobs(include_queued=True)
    except Exception as exc:
        logger.warning("Interrupted-job cleanup skipped (non-fatal): %s", exc)
    try:
        from app.core.celery_autostart import start_celery_sidecar

        start_celery_sidecar()
    except Exception as exc:
        logger.warning("CELERY_AUTOSTART skipped (non-fatal): %s", exc)
    import threading

    def _warm_tts():
        try:
            # ponytail: pin voice without network probe — asyncio.run(resolve_voice())
            # leaves edge-tts aiohttp sessions → "Event loop is closed" / Unclosed client session.
            from app.services import edge_tts_service as ets

            ets._resolved_voice = ets.PRIMARY_VOICE
            logger.info("Edge TTS voice ready: %s", ets.PRIMARY_VOICE)
        except Exception as exc:
            logger.warning("TTS pre-warm failed (non-fatal): %s", exc)

    def _warm_multimodal():
        from app.config import USE_MULTIMODAL_IMAGE_RETRIEVAL, WARM_MULTIMODAL_ON_STARTUP

        if not USE_MULTIMODAL_IMAGE_RETRIEVAL or not WARM_MULTIMODAL_ON_STARTUP:
            return
        try:
            from app.services.image_service.multimodal_encoder import clip_model_available

            if clip_model_available():
                logger.info("CLIP multimodal model pre-warmed and ready")
            else:
                logger.warning(
                    "CLIP multimodal not available — image search uses keyword fallback. "
                    "Set HF_TOKEN in .env and restart."
                )
        except Exception as exc:
            logger.warning("CLIP pre-warm failed (non-fatal): %s", exc)

    def _warm_embeddings():
        try:
            from app.services.voice_performance import warm_embeddings_sync, warm_turn_sync

            if warm_embeddings_sync():
                logger.info("BGE embeddings pre-warmed for voice RAG")
                warm_turn_sync()
        except Exception as exc:
            logger.warning("Embedding pre-warm failed (non-fatal): %s", exc)

    def _warm_voice_protection():
        try:
            from app.services.voice_protection_preload import warm_voice_protection_models

            warm_voice_protection_models()
        except Exception as exc:
            logger.warning("Voice protection preload failed (non-fatal): %s", exc)

    def _warm_whisper():
        try:
            from app.services.voice_whisper_stt import warm_whisper

            warm_whisper()
        except Exception as exc:
            logger.warning("Whisper pre-warm failed (non-fatal): %s", exc)

    threading.Thread(target=_warm_tts, daemon=True).start()
    threading.Thread(target=_warm_whisper, daemon=True).start()
    threading.Thread(target=_warm_embeddings, daemon=True).start()

    def _warm_reranker():
        try:
            from app.services.hybrid_retrieval import warm_reranker

            warm_reranker()
        except Exception as exc:
            logger.warning("Reranker pre-warm failed (non-fatal): %s", exc)

    threading.Thread(target=_warm_reranker, daemon=True).start()
    threading.Thread(target=_warm_multimodal, daemon=True).start()
    threading.Thread(target=_warm_voice_protection, daemon=True).start()

    def _seed_lia_concept_graph():
        import os

        if os.environ.get("LIA_ENABLED", "true").lower() not in ("1", "true", "yes"):
            return
        if os.environ.get("LIA_SEED_CONCEPT_GRAPH", "true").lower() not in ("1", "true", "yes"):
            return
        try:
            from app.core.database import SessionLocal
            from app.services.learning_intelligence.algorithms.concept_graph import seed_concept_graph

            db = SessionLocal()
            try:
                result = seed_concept_graph(db)
                db.commit()
                logger.info("LIA concept graph seeded: %s", result)
            finally:
                db.close()
        except Exception as exc:
            logger.warning("LIA concept graph seed failed (non-fatal): %s", exc)

    threading.Thread(target=_seed_lia_concept_graph, daemon=True).start()


@app.on_event("shutdown")
def _shutdown() -> None:
    try:
        from app.core.celery_autostart import stop_celery_sidecar

        stop_celery_sidecar()
    except Exception as exc:
        logger.warning("CELERY_AUTOSTART stop failed (non-fatal): %s", exc)


@app.get("/health/voice")
def voice_health():
    """Voice stack readiness: VAD, noise, TTS, speaker, preload, queues."""
    from app.config import (
        NOISE_SUPPRESSION_ENABLED,
        NOISE_SUPPRESSION_PROVIDER,
        SPEAKER_VERIFICATION_ENABLED,
        VAD_ENABLED,
        VOICE_PROTECTION_ENABLED,
        VOICE_SESSION_PROFILE,
        VOICE_SESSION_REDIS,
        VOICE_SPEECH_QUEUE_MAXSIZE,
        VOICE_TTS_PREFETCH,
        VOICE_TTS_PREFETCH_DEPTH,
        VOICE_WHISPER_ENABLED,
    )
    from app.services.edge_tts_service import PRIMARY_VOICE
    from app.services.voice_noise_suppress import noise_status
    from app.services.voice_protection_metrics import snapshot
    from app.services.voice_protection_preload import preload_status
    from app.services.voice_speaker import speaker_status
    from app.services.voice_vad import vad_status
    from app.services.voice_whisper_stt import whisper_available
    from app.services.voice_session_profile import _backend_name as session_voice_backend

    preload = preload_status()
    vad = vad_status()
    noise = noise_status()
    speaker = speaker_status()
    ready = bool(
        (not VAD_ENABLED or vad.get("available"))
        and (not NOISE_SUPPRESSION_ENABLED or True)
        and (not SPEAKER_VERIFICATION_ENABLED or speaker.get("backend"))
        and (not VOICE_WHISPER_ENABLED or whisper_available())
    )
    return {
        "ok": ready,
        "protection_enabled": VOICE_PROTECTION_ENABLED,
        "vad": vad,
        "noise": noise,
        "noise_provider": NOISE_SUPPRESSION_PROVIDER,
        "speaker": speaker,
        "tts": {
            "provider": "edge-tts",
            "voice": PRIMARY_VOICE,
            "prefetch": VOICE_TTS_PREFETCH,
            "prefetch_depth": VOICE_TTS_PREFETCH_DEPTH,
            "speech_queue_maxsize": VOICE_SPEECH_QUEUE_MAXSIZE,
        },
        "stt": {
            "browser": True,
            "whisper_enabled": VOICE_WHISPER_ENABLED,
            "whisper_available": whisper_available(),
        },
        "session_voice": {
            "enabled": VOICE_SESSION_PROFILE,
            "redis_enabled": VOICE_SESSION_REDIS,
            "backend": session_voice_backend(),
        },
        "models_loaded": preload,
        "metrics": snapshot(),
        "queue_health": {
            "speech_queue_maxsize": VOICE_SPEECH_QUEUE_MAXSIZE,
            "tts_queue_depth": snapshot().get("tts_queue_depth", 0),
        },
    }


@app.get("/health/ai-models")
def ai_models_health():
    """
    Which AI models are configured for this deployment (text chat, RAG, images, voice).
    """
    from app.config import (
        HF_TOKEN,
        LLM_BASE_URL,
        LLM_MODEL,
        MISTRAL_API_KEY,
        MISTRAL_MODEL,
        MULTIMODAL_IMAGE_MODEL,
        USE_MULTIMODAL_IMAGE_RETRIEVAL,
        llm_api_key_for,
        llm_base_url_for,
        llm_model_for,
    )
    from app.modules.image_understanding.ocr.service import ocr_status
    from app.services.image_service.multimodal_encoder import clip_model_available, current_model_name
    from app.services.vector_service import is_embedding_model_loaded
    from app.services.voice_whisper_stt import whisper_available

    clip_ok = False
    if USE_MULTIMODAL_IMAGE_RETRIEVAL:
        try:
            clip_ok = clip_model_available()
        except Exception:
            clip_ok = False

    provider = "mistral_api" if "mistral.ai" in LLM_BASE_URL else "openai_compatible"

    return {
        "models": {
            "text_chat": {
                "provider": provider,
                "model": MISTRAL_MODEL,
                "configured": bool(MISTRAL_API_KEY),
                "base_url": LLM_BASE_URL,
                "default_model": LLM_MODEL,
                "models_by_feature": {
                    "chat": llm_model_for("chat"),
                    "voice": llm_model_for("voice"),
                    "lesson": llm_model_for("lesson"),
                    "assistant": llm_model_for("assistant"),
                },
                "base_url_by_feature": {
                    "chat": llm_base_url_for("chat"),
                    "voice": llm_base_url_for("voice"),
                    "lesson": llm_base_url_for("lesson"),
                    "assistant": llm_base_url_for("assistant"),
                },
                "api_key_configured_by_feature": {
                    "chat": bool(llm_api_key_for("chat")),
                    "voice": bool(llm_api_key_for("voice")),
                    "lesson": bool(llm_api_key_for("lesson")),
                    "assistant": bool(llm_api_key_for("assistant")),
                },
            },
            "text_rag_embeddings": {
                "model": "BAAI/bge-base-en-v1.5",
                "loaded": is_embedding_model_loaded(),
            },
            "image_retrieval": {
                "mode": "clip_chroma" if (USE_MULTIMODAL_IMAGE_RETRIEVAL and clip_ok) else "keyword_heuristic",
                "enabled": USE_MULTIMODAL_IMAGE_RETRIEVAL,
                "clip_model": current_model_name() if clip_ok else MULTIMODAL_IMAGE_MODEL,
                "clip_loaded": clip_ok,
                "hf_token_set": bool(HF_TOKEN),
            },
            "image_understanding": {
                "vision_model": llm_model_for("vision"),
                "vision_api_key_configured": bool(llm_api_key_for("vision")),
                "ocr": ocr_status(),
            },
            "voice_tts": {
                "provider": "edge-tts",
                "voice": "en-IN-NeerjaNeural",
                "fallback_voice": "en-IN-PrabhatNeural",
                "format": "audio/mpeg",
            },
            "voice_stt": {
                "provider": "browser_webspeech",
                "server_whisper": whisper_available(),
                "postprocess": True,
            },
            "voice_protection": {
                "enabled": True,
                "vad": "silero",
                "speaker": "ecapa_or_mfcc",
                "noise": "spectral_gate",
            },
        }
    }


class ChatRequest(BaseModel):
    query: str


class ConversationTurn(BaseModel):
    role: str
    content: str


class ChapterChatRequest(BaseModel):
    query: str = ""
    board: str
    class_level: str
    subject_name: str
    chapter_ids: list[str] | None = None
    chapter: str | None = None
    chapter_names: list[str] | None = None
    conversation_history: list[ConversationTurn] | None = None
    # Older-turn notes from the Nest voice server (ConversationMemory dict): the
    # summary and every student question, so turns past the recent window still count.
    conversation_memory: dict | None = None
    images_only: bool = False
    agent_mode: str | None = None  # ask | practice | explain
    voice_mode: bool = False
    image_ids: list[str] | None = None
    # Voice session state (NestJS → FastAPI)
    tutor_state: str | None = None
    explained_points: list[str] | None = None
    quiz_pending: bool = False
    quiz_question: str | None = None
    quiz_attempts: int = 0
    nest_intent: str | None = None  # simplify | example | quiz | none
    dialogue_act: str | None = None  # closing | ack | intro — skip chapter RAG
    filler_phrase_played: str | None = None
    affect_trajectory: list[str] | None = None
    # Standing "keep it short" (both modes) and the text tutor's open quiz, echoed back in "done".
    prefers_short: bool = False
    # Adaptive difficulty from the voice tutor (1 easy … 5 hard) and the current streak (Phase 4 #20).
    difficulty: int | None = None
    correct_streak: int = 0
    wrong_streak: int = 0
    quiz_state: dict | None = None
    # Which part of a long whole-chapter walkthrough to teach (Continue button; 1-based).
    overview_part: int | None = None
    # Active topic-lesson plan (from lesson_chat_context) so a side question stays on this topic.
    lesson_context: str | None = None


def _fallback_answer_from_docs(query: str, store=None):
    """
    If local Llama GGUF model is missing, answer from retrieved document chunks
    directly so PDF Q&A can still work.
    """
    if store is None:
        return ANSWER_NOT_IN_CHAPTER

    retriever = store.as_retriever(search_kwargs={"k": RETRIEVAL_K})
    docs = retriever.invoke(query)
    if not docs:
        return ANSWER_NOT_IN_CHAPTER

    best_text = ""
    best_score = -1
    best_page = 10**9
    for d in docs:
        text = (d.page_content or "").strip()
        if not text:
            continue
        score = keyword_match_score(query, text)
        pg = document_page(d)
        if score > best_score or (score == best_score and pg < best_page):
            best_score = score
            best_page = pg
            best_text = text

    if not best_text:
        return ANSWER_NOT_IN_CHAPTER

    parts = re.split(r"(?<=[.?!])\s+", best_text)
    snippet = " ".join(parts[:2]).strip()
    if not snippet:
        snippet = best_text[:500].strip()
    return snippet


async def tutor_qa_answer_for_query(query: str, user_id: int | None = None) -> tuple[str, str | None]:
    """
    Same logic as ``POST /chat`` for producing the answer string.

    Returns ``(answer, retrieval_warning)``. ``retrieval_warning`` is set when
    Mistral is unavailable (missing API key) and the retrieval-only fallback was used.
    """
    store = _store_for_user(user_id)

    try:
        qa_chain = get_qa_chain(store)
        text = (qa_chain.run(query) or "").strip()
        return text, None
    except FileNotFoundError as e:
        text = (_fallback_answer_from_docs(query, store) or "").strip()
        return text, str(e)


@app.post("/upload")
async def upload_pdf(
    _current_user: Annotated[User, Depends(get_current_user_released)],
    file: UploadFile = File(...),
):

    filename = file.filename or "document.pdf"
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail=PDF_ONLY)

    # Never build the path from the client filename ("../x.pdf" would write outside the cwd).
    import tempfile

    fd, file_path = tempfile.mkstemp(prefix="upload_", suffix=".pdf")
    with os.fdopen(fd, "wb") as f:
        f.write(await file.read())

    try:
        docs = process_document(file_path)
        # In-memory and per user: create_vector_store() writes into the shared Qdrant
        # "langchain" collection (or wipes the Chroma folder), which is not safe for uploads.
        from app.services.vector_service import InMemoryDocVectorStore

        user_id = int(_current_user.id)
        _keep_pdf(user_id, InMemoryDocVectorStore(docs))
        await asyncio.to_thread(_save_pdf, user_id, docs)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to process PDF: {e}")
    finally:
        try:
            if os.path.exists(file_path):
                os.remove(file_path)
        except Exception:
            pass

    return {
        "message": "PDF processed successfully",
        "chunks": len(docs)
    }


@app.post("/chat")
async def chat(
    req: ChatRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    check_chat_rate_limit(_current_user.id)
    response, warning = await tutor_qa_answer_for_query(req.query, int(_current_user.id))
    if warning is not None:
        return {
            "answer": response,
            "mode": "retrieval_fallback",
            "warning": warning,
        }
    return {"answer": response}


@app.post("/auth/chat")
async def chapter_chat(
    req: ChapterChatRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """Chapter-aware chat: retrieve from the subject's ChromaDB collection,
    optionally filtered to the selected chapter IDs."""
    if not (req.query or "").strip() and not (req.image_ids or []):
        raise HTTPException(status_code=400, detail="Please type a question or attach an image.")
    from app.modules.student_learning.chapter_access import assert_chapter_access_new_session

    assert_chapter_access_new_session(_current_user, req.chapter_ids)
    if not req.images_only:
        check_chat_rate_limit(_current_user.id)
    from app.services.chapter_collection import resolve_chat_collection

    collection = resolve_chat_collection(
        req.board, req.class_level, req.subject_name, req.chapter_ids
    )
    logger.debug(
        "[CHAT] collection=%r chapter_ids=%s query=%r",
        collection, req.chapter_ids, (req.query or "")[:80],
    )
    history = (
        [{"role": t.role, "content": t.content} for t in req.conversation_history]
        if req.conversation_history
        else None
    )
    try:
        answer, related_images, math_lesson, science_experiment = await chapter_aware_qa(
            req.query or "",
            collection_name=collection,
            chapter_ids=req.chapter_ids,
            class_level=req.class_level,
            board=req.board,
            subject_name=req.subject_name,
            chapter=req.chapter or "",
            chapter_names=req.chapter_names,
            conversation_history=history,
            student_name=_current_user.full_name,
            student_key=str(_current_user.id),
            images_only=req.images_only,
            agent_mode=req.agent_mode,
            image_ids=req.image_ids,
            student_user_id=int(_current_user.id),
            lesson_context=req.lesson_context,
        )
    except Exception as exc:
        from app.modules.image_understanding.errors import ImageUnderstandingError

        if isinstance(exc, ImageUnderstandingError):
            raise HTTPException(status_code=400, detail=exc.user_message) from None
        raise
    return {
        "answer": answer,
        "related_images": related_images,
        "math_lesson": math_lesson,
        "science_experiment": science_experiment,
    }


class AnswerFeedbackRequest(BaseModel):
    """Thumbs up / down on one tutor answer (Phase 6, item 28)."""

    rating: Literal["up", "down"]
    question: str = Field(default="", max_length=2000)
    answer: str = Field(default="", max_length=8000)
    previous_answer: str = Field(default="", max_length=8000)
    note: str = Field(default="", max_length=500)
    subject_name: str | None = None
    class_level: str | None = None
    chapter: str | None = None
    channel: Literal["chat", "voice"] = "chat"


@app.post("/auth/chat/feedback")
async def answer_feedback(
    req: AnswerFeedbackRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """Thumbs-down answers go to the problem log, which feeds the test set (scripts/eval)."""
    from app.services import problem_log

    logger.info("[FEEDBACK] rating=%s channel=%s subject=%s", req.rating, req.channel, req.subject_name)
    if req.rating == "down":
        problem_log.record(
            ["thumbs_down"],
            query=req.question,
            answer=req.answer,
            previous_answer=req.previous_answer,
            subject=req.subject_name or "",
            class_level=req.class_level or "",
            chapter=req.chapter or "",
            channel=req.channel,
            note=req.note,
        )
    return {"ok": True}


class TopicLessonRequest(BaseModel):
    board: str
    class_level: str
    subject_name: str
    chapter_ids: list[str]
    chapter: str | None = None
    chapter_names: list[str] | None = None
    # What the student said ("let's start topic 4", "next topic", a topic title), or an index.
    topic_ref: str = ""
    topic_index: int | None = None
    # 0-based topic being taught now, so "next topic" can be resolved.
    current_index: int | None = None
    # Only say which topic it is (fast, no LLM): the plan is fetched in a second call.
    resolve_only: bool = False
    # Lesson mode: an ordinary question opens the topic whose text covers it.
    match_content: bool = False


@app.post("/auth/topic-lesson")
async def topic_lesson(
    req: TopicLessonRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """Step-by-step lesson plan for one textbook topic (cached per topic text).

    Returns {"found": false} when the topic or its pages cannot be resolved; the caller
    then answers as a normal chat turn.
    """
    from app.modules.student_learning.chapter_access import assert_chapter_access_new_session
    from app.services import lesson_progress
    from app.services.llm_client import seconds_until_available
    from app.services.topic_lesson import build_topic_lesson, ready_topics

    assert_chapter_access_new_session(_current_user, req.chapter_ids)
    chapter_name = req.chapter or (req.chapter_names[0] if req.chapter_names else "")
    scope = dict(
        board=req.board,
        class_level=req.class_level,
        subject_name=req.subject_name,
        chapter_ids=req.chapter_ids,
        chapter_name=chapter_name,
    )
    # Only a plan build has progress to show; "which topic is it" answers at once.
    tracked = req.topic_index is not None and not req.resolve_only and bool(req.chapter_ids)

    def build() -> dict | None:
        if tracked:
            lesson_progress.begin(req.chapter_ids[0], req.topic_index)
        try:
            out = build_topic_lesson(
                **scope,
                topic_ref=req.topic_ref,
                topic_index=req.topic_index,
                current_index=req.current_index,
                resolve_only=req.resolve_only,
                match_content=req.match_content,
            )
        except Exception as exc:
            code = getattr(getattr(exc, "response", None), "status_code", None)
            if tracked and code in (429, 503):
                lesson_progress.finish("waiting", max(5.0, seconds_until_available("topic_lesson")))
            elif tracked:
                lesson_progress.finish("failed")
            raise
        if tracked:
            lesson_progress.finish("ready" if out else "failed")
        return out

    try:
        lesson = await asyncio.to_thread(build)
    except Exception as exc:
        logger.warning("[LESSON] topic lesson failed for %s %r: %s", req.chapter_ids, req.topic_ref, exc)
        lesson = None
    if lesson:
        return {"found": True, **lesson}
    if not tracked:
        return {"found": False}
    # Why there is no lesson, when to try again, and what the student can open meanwhile.
    out = {"found": False, "progress": lesson_progress.snapshot(req.chapter_ids[0], req.topic_index), "ready_topics": []}
    try:
        out["ready_topics"] = await asyncio.to_thread(ready_topics, **scope)
    except Exception as exc:
        logger.warning("[LESSON] ready topics for %s: %s", req.chapter_ids, exc)
    return out


class TopicLessonProgressRequest(BaseModel):
    chapter_ids: list[str]
    topic_index: int


@app.post("/auth/topic-lesson/progress")
async def topic_lesson_progress(
    req: TopicLessonProgressRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """How far a lesson being built has got: {status, percent, stage, retry_in}."""
    from app.services import lesson_progress

    if not req.chapter_ids:
        return {"status": "none", "percent": 0, "stage": ""}
    return lesson_progress.snapshot(req.chapter_ids[0], req.topic_index)


class TopicLessonPartDone(BaseModel):
    key: str
    weak: bool = False


class TopicLessonCompleteRequest(BaseModel):
    board: str
    class_level: str
    subject_name: str
    chapter_ids: list[str]
    chapter: str | None = None
    chapter_names: list[str] | None = None
    topic_index: int
    # Parts of the lesson gone through: {"key", "weak"}. Older clients send none.
    parts: list[TopicLessonPartDone] | None = None
    # False: a part ended and the topic goes on.
    finished: bool = True


class TopicLessonGradeRequest(BaseModel):
    question: str
    answer: str
    # A check question: one expected answer. A test question / explain-back: several points.
    expected: str = ""
    points: list[str] | None = None
    # What the step taught, so an answer that goes against it is caught.
    lesson: str = ""


@app.post("/auth/topic-lesson/grade")
async def topic_lesson_grade(
    req: TopicLessonGradeRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """Grade a lesson answer: {"grade": ...} for a check, {"covered": [indexes]} for points."""
    from app.services.topic_lesson import grade_answer, grade_points

    answer = (req.answer or "")[:2000]
    if req.points:
        points = [p[:300] for p in req.points[:8]]
        covered, not_answer = await grade_points(req.question[:500], points, answer)
        return {"covered": covered, "not_answer": not_answer}
    grade, why = await grade_answer(req.question[:500], req.expected[:500], answer, req.lesson[:2500])
    return {"grade": grade, "why": why}


class TopicLessonAgainRequest(BaseModel):
    question: str
    expected: str = ""
    answer: str = ""
    lesson: str = ""
    class_level: str = ""


@app.post("/auth/topic-lesson/again")
async def topic_lesson_again(
    req: TopicLessonAgainRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """After two wrong answers: the idea taught another way with a new question ({} when none)."""
    from app.services.topic_lesson import teach_again

    m = re.search(r"\d+", req.class_level or "")
    got = await teach_again(
        f"Class {m.group(0) if m else 8}", req.lesson[:2500], req.question[:500], req.expected[:500], req.answer[:500]
    )
    return got or {}


class TopicLessonInteractiveRequest(BaseModel):
    kind: str  # science_experiment | math_lesson
    query: str
    experiment_type: str | None = None
    topic_key: str | None = None
    board: str = ""
    class_level: str = ""
    subject_name: str = ""
    chapter_ids: list[str] | None = None
    chapter: str | None = None


@app.post("/auth/topic-lesson/interactive")
async def topic_lesson_interactive(
    req: TopicLessonInteractiveRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """Resolve a lesson-step lab or math visual for text + voice teaching steps."""
    from app.services.topic_lesson_interactive import resolve_lesson_interactive

    return await asyncio.to_thread(
        resolve_lesson_interactive,
        kind=req.kind,
        query=(req.query or "")[:500],
        class_level=req.class_level,
        subject_name=req.subject_name,
        experiment_type=req.experiment_type,
        topic_key=req.topic_key,
    )


class LessonSceneRequest(BaseModel):
    template: str
    params: dict = {}
    class_level: str = ""


@app.post("/auth/lesson-scene")
async def lesson_scene_rebuild(
    req: LessonSceneRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """Rebuild a lesson picture after the student moves a slider: same checks, fresh captions.

    No step text here (the student chose the numbers), so labels and numbers are not re-grounded;
    every range, rule and maths claim is still checked. Returns ``{"scene": null}`` when they fail.
    """
    from app.services.lesson_scene import build_scene

    params = req.params if len(str(req.params)) < 4000 else {}
    return {"scene": build_scene({"template": req.template[:40], "params": params}, req.class_level)}


@app.post("/auth/topic-lesson/complete")
async def topic_lesson_complete(
    req: TopicLessonCompleteRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """Mark a topic covered after the student finished its whole lesson."""
    from app.core.database import SessionLocal
    from app.modules.student_learning.chapter_access import assert_chapter_access_new_session
    from app.services.topic_lesson import mark_topic_complete

    assert_chapter_access_new_session(_current_user, req.chapter_ids)
    if not req.chapter_ids or not str(req.chapter_ids[0]).isdigit():
        return {"ok": False}

    def _run() -> bool:
        with SessionLocal() as db:
            return mark_topic_complete(
                db,
                _current_user,
                board=req.board,
                class_level=req.class_level,
                subject_name=req.subject_name,
                chapter_id=int(req.chapter_ids[0]),
                chapter_name=req.chapter or (req.chapter_names[0] if req.chapter_names else ""),
                topic_index=req.topic_index,
                parts=[p.model_dump() for p in req.parts[:40]] if req.parts is not None else None,
                finished=req.finished,
            )

    try:
        return {"ok": await asyncio.to_thread(_run)}
    except Exception as exc:
        logger.warning("[LESSON] mark complete failed for %s: %s", req.chapter_ids, exc)
        return {"ok": False}


@app.post("/auth/chat/stream")
async def chapter_chat_stream(
    req: ChapterChatRequest,
    _current_user: Annotated[User, Depends(get_current_user_released)],
):
    """
    Streaming chapter chat (NDJSON).

    Each line is a JSON object:
      {"type":"token","content":"..."}
      {"type":"related_images","images":[...]}  (may appear mid-answer)
      {"type":"math_lesson","lesson":{...},"clean_answer":"..."}  (after answer completes)
      {"type":"science_experiment","experiment":{...},"clean_answer":"..."}  (science subjects)
      {"type":"done"}
    """
    if not (req.query or "").strip() and not (req.image_ids or []):
        raise HTTPException(status_code=400, detail="Please type a question or attach an image.")
    from app.modules.student_learning.chapter_access import assert_chapter_access_new_session

    assert_chapter_access_new_session(_current_user, req.chapter_ids)
    check_chat_rate_limit(_current_user.id)
    from app.services.chapter_collection import resolve_chat_collection

    collection = resolve_chat_collection(
        req.board, req.class_level, req.subject_name, req.chapter_ids
    )
    logger.debug(
        "[STREAM] collection=%r chapter_ids=%s query=%r",
        collection, req.chapter_ids, (req.query or "")[:80],
    )

    async def ndjson_generator():
        pending: list[bytes] = []

        async def emit_imgs(imgs: list[dict]) -> None:
            pending.append(
                (json.dumps({"type": "related_images", "images": imgs}, ensure_ascii=False, default=str) + "\n").encode()
            )

        async def emit_clean(clean: str) -> None:
            pending.append(
                (json.dumps({"type": "clean_answer", "content": clean}, ensure_ascii=False) + "\n").encode()
            )

        async def emit_lesson(lesson: dict | None, clean_answer: str) -> None:
            if not lesson:
                return
            pending.append(
                (
                    json.dumps(
                        {"type": "math_lesson", "lesson": lesson, "clean_answer": clean_answer},
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                ).encode()
            )

        async def emit_experiment(experiment: dict | None, clean_answer: str) -> None:
            if not experiment:
                return
            pending.append(
                (
                    json.dumps(
                        {
                            "type": "science_experiment",
                            "experiment": experiment,
                            "clean_answer": clean_answer,
                        },
                        ensure_ascii=False,
                        default=str,
                    )
                    + "\n"
                ).encode()
            )

        async def emit_status(payload: dict) -> None:
            pending.append(
                (json.dumps(payload, ensure_ascii=False, default=str) + "\n").encode()
            )

        history = (
            [{"role": t.role, "content": t.content} for t in req.conversation_history]
            if req.conversation_history
            else None
        )
        voice_meta: dict = {}

        async def with_heartbeat(gen):
            """Yield a ping while the answer stream is silent (e.g. the math/science panel pass
            after the prose) so clients' idle timers don't mistake post-processing for a hang."""
            it = gen.__aiter__()
            nxt = asyncio.ensure_future(it.__anext__())
            try:
                while True:
                    done, _ = await asyncio.wait({nxt}, timeout=_STREAM_HEARTBEAT_SEC)
                    if not done:
                        yield None
                        continue
                    try:
                        item = nxt.result()
                    except StopAsyncIteration:
                        return
                    yield item
                    nxt = asyncio.ensure_future(it.__anext__())
            finally:
                if not nxt.done():
                    nxt.cancel()

        from app.services.answer_layouts import learner_level_var

        learner_level_var.set(
            (req.difficulty, req.correct_streak, req.wrong_streak) if req.difficulty else None
        )
        try:
            async for token in with_heartbeat(chapter_aware_qa_stream(
                req.query or "",
                collection_name=collection,
                chapter_ids=req.chapter_ids,
                class_level=req.class_level,
                board=req.board,
                subject_name=req.subject_name,
                chapter=req.chapter or "",
                chapter_names=req.chapter_names,
                emit_related_images=emit_imgs,
                emit_clean_answer=emit_clean,
                emit_math_lesson=emit_lesson,
                emit_science_experiment=emit_experiment,
                emit_status=emit_status,
                conversation_history=history,
                conversation_memory=req.conversation_memory,
                student_name=_current_user.full_name,
                student_key=str(_current_user.id),
                agent_mode=req.agent_mode,
                voice_mode=req.voice_mode,
                tutor_state=req.tutor_state or "TEACHING",
                explained_points=req.explained_points,
                quiz_pending=req.quiz_pending,
                quiz_question=req.quiz_question or "",
                quiz_attempts=req.quiz_attempts,
                nest_intent=req.nest_intent,
                dialogue_act=req.dialogue_act,
                filler_phrase_played=req.filler_phrase_played,
                affect_trajectory=req.affect_trajectory,
                voice_metadata_out=voice_meta,
                image_ids=req.image_ids,
                student_user_id=int(_current_user.id),
                prefers_short=req.prefers_short,
                quiz_state=req.quiz_state,
                overview_part=req.overview_part,
                lesson_context=req.lesson_context,
            )):
                while pending:
                    yield pending.pop(0)
                if token is None:
                    yield b'{"type":"ping"}\n'
                    continue
                if token:
                    yield (json.dumps({"type": "token", "content": token}, ensure_ascii=False) + "\n").encode()

            while pending:
                yield pending.pop(0)
            done_payload: dict = {"type": "done"}
            if req.voice_mode and voice_meta:
                done_payload.update(
                    {
                        k: voice_meta[k]
                        for k in (
                            "tutor_state",
                            "explained_points",
                            "affect_summary",
                            "affect_hint",
                            "affect_primary",
                            "affect_trajectory",
                            "quiz_expected",
                            "timing",
                            "sources",
                            "grounded",
                            "llm_failed",
                            "truncated",
                            "topic_tag",
                        )
                        if k in voice_meta
                    }
                )
            elif voice_meta:
                done_payload.update(
                    {
                        k: voice_meta[k]
                        for k in (
                            "quiz_state",
                            "explained_points",
                            "prefers_short",
                            "truncated",
                            "overview_next_part",
                            "overview_parts",
                            "sources",
                            "grounded",
                            "llm_failed",
                            "topic_tag",
                            "equations_checked",
                            "equations_verified",
                            "math_engine_solved",
                        )
                        if k in voice_meta
                    }
                )
            yield (json.dumps(done_payload, ensure_ascii=False, default=str) + "\n").encode()
        except Exception as exc:
            from app.modules.image_understanding.errors import ImageUnderstandingError

            logger.exception("[STREAM] chapter chat failed: %s", exc)
            while pending:
                yield pending.pop(0)
            if isinstance(exc, ImageUnderstandingError):
                yield (
                    json.dumps({"type": "error", "content": exc.user_message}, ensure_ascii=False) + "\n"
                ).encode()
                yield (
                    json.dumps({"type": "token", "content": exc.user_message}, ensure_ascii=False) + "\n"
                ).encode()
            else:
                yield (
                    json.dumps({"type": "token", "content": CHAT_ANSWER_FAILED}, ensure_ascii=False) + "\n"
                ).encode()
            yield (json.dumps({"type": "done"}, ensure_ascii=False) + "\n").encode()

    return StreamingResponse(
        ndjson_generator(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff"},
    )


# ---------------------------------------------------------------------------
# Debug: pedagogy figure-rank inspector
# ---------------------------------------------------------------------------

class FigureRankDebugRequest(BaseModel):
    query: str
    chapter_ids: list[str]
    chapter_names: list[str] | None = None
    chapter: str | None = None
    # Optional: supply board/class_level/subject_name to enable RAG doc retrieval
    board: str | None = None
    class_level: str | None = None
    subject_name: str | None = None
    top_n: int = 12


@app.post("/auth/debug/figure-rank", dependencies=[Depends(get_current_user)])
async def debug_figure_rank(req: FigureRankDebugRequest):
    """
    Developer endpoint: returns per-figure pedagogy score breakdowns.

    Useful for inspecting why a specific query returned unexpected images.
    Accepts optional board/class_level/subject_name to enable RAG retrieval
    (adds section-overlap scores); otherwise figures are ranked on caption
    BGE + concept overlap + page proximity only.

    Response schema:
      {
        "query": "...",
        "intent": { "topic_phrases": [...], "preferred_types": [...], ... },
        "figures": [
          { "file_name": ..., "caption": ..., "image_type": ..., "page": ...,
            "scores": { "caption": 42.1, "section": 30.0, ... },
            "final": 55.3, "url": ... },
          ...
        ]
      }
    """
    from app.services.image_service.textbook_image_retrieval import debug_rank_figures
    from app.services.image_service.image_intent_extractor import extract_image_intent
    from app.services.vector_service import retrieve_from_collection

    docs: list = []
    if req.board and req.class_level and req.subject_name:
        collection = f"{req.board}_{req.class_level}_{req.subject_name}".replace(" ", "_")
        try:
            docs = retrieve_from_collection(
                req.query,
                collection_name=collection,
                chapter_ids=req.chapter_ids,
                k=5,
            ) or []
        except Exception as exc:
            logger.warning("debug_figure_rank: RAG retrieval failed: %s", exc)

    intent = extract_image_intent(req.query, docs)
    figures = debug_rank_figures(
        req.chapter_ids,
        req.chapter_names or [],
        req.chapter or "",
        req.query,
        docs,
        top_n=req.top_n,
    )

    return {
        "query": req.query,
        "rag_docs_used": len(docs),
        "intent": {
            "core_concept": intent.core_concept,
            "required_terms": intent.required_terms,
            "concept_tokens": sorted(intent.concept_tokens),
            "preferred_types": intent.preferred_types,
            "excluded_types": intent.excluded_types,
            "rag_section_tokens": sorted(intent.rag_section_tokens),
            "query_type": intent.query_type,
        },
        "figures": figures,
    }
