"""
Real-time AI Voice Tutor via WebSocket.

Concurrent pipeline:
  LLM tokens → speech-unit chunking → asyncio.Queue → TTS orchestrator (prefetch) → MP3 frames
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from typing import AsyncIterator, Awaitable, Callable

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect
from fastapi.websockets import WebSocketState

from app.config import (
    VOICE_ANON_MAX_CONCURRENT,
    VOICE_INTERRUPT_CANCEL_SEC,
    VOICE_MAX_AUDIO_BYTES,
)
from app.core.student_messages import VOICE_ANSWER_FAILED, VOICE_SERVER_ERROR

from app.services.tts_provider import stream_tts, voice_for_gender
from app.services.voice_stt_postprocess import postprocess_voice_transcript
from app.services.voice_chunking import VoicePipelineTiming, extract_voice_chunks
from app.services.voice_streaming import (
    SpeechTokenBuffer,
    create_speech_unit_queue,
    enqueue_speech_unit,
    flush_units_from_buffer,
    idle_flush_loop,
)
from app.services.voice_tts_orchestrator import clear_speech_queue, tts_worker

logger = logging.getLogger(__name__)

ws_router = APIRouter()

# Queue sentinel: end TTS worker for this turn (shared with voice_tts_orchestrator)
_TTS_STOP = None

# Base64 expands ~4/3 over raw bytes; cap the encoded string length accordingly.
_MAX_AUDIO_B64_LEN = (VOICE_MAX_AUDIO_BYTES * 4 // 3) + 64

# Guest voice sessions are allowed by design (mirrors the unauthenticated REST
# fallback), but each turn calls paid LLM/TTS APIs — bound the worst case.
_anon_sessions = 0


async def _emit_stream_metrics(
    ws: WebSocket,
    timing: VoicePipelineTiming,
    phase: str,
    **extra: str,
) -> None:
    from app.services.voice_performance import export_voice_turn_metrics

    export_voice_turn_metrics(timing, phase=phase, **extra)
    await _send(
        ws,
        {"type": "stream_metrics", "metrics": timing.summary(), "phase": phase},
    )


async def _run_llm_producer(
    ws: WebSocket,
    token_iter: AsyncIterator[str],
    sentence_queue: asyncio.Queue[str | None],
    stop: asyncio.Event,
    timing: VoicePipelineTiming,
    full_tokens: list[str],
) -> None:
    """Producer: stream LLM tokens → speech units (Phase 2 bounded queue + metrics)."""
    buffer = SpeechTokenBuffer()

    async def emit_metrics(phase: str) -> None:
        await _emit_stream_metrics(ws, timing, phase)

    idle_task = asyncio.create_task(
        idle_flush_loop(buffer, sentence_queue, stop, timing, emit_metrics=emit_metrics),
        name="voice-idle-flush",
    )
    first_token = True

    try:
        async for token in token_iter:
            if stop.is_set():
                return

            if first_token:
                timing.mark_llm_first_token()
                first_token = False

            full_tokens.append(token)
            await _send(ws, {"type": "ai_text_token", "token": token})

            await buffer.append_token(token)
            timing.record_tokens_streamed(buffer.tokens_streamed)
            await flush_units_from_buffer(
                buffer, sentence_queue, timing, emit_metrics=emit_metrics
            )

        async with buffer.lock:
            remainder = buffer.buf.strip()
            buffer.buf = ""

        if remainder and not stop.is_set():
            await enqueue_speech_unit(
                sentence_queue,
                timing,
                remainder,
                buffer,
                emit_metrics=emit_metrics,
            )

    finally:
        idle_task.cancel()
        try:
            await idle_task
        except asyncio.CancelledError:
            pass


class _Session:
    __slots__ = (
        "board",
        "class_level",
        "subject_name",
        "chapter_ids",
        "chapter",
        "chapter_names",
        "history",
        "memory",
        "student_name",
        "student_key",
        "tutor_state",
        "last_topic",
        "quiz_pending",
        "quiz_question",
        "quiz_attempts",
        "explained_points",
        "learner_profile",
        "_learner_load_task",
        "tts_voice",
        "voice_session_id",
        "stt_mode",
        "vocab",
        "vocab_task",
        "turn_suspect",
        "stt_hint",
        "pending_confirm",
    )

    def __init__(self) -> None:
        from app.services.conversation_memory import ConversationMemory

        self.board = ""
        self.class_level = ""
        self.subject_name = ""
        self.chapter_ids: list[str] | None = None
        self.chapter = ""
        self.chapter_names: list[str] = []
        self.history: list[dict] = []
        self.memory = ConversationMemory()
        self.student_name = ""
        self.student_key = ""
        self.tutor_state = "LISTENING"
        self.last_topic = ""
        self.quiz_pending = False
        self.quiz_question = ""
        self.quiz_attempts = 0
        self.explained_points: list[str] = []
        self.learner_profile = None
        self._learner_load_task: asyncio.Task | None = None
        self.tts_voice: str | None = None
        self.voice_session_id: str = ""
        self.stt_mode: str = "hybrid"
        self.vocab = None  # ChapterVocab, built after session_start
        self.vocab_task: asyncio.Task | None = None
        self.turn_suspect = False  # this turn's transcript is doubtful -> keep out of history
        self.stt_hint = ""
        self.pending_confirm = ""  # transcript awaiting "yes, that's what I said"

    def configure(self, msg: dict) -> None:
        self.board = msg.get("board", self.board)
        self.class_level = msg.get("class_level", self.class_level)
        self.subject_name = msg.get("subject_name", self.subject_name)
        self.student_name = msg.get("student_name", self.student_name) or self.student_name
        self.chapter_ids = msg.get("chapter_ids", self.chapter_ids)
        self.chapter = msg.get("chapter", self.chapter)
        raw_names = msg.get("chapter_names")
        if isinstance(raw_names, list):
            self.chapter_names = [str(x) for x in raw_names if str(x).strip()]
        elif isinstance(raw_names, str) and raw_names.strip():
            self.chapter_names = [raw_names.strip()]
        picked = voice_for_gender(msg.get("voice_gender"), msg.get("tts_voice"))
        if picked is not None:
            self.tts_voice = picked
        sid = str(msg.get("voice_session_id") or "").strip()
        if sid:
            self.voice_session_id = sid
        mode = str(msg.get("stt_mode") or "").strip()
        if mode in ("hybrid", "volume_only"):
            self.stt_mode = mode

    def remember(self, role: str, content: str) -> None:
        self.history.append({"role": role, "content": content})
        if len(self.history) > 20:
            self.history = self.history[-20:]

    @property
    def has_context(self) -> bool:
        return bool(self.board and self.subject_name)

    @property
    def collection(self) -> str:
        return f"{self.board}_{self.class_level}_{self.subject_name}".replace(" ", "_")


async def _send(ws: WebSocket, payload: dict) -> None:
    try:
        if ws.client_state == WebSocketState.CONNECTED:
            await ws.send_json(payload)
    except Exception:
        pass


async def _general_answer_stream(
    question: str,
    session: _Session,
    *,
    understanding_scores: dict | None = None,
    learner_snapshot: dict | None = None,
) -> AsyncIterator[str]:
    """General (no-chapter) voice answers — voice-tuned prompt (same builder
    chapter_aware_qa_stream uses for its own voice_live_teaching branch), not
    the text-chat prompt — this path is still real-time TTS, not a read-aloud
    document."""
    from app.services.chat_service import _stream_mistral_async
    from app.services.voice_tutor import (
        LearnerProfileSnapshot,
        TutorState,
        UnderstandingScores,
        build_voice_mistral_messages,
        classify_reply_intent,
    )

    try:
        tutor_st = TutorState(session.tutor_state)
    except ValueError:
        tutor_st = TutorState.TEACHING
    scores = understanding_scores or {}
    understanding = UnderstandingScores(
        understanding=float(scores.get("understanding", 0.5)),
        confidence=float(scores.get("confidence", 0.5)),
        confusion=float(scores.get("confusion", 0.0)),
        is_affirmation=bool(scores.get("is_affirmation")),
        wants_expansion=bool(scores.get("wants_expansion")),
        wants_quiz=bool(scores.get("wants_quiz")),
    )
    learner = LearnerProfileSnapshot(**learner_snapshot) if learner_snapshot else None

    messages = build_voice_mistral_messages(
        question,
        "(No chapter excerpt — use accurate general knowledge briefly.)",
        class_level=session.class_level,
        board=session.board,
        subject_name=session.subject_name,
        chapter=session.chapter,
        student_name=session.student_name,
        conversation_history=session.history,
        tutor_state=tutor_st,
        understanding=understanding,
        learner=learner,
        expand_deep=understanding.wants_expansion or understanding.confusion >= 0.55,
        quiz_pending=session.quiz_pending,
        quiz_question=session.quiz_question,
        quiz_attempts=session.quiz_attempts,
        explained_points=session.explained_points,
        reply_intent=classify_reply_intent(question, quiz_pending=session.quiz_pending),
    )
    async for token in _stream_mistral_async(messages, feature="voice"):
        yield token


def _schedule_vocab_load(session: _Session) -> None:
    """Build the chapter vocabulary in the background (used to bias + repair STT)."""
    from app.services.voice_chapter_vocab import load_chapter_vocab

    if session.vocab_task and not session.vocab_task.done():
        return
    if not session.has_context:
        return

    async def _run() -> None:
        session.vocab = await asyncio.to_thread(
            load_chapter_vocab, session.collection, session.chapter_ids, session.chapter_names
        )

    session.vocab_task = asyncio.create_task(_run(), name="voice-vocab")


async def _get_vocab(session: _Session):
    task = session.vocab_task
    if session.vocab is None and task is not None and not task.done():
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=0.4)
        except Exception:
            pass
    return session.vocab


def _last_assistant(session: _Session) -> str:
    for turn in reversed(session.history):
        if (turn.get("role") or "").lower() == "assistant":
            return (turn.get("content") or "").strip()
    return ""


def _text_similarity(a: str, b: str) -> float:
    import difflib
    import re as _re

    na = " ".join(_re.findall(r"[a-z0-9']+", (a or "").lower()))
    nb = " ".join(_re.findall(r"[a-z0-9']+", (b or "").lower()))
    if not na or not nb:
        return 0.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


async def _refine_transcript(
    session: _Session, browser_text: str, audio: bytes | None
) -> dict:
    """Turn browser text (+ optional audio) into the best transcript for this turn.

    Order: server Whisper with chapter-biased prompt -> chapter homophone repair.
    Returns text, hints, confidence, suspect and needs_confirm.
    """
    from app.services.voice_chapter_vocab import is_student_correction
    from app.services.voice_cloud_stt import cloud_stt_enabled, transcribe_cloud
    from app.services.voice_stt_postprocess import transcript_likely_echo

    vocab = await _get_vocab(session)
    last_ai = _last_assistant(session)
    text = browser_text
    conf = -0.3
    sim = 1.0
    used_server = False

    if audio and cloud_stt_enabled():
        terms = vocab.whisper_prompt_terms() if vocab is not None and not vocab.empty else ""
        stt_prompt = " ".join(p for p in (terms, last_ai[-160:]) if p)
        res = await transcribe_cloud(
            audio, prompt=stt_prompt, subject_name=session.subject_name
        )
        if res and res.get("transcript"):
            server_text = str(res["transcript"])
            if last_ai and transcript_likely_echo(server_text, last_ai):
                return {"drop": True}
            sim = _text_similarity(browser_text, server_text)
            text, conf, used_server = server_text, float(res["confidence"]), True

    hints: list[str] = []
    if vocab is not None and not vocab.empty:
        text, hints = vocab.resolve(text)

    words = len(text.split())
    relevance = vocab.relevance(text) if vocab is not None and not vocab.empty else 1.0
    correction = is_student_correction(text)
    has_overlap_with_last = bool(last_ai) and _text_similarity(text, last_ai[:300]) > 0.25

    # Doubtful: Whisper unsure, or off-chapter and not obviously a follow-up.
    suspect = (
        (used_server and conf < -0.9)
        or (words >= 3 and relevance < 0.15 and not has_overlap_with_last and not correction)
    )
    needs_confirm = (
        used_server
        and conf < -1.0
        and sim < 0.5
        and relevance < 0.34
        and words >= 2
        and not correction
    )
    return {
        "text": text,
        "hints": hints,
        "confidence": conf,
        "suspect": suspect,
        "needs_confirm": needs_confirm,
        "correction": correction,
        "drop": False,
    }


def _retract_last_turn(session: _Session) -> None:
    """The student said we misheard — forget the last Q/A pair so it can't mislead later turns."""
    h = session.history
    if len(h) >= 2 and (h[-1].get("role") or "") == "assistant" and (h[-2].get("role") or "") == "user":
        del h[-2:]
    elif h and (h[-1].get("role") or "") == "assistant":
        h.pop()
    try:
        qs = session.memory.student_questions
        if qs:
            qs.pop()
        session.memory.last_student_question = qs[-1] if qs else ""
        session.memory.last_ai_snippet = ""
        session.memory.current_concept = ""
    except Exception:
        pass
    session.quiz_pending = False
    session.quiz_question = ""
    session.quiz_attempts = 0


async def _speak_line(ws: WebSocket, session: _Session, text: str, stop: asyncio.Event) -> None:
    """Speak a short tutor line (clarification) without touching history."""
    timing = VoicePipelineTiming(turn_id="clarify")
    await _send(ws, {"type": "thinking"})
    await _pipeline_cached_answer(ws, text, stop, timing, tts_voice=session.tts_voice)
    if not stop.is_set():
        await _send(ws, {"type": "done"})
        await _send(ws, {"type": "listening"})


async def _play_session_greeting(ws: WebSocket, session: _Session) -> None:
    """Welcome message with TTS when the student opens AI Voice from Start Learning."""
    from app.services.chat_service import build_session_greeting

    from app.modules.student_learning.topic_progress import resume_snapshot

    resume = None
    if session.student_key and session.chapter_ids and len(session.chapter_ids) == 1:
        resume = await asyncio.to_thread(
            lambda: resume_snapshot(
                student_user_id=session.student_key,
                chapter_ids=session.chapter_ids,
                subject_name=session.subject_name,
                chapter=session.chapter,
                board=session.board,
                class_level=session.class_level,
            )
        )
    text = build_session_greeting(
        student_name=session.student_name,
        subject_name=session.subject_name,
        chapter=session.chapter,
        chapter_names=session.chapter_names,
        resume=resume,
    )
    stop = asyncio.Event()
    timing = VoicePipelineTiming(turn_id="greeting")
    await _send(ws, {"type": "greeting_start", "text": text})
    try:
        await _send(ws, {"type": "speaking"})
        await stream_tts(text, ws, stop, voice=session.tts_voice, timing=timing)
    finally:
        if not stop.is_set():
            await _send(ws, {"type": "done"})
            await _send(ws, {"type": "listening"})
    session.remember("assistant", text)


async def _pipeline_cached_answer(
    ws: WebSocket,
    answer: str,
    stop: asyncio.Event,
    timing: VoicePipelineTiming,
    *,
    tts_voice: str | None = None,
) -> None:
    speaking = False

    async def on_speaking() -> None:
        nonlocal speaking
        if not speaking:
            await _send(ws, {"type": "speaking"})
            speaking = True

    sentence_queue = create_speech_unit_queue()
    tts_task = asyncio.create_task(
        tts_worker(ws, sentence_queue, stop, timing, on_speaking, voice=tts_voice),
        name="voice-tts-worker",
    )

    for word in answer.split():
        if stop.is_set():
            break
        await _send(ws, {"type": "ai_text_token", "token": word + " "})

    buffer = SpeechTokenBuffer()
    buf = answer
    while buf.strip() and not stop.is_set():
        chunks, buf = extract_voice_chunks(buf, chunks_emitted=buffer.chunks_emitted)
        for s in chunks:
            await enqueue_speech_unit(sentence_queue, timing, s, buffer)
        if not chunks:
            break
    if buf.strip() and not stop.is_set():
        await enqueue_speech_unit(sentence_queue, timing, buf.strip(), buffer)

    await sentence_queue.put(_TTS_STOP)
    await tts_task


async def _stream_answer(
    ws: WebSocket,
    question: str,
    session: _Session,
    stop: asyncio.Event,
) -> None:
    from app.services.chat_service import chapter_aware_qa_stream
    from app.services.learner_profile import save_learner_profile
    from app.services.voice_tutor import (
        ReplyIntent,
        TutorState,
        classify_reply_intent,
        classify_understanding_llm,
        evaluate_student_response,
        next_tutor_state,
        pending_question,
        topic_key,
        update_quiz_state,
    )

    turn_id = uuid.uuid4().hex[:8]
    timing = VoicePipelineTiming(turn_id=turn_id)
    logger.info("[voice %s] Turn started state=%s", turn_id, session.tutor_state)

    last_assistant = ""
    for turn in reversed(session.history):
        if (turn.get("role") or "").lower() == "assistant":
            last_assistant = (turn.get("content") or "").strip()
            break

    try:
        current_state = TutorState(session.tutor_state)
    except ValueError:
        current_state = TutorState.LISTENING

    scores = evaluate_student_response(
        question,
        last_assistant=last_assistant,
        tutor_state=current_state,
    )
    reply_intent = classify_reply_intent(question, quiz_pending=session.quiz_pending)

    # Kick off the accurate-but-slower LLM classification in the background —
    # nothing below ever awaits it, so it adds zero time-to-first-token. By
    # the time the full answer is generated and spoken, it's almost always
    # done, so next_tutor_state() near the end of this turn can use it in
    # place of the heuristic `scores` above (see below). If it's still
    # running, the heuristic result already computed is used, unchanged.
    # Only worth an LLM call (and its rate-limit cost) when the heuristic can't tell:
    # short replies, pending quiz answers, or after a check-in question.
    q_words = len(question.split())
    needs_llm_scores = (
        session.quiz_pending
        or current_state == TutorState.CHECKING_UNDERSTANDING
        or (q_words <= 6 and "?" not in question)
    ) and not (scores.is_affirmation or scores.wants_quiz or scores.wants_expansion)
    llm_scores_task = (
        asyncio.create_task(
            classify_understanding_llm(question, last_assistant=last_assistant),
            name="voice-understanding-llm",
        )
        if needs_llm_scores
        else None
    )

    from app.services.voice_chapter_vocab import is_chapter_overview_request
    from app.services.voice_prompts import stt_hint_var

    hint = session.stt_hint
    if is_chapter_overview_request(question):
        hint = (hint + " " if hint else "") + (
            "The student wants the whole chapter explained from start to end: give a short, "
            "ordered walkthrough of the chapter's main events or ideas from the context."
        )
    stt_hint_var.set(hint)

    if session.student_key:
        from app.services.voice_performance import resolve_learner_profile

        await resolve_learner_profile(session)
        if session.learner_profile is not None:
            topic = session.last_topic or question
            session.learner_profile.apply_understanding(topic, scores)
            # ponytail: fire-and-forget save — don't block first token
            asyncio.create_task(
                save_learner_profile(session.learner_profile),
                name="voice-learner-save",
            )

    session.last_topic = question
    understanding_payload = {
        "understanding": scores.understanding,
        "confidence": scores.confidence,
        "confusion": scores.confusion,
        "is_affirmation": scores.is_affirmation,
        "wants_expansion": scores.wants_expansion,
        "wants_quiz": scores.wants_quiz,
    }
    learner_snapshot = (
        session.learner_profile.snapshot().__dict__
        if session.learner_profile
        else None
    )

    if stop.is_set():
        return

    student_hint = scores.to_student_hint(question)
    if student_hint:
        await _send(ws, {"type": "tutor_hint", "hint": student_hint})

    await _send(ws, {"type": "thinking"})

    full_tokens: list[str] = []
    clean_answer_holder: list[str] = []
    speaking = False

    async def on_speaking() -> None:
        nonlocal speaking
        if not speaking:
            await _send(ws, {"type": "speaking"})
            speaking = True

    sentence_queue = create_speech_unit_queue()
    tts_task = asyncio.create_task(
        tts_worker(ws, sentence_queue, stop, timing, on_speaking, voice=session.tts_voice),
        name="voice-tts-worker",
    )

    async def _emit_imgs(imgs: list[dict]) -> None:
        if stop.is_set():
            return
        await _send(ws, {"type": "related_images", "images": imgs})

    async def _emit_lesson(lesson: dict | None, clean_answer: str) -> None:
        if stop.is_set() or not lesson:
            return
        if clean_answer:
            clean_answer_holder.clear()
            clean_answer_holder.append(clean_answer)
        await _send(
            ws,
            {
                "type": "math_lesson",
                "lesson": lesson,
                "clean_answer": clean_answer,
            },
        )

    async def _emit_experiment(experiment: dict | None, clean_answer: str) -> None:
        if stop.is_set() or not experiment:
            return
        if clean_answer:
            clean_answer_holder.clear()
            clean_answer_holder.append(clean_answer)
        await _send(
            ws,
            {
                "type": "science_experiment",
                "experiment": experiment,
                "clean_answer": clean_answer,
            },
        )

    try:
        if session.has_context:
            token_iter = chapter_aware_qa_stream(
                question,
                collection_name=session.collection,
                chapter_ids=session.chapter_ids,
                class_level=session.class_level,
                board=session.board,
                subject_name=session.subject_name,
                chapter=session.chapter,
                chapter_names=session.chapter_names,
                emit_related_images=_emit_imgs,
                emit_math_lesson=_emit_lesson,
                emit_science_experiment=_emit_experiment,
                conversation_history=session.history,
                conversation_memory=session.memory.to_dict(),
                student_name=session.student_name,
                student_key=session.student_key,
                voice_mode=True,
                tutor_state=session.tutor_state,
                understanding_scores=understanding_payload,
                learner_snapshot=learner_snapshot,
                pipeline_timing=timing,
                quiz_pending=session.quiz_pending,
                quiz_question=session.quiz_question,
                quiz_attempts=session.quiz_attempts,
                explained_points=session.explained_points,
            )
        else:
            token_iter = _general_answer_stream(
                question,
                session,
                understanding_scores=understanding_payload,
                learner_snapshot=learner_snapshot,
            )

        await _run_llm_producer(ws, token_iter, sentence_queue, stop, timing, full_tokens)

    except asyncio.CancelledError:
        await clear_speech_queue(sentence_queue)
        raise
    except Exception as exc:
        logger.error("Voice generation error: %s", exc, exc_info=True)
        if not stop.is_set():
            await _send(ws, {"type": "error", "message": VOICE_ANSWER_FAILED})
        return
    finally:
        await sentence_queue.put(_TTS_STOP)
        try:
            await asyncio.wait_for(tts_task, timeout=120.0)
        except asyncio.TimeoutError:
            tts_task.cancel()
            try:
                await tts_task
            except asyncio.CancelledError:
                pass

    if stop.is_set():
        logger.info("[voice %s] Interrupted — %s", turn_id, timing.summary())
        return

    await _emit_stream_metrics(ws, timing, "turn_end")
    await _send(ws, {"type": "done"})
    logger.info("[voice %s] Timing %s", turn_id, timing.summary())

    full_answer = clean_answer_holder[0] if clean_answer_holder else "".join(full_tokens)
    from app.services.conversation_context import resolve_conversation_context
    from app.services.conversation_memory import remember_turn

    turn_conv = resolve_conversation_context(
        question,
        conversation_history=session.history,
        chapter=session.chapter,
        memory=session.memory,
    )
    # Only clean turns become history: a doubtful transcript or an empty/failed reply
    # must never steer later answers.
    commit_turn = bool(full_answer.strip()) and not session.turn_suspect
    if not commit_turn:
        logger.info("[voice %s] Turn not committed to history (suspect=%s)", turn_id, session.turn_suspect)
    if commit_turn:
        session.history, session.memory = remember_turn(
            session.history,
            session.memory,
            user_query=question,
            assistant_response=full_answer,
            resolved_topic=turn_conv.resolved_topic,
            followup_type=turn_conv.followup_type,
            chapter=session.chapter,
        )
    if session.student_key and session.student_key.isdigit():
        from app.services.learning_intelligence.clients.lia_client import emit_voice_turn

        emit_voice_turn(
            student_user_id=int(session.student_key),
            is_user=True,
            text=question,
            subject_name=session.subject_name,
            chapter=session.chapter,
            understanding_scores=understanding_payload,
        )
        emit_voice_turn(
            student_user_id=int(session.student_key),
            is_user=False,
            text=full_answer[:300],
            subject_name=session.subject_name,
            chapter=session.chapter,
            understanding_scores=understanding_payload,
        )
    # By now the answer has been fully generated and spoken, so the
    # background LLM classification (started at the top of this turn) has
    # almost always finished — prefer it over the heuristic when it has.
    # Never awaited: if it's still running, fall back to the heuristic
    # `scores` already computed, so this line never adds latency.
    final_scores = scores
    if llm_scores_task is not None and llm_scores_task.done():
        try:
            final_scores = llm_scores_task.result() or scores
        except Exception as exc:
            logger.debug("Understanding LLM task failed: %s", exc)

    session.tutor_state = next_tutor_state(
        current=current_state,
        scores=final_scores,
        assistant_reply=full_answer,
    ).value
    await _send(ws, {"type": "tutor_state", "state": session.tutor_state})

    # Rules 4 & 6: track whether this turn's quiz question got resolved
    # (correct answer or forced reveal) so it's never silently dropped.
    if commit_turn:
        was_pending = session.quiz_pending
        session.quiz_pending, session.quiz_attempts = update_quiz_state(
            quiz_pending=was_pending,
            quiz_attempts=session.quiz_attempts,
            reply_intent=reply_intent,
            assistant_reply=full_answer,
        )
        if session.quiz_pending and not was_pending:
            session.quiz_question = pending_question(full_answer)
        elif not session.quiz_pending:
            session.quiz_question = ""

    # Rule 5: remember what's been taught this session so we don't repeat
    # the same explanation verbatim later.
    if reply_intent == ReplyIntent.NEW_QUESTION and commit_turn:
        key = topic_key(question)
        if key and key not in session.explained_points:
            session.explained_points = (session.explained_points + [key])[-20:]


@ws_router.websocket("/ws/voice")
async def voice_ws(
    websocket: WebSocket,
    token: str = Query(default=""),
):
    global _anon_sessions

    session = _Session()
    stop = asyncio.Event()
    gen_task: asyncio.Task | None = None

    from app.modules.auth.single_session import WS_CLOSE_SESSION_REPLACED, payload_session_replaced

    token_payload: dict | None = None
    if token:
        try:
            from app.core.security import decode_token
            payload = decode_token(token)
            session.student_key = str(payload.get("sub") or "")
            token_payload = payload
        except Exception as exc:
            logger.warning("Voice WS token rejected, falling back to guest: %s", exc)

    # A student who has since signed in on another device must not keep a voice session open here.
    # Accept first so the browser gets a clean close code instead of a failed handshake.
    if token_payload is not None and await asyncio.to_thread(payload_session_replaced, token_payload):
        await websocket.accept()
        await websocket.close(code=WS_CLOSE_SESSION_REPLACED)
        return

    is_anonymous = not session.student_key
    anon_slot_taken = False
    if is_anonymous:
        if _anon_sessions >= VOICE_ANON_MAX_CONCURRENT:
            logger.warning(
                "Voice WS guest session cap reached (%d) — rejecting connection",
                VOICE_ANON_MAX_CONCURRENT,
            )
            await websocket.close(code=1013)  # 1013 = try again later
            return
        _anon_sessions += 1
        anon_slot_taken = True

    await websocket.accept()
    logger.info("Voice WS connected (guest=%s)", is_anonymous)

    async def _cancel_gen() -> None:
        nonlocal gen_task
        if gen_task and not gen_task.done():
            stop.set()
            try:
                await asyncio.wait_for(asyncio.shield(gen_task), timeout=VOICE_INTERRUPT_CANCEL_SEC)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                gen_task.cancel()
                try:
                    await gen_task
                except (asyncio.CancelledError, Exception):
                    pass
        stop.clear()
        gen_task = None

    try:
        while True:
            try:
                raw = await asyncio.wait_for(websocket.receive_text(), timeout=120)
            except asyncio.TimeoutError:
                await _send(websocket, {"type": "ping"})
                continue

            try:
                msg = json.loads(raw)
            except json.JSONDecodeError:
                continue

            mtype = msg.get("type", "")

            if mtype == "session_start":
                session.configure(msg)
                await _send(websocket, {"type": "session_ready", "stt_mode": session.stt_mode})
                if session.stt_mode == "volume_only":
                    logger.info("Voice WS session_start stt_mode=volume_only (no browser SpeechRecognition)")
                from app.services.voice_performance import (
                    schedule_learner_profile_load,
                    schedule_session_prewarm,
                )

                schedule_session_prewarm(session)
                schedule_learner_profile_load(session)
                _schedule_vocab_load(session)
                if msg.get("greet"):
                    asyncio.create_task(
                        _play_session_greeting(websocket, session),
                        name="voice-greeting",
                    )
                else:
                    await _send(websocket, {"type": "listening"})

            elif mtype == "question":
                # Signed in on another device since this call started: end it instead of answering.
                if token_payload is not None and await asyncio.to_thread(payload_session_replaced, token_payload):
                    await websocket.close(code=WS_CLOSE_SESSION_REPLACED)
                    break
                text = postprocess_voice_transcript(
                    (msg.get("text") or "").strip(),
                    subject_name=session.subject_name,
                )
                if not text or len(text) < 2:
                    continue
                audio_b64 = str(msg.get("utterance_audio_b64") or "").strip()
                if len(audio_b64) > _MAX_AUDIO_B64_LEN:
                    logger.warning(
                        "Voice WS utterance audio exceeds cap (%d chars) — dropping",
                        len(audio_b64),
                    )
                    audio_b64 = ""
                audio_bytes: bytes | None = None
                if audio_b64:
                    try:
                        audio_bytes = base64.b64decode(audio_b64)
                    except Exception:
                        audio_bytes = None
                if audio_bytes and session.voice_session_id:
                    try:
                        from app.services.voice_session_profile import (
                            bootstrap_session_voice,
                            evaluate_session_user_audio,
                        )

                        # Verify against the session voiceprint (once it has enough
                        # samples) before trusting this audio as real student speech —
                        # catches tutor-echo that slipped past text-similarity matching.
                        # No-ops (accept=True) until the profile has ~1.2s of speech.
                        speaker_check = evaluate_session_user_audio(
                            session.voice_session_id, audio_bytes
                        )
                        if not speaker_check.get("accept", True):
                            from app.services import voice_protection_metrics as metrics

                            metrics.incr("speaker_rejections")
                            metrics.log_event(
                                "SPEAKER_REJECTED",
                                reason=speaker_check.get("reason"),
                                similarity=speaker_check.get("speaker_similarity"),
                                source="turn",
                            )
                            logger.debug(
                                "Turn audio rejected by session speaker check: %s",
                                speaker_check.get("reason"),
                            )
                            await _send(websocket, {"type": "listening"})
                            continue
                        # Barge/interrupt audio overlaps tutor TTS playback and
                        # carries a much higher risk of being speaker leakage —
                        # never let it train the voiceprint.
                        if not bool(msg.get("is_barge")):
                            bootstrap_session_voice(session.voice_session_id, audio_bytes)
                    except Exception as exc:
                        logger.debug("Session voice bootstrap skipped: %s", exc)

                await _cancel_gen()
                stop.clear()

                # "Did you say ...?" follow-up: yes -> answer the held transcript; anything else -> new turn.
                if session.pending_confirm:
                    from app.services.voice_tutor import _AFFIRM

                    held, session.pending_confirm = session.pending_confirm, ""
                    if _AFFIRM.match(text.strip()):
                        text = held

                refined = await _refine_transcript(session, text, audio_bytes)
                if refined.get("drop"):
                    await _send(websocket, {"type": "listening"})
                    continue
                text = refined["text"]
                session.turn_suspect = bool(refined["suspect"])
                hints = list(refined["hints"])
                if refined["correction"]:
                    _retract_last_turn(session)
                    hints.append("The student is correcting what you misheard; answer what they meant")
                if hints:
                    session.stt_hint = "Possible mishears this turn: " + "; ".join(hints) + "."
                else:
                    session.stt_hint = ""

                if refined["needs_confirm"]:
                    session.pending_confirm = text
                    session.turn_suspect = True
                    gen_task = asyncio.create_task(
                        _speak_line(
                            websocket,
                            session,
                            f"Sorry, I may have misheard. Did you say, {text.rstrip('?.! ')}?",
                            stop,
                        ),
                        name="voice-confirm",
                    )
                    continue

                gen_task = asyncio.create_task(
                    _stream_answer(websocket, text, session, stop),
                    name="voice-gen",
                )

            elif mtype == "set_voice":
                picked = voice_for_gender(msg.get("voice_gender"), msg.get("tts_voice"))
                if picked is not None:
                    session.tts_voice = picked

            elif mtype == "interrupt":
                stop.set()
                from app.services.voice_conversation import emit_interrupt_listening

                session.tutor_state = "LISTENING"
                await emit_interrupt_listening(_send, websocket)
                await _cancel_gen()

            elif mtype == "stop":
                await _cancel_gen()
                break

            elif mtype == "session_end":
                if session.voice_session_id:
                    from app.services.voice_session_profile import clear_session_voice

                    clear_session_voice(session.voice_session_id)
                    session.voice_session_id = ""
                await _cancel_gen()
                break

            elif mtype == "ping":
                await _send(websocket, {"type": "pong"})

    except WebSocketDisconnect:
        logger.info("Voice WS disconnected")
    except Exception as exc:
        logger.error("Voice WS fatal error: %s", exc, exc_info=True)
        try:
            await _send(websocket, {"type": "error", "message": VOICE_SERVER_ERROR})
        except Exception:
            pass
    finally:
        await _cancel_gen()
        if session.voice_session_id:
            from app.services.voice_session_profile import clear_session_voice

            clear_session_voice(session.voice_session_id)
        if anon_slot_taken:
            _anon_sessions -= 1
        logger.info("Voice WS session ended")
