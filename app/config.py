import os
from contextvars import ContextVar

from dotenv import load_dotenv

# Get the project root directory (parent of 'app' directory)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))
# NOTE: This backend used to rely on a local GGUF model via llama.cpp.
# We now use Mistral via the Mistral API for chat/RAG.
# Keep MODEL_PATH for backwards-compatibility / optional local fallback.
MODEL_PATH = os.environ.get("LLAMA_MODEL_PATH", os.path.join(PROJECT_ROOT, "models", "mistral.gguf"))

# OpenAI-compatible LLM (default = Mistral). LLM_* wins; MISTRAL_* is the legacy alias.
def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        val = os.environ.get(name)
        if val is not None and val.strip() != "":
            return val.strip()
    return default


# Provider presets (all OpenAI-compatible, all have a free tier). Switch with LLM_PROVIDER.
_PROVIDERS: dict[str, dict[str, str]] = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": os.environ.get("GROQ_MODEL", "qwen/qwen3.8-27b"),
        "fast_model": os.environ.get("GROQ_FAST_MODEL", "qwen/qwen3.8-27b"),
    },
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "key_env": "MISTRAL_API_KEY",
        "model": _env_first("MISTRAL_MODEL", default="mistral-small-latest"),
        "fast_model": _env_first("MISTRAL_MODEL", default="mistral-small-latest"),
    },
    # NVIDIA NIM hosted endpoint (OpenAI-compatible). Nemotron 3 Ultra is 550B total / 55B active.
    "nvidia": {
        "base_url": "https://integrate.api.nvidia.com/v1",
        "key_env": "NVIDIA_API_KEY",
        "model": os.environ.get("NVIDIA_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
        "fast_model": os.environ.get("NVIDIA_FAST_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
    },
    # OpenRouter (OpenAI-compatible) hosts Nemotron 3 Ultra too. Used when the key is an OpenRouter key.
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "model": os.environ.get("OPENROUTER_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
        "fast_model": os.environ.get("OPENROUTER_FAST_MODEL", "nvidia/nemotron-3-ultra-550b-a55b"),
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        "key_env": "GEMINI_API_KEY",
        "model": os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
        "fast_model": os.environ.get("GEMINI_MODEL", "gemini-2.0-flash"),
    },
}


# Per-request answer mode, set by app.services.answer_policy around one answer:
#   "fast"   — greetings, short facts: no thinking, first word fast (the old default)
#   "reason" — maths and why/how questions: the model works it out before writing
#   "hard"   — proofs and unsolved multi-step problems: reasoning + the stronger provider first
ANSWER_MODE: ContextVar[str] = ContextVar("answer_mode", default="fast")


def _thinking_on() -> bool:
    return ANSWER_MODE.get() in ("reason", "hard")


def model_extra_params(model: str) -> dict[str, str]:
    """Reasoning models: off for quick turns (fast first word), on for maths / why-how turns."""
    m = (model or "").lower()
    if "qwen3" in m:
        if _thinking_on():
            # "hidden": Groq drops the thinking from the reply instead of streaming <think> text.
            return {
                "reasoning_effort": os.environ.get("LLM_QWEN_REASONING_ON", "default"),
                "reasoning_format": "hidden",
            }
        return {"reasoning_effort": os.environ.get("LLM_QWEN_REASONING", "none")}
    if "gpt-oss" in m:
        if _thinking_on():
            return {"reasoning_effort": os.environ.get("LLM_GPT_OSS_REASONING_ON", "medium")}
        return {"reasoning_effort": os.environ.get("LLM_GPT_OSS_REASONING", "low")}
    return {}


def model_chat_template_params(model: str) -> dict:
    """Nemotron 3 thinks by default on NIM; reasoning tokens delay the first spoken word.

    Off unless LLM_NEMOTRON_THINKING=1. Sent as chat_template_kwargs, not reasoning_effort.
    """
    m = (model or "").lower()
    if "nemotron" in m:
        on = _thinking_on() or os.environ.get("LLM_NEMOTRON_THINKING", "0").strip().lower() in ("1", "true", "yes")
        return {"chat_template_kwargs": {"enable_thinking": on}}
    return {}


def provider_keys(name: str) -> list[str]:
    """Every API key configured for a provider, in priority order, de-duplicated.

    Sources: ``<KEY_ENV>`` (e.g. GROQ_API_KEY), ``<KEY_ENV>S`` (comma/space/newline
    separated list, e.g. GROQ_API_KEYS=k1,k2,k3) and ``<KEY_ENV>_1`` … ``_20``.
    """
    p = _PROVIDERS.get(name)
    if not p:
        return []
    raw: list[str] = []
    for base in (p["key_env"], *(["NVIDIA_NEMOTRON_API_KEY"] if name == "nvidia" else [])):  # second: the name in our .env
        raw.append(os.environ.get(base, ""))
        raw += os.environ.get(f"{base}S", "").replace("\n", ",").replace(" ", ",").split(",")
        raw += [os.environ.get(f"{base}_{i}", "") for i in range(1, 21)]
    out: list[str] = []
    for k in raw:
        k = k.strip().strip('"').strip("'")
        if k and k not in out:
            out.append(k)
    return out


def _provider_key(name: str) -> str | None:
    keys = provider_keys(name)
    return keys[0] if keys else None


def _pick_provider() -> str:
    explicit = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if explicit in _PROVIDERS and _provider_key(explicit):
        return explicit
    if explicit in _PROVIDERS:  # chosen provider has no key yet -> use one that does
        return next((n for n in ("mistral", "groq", "gemini", "nvidia") if _provider_key(n)), explicit)
    # Auto: prefer Groq when a key exists, otherwise legacy Mistral behaviour.
    return "groq" if _provider_key("groq") else "mistral"


LLM_PROVIDER = _pick_provider()
_prov = _PROVIDERS[LLM_PROVIDER]
LLM_FALLBACK_PROVIDER = (os.environ.get("LLM_SECONDARY_PROVIDER") or os.environ.get("LLM_FALLBACK_PROVIDER") or "").strip().lower()
if LLM_FALLBACK_PROVIDER not in _PROVIDERS or LLM_FALLBACK_PROVIDER == LLM_PROVIDER or not _provider_key(LLM_FALLBACK_PROVIDER):
    # Auto fallback: first other provider that has a key configured.
    LLM_FALLBACK_PROVIDER = next(
        (n for n in ("mistral", "groq", "gemini", "nvidia") if n != LLM_PROVIDER and _provider_key(n)), ""
    )

LLM_BASE_URL = _env_first("LLM_BASE_URL", default=_prov["base_url"]).rstrip("/")
LLM_API_KEY = _env_first("LLM_API_KEY") or _provider_key(LLM_PROVIDER)
LLM_MODEL = _env_first("LLM_MODEL", default=_prov["model"])
LLM_TEMPERATURE = float(_env_first("LLM_TEMPERATURE", "MISTRAL_TEMPERATURE", default="0.3"))
LLM_MAX_TOKENS = int(_env_first("LLM_MAX_TOKENS", "MISTRAL_MAX_TOKENS", default="1024"))
# Mathematics chat needs prose + ```math-lesson``` JSON — 1024 often truncates mid-fence.
MATH_CHAT_MAX_TOKENS = int(os.environ.get("MATH_CHAT_MAX_TOKENS", "2048"))
# Ask AI Tutor: small/medium replies only (text + voice share this budget).
ASSISTANT_MAX_TOKENS = int(os.environ.get("ASSISTANT_MAX_TOKENS", "512"))
ASSISTANT_RAG_CHUNKS = int(os.environ.get("ASSISTANT_RAG_CHUNKS", "6"))
ASSISTANT_RAG_CHUNK_CHARS = int(os.environ.get("ASSISTANT_RAG_CHUNK_CHARS", "1200"))
# Pass-2 math/science panel JSON runs after the answer and holds back the stream's
# `done` event; the panel is optional, so give up early rather than wait 90 s.
INTERACTIVE_PASS2_TIMEOUT_SEC = float(os.environ.get("INTERACTIVE_PASS2_TIMEOUT_SEC", "25"))

# Optional per-feature model overrides (empty → LLM_MODEL).
LLM_CHAT_MODEL = _env_first("LLM_CHAT_MODEL")
LLM_VOICE_MODEL = _env_first("LLM_VOICE_MODEL")
LLM_LESSON_MODEL = _env_first("LLM_LESSON_MODEL")
LLM_ASSISTANT_MODEL = _env_first("LLM_ASSISTANT_MODEL")
# Vision must NOT fall back to a text-only chat model (e.g. ministral-8b) — that
# silently "can't read" clear homework photos. Default is Pixtral (Mistral vision).
LLM_VISION_MODEL = _env_first(
    "LLM_VISION_MODEL",
    "IMAGE_VISION_MODEL",
    default="pixtral-12b-2409",
)

# Optional per-feature API key / base URL (empty → LLM_API_KEY / LLM_BASE_URL).
LLM_CHAT_API_KEY = _env_first("LLM_CHAT_API_KEY") or None
LLM_VOICE_API_KEY = _env_first("LLM_VOICE_API_KEY") or None
LLM_LESSON_API_KEY = _env_first("LLM_LESSON_API_KEY") or None
LLM_ASSISTANT_API_KEY = _env_first("LLM_ASSISTANT_API_KEY") or None
LLM_VISION_API_KEY = _env_first("LLM_VISION_API_KEY") or None

LLM_CHAT_BASE_URL = _env_first("LLM_CHAT_BASE_URL")
LLM_VOICE_BASE_URL = _env_first("LLM_VOICE_BASE_URL")
LLM_LESSON_BASE_URL = _env_first("LLM_LESSON_BASE_URL")
LLM_ASSISTANT_BASE_URL = _env_first("LLM_ASSISTANT_BASE_URL")
LLM_VISION_BASE_URL = _env_first("LLM_VISION_BASE_URL")

_LLM_FEATURE_MODELS = {
    "chat": LLM_CHAT_MODEL,
    "voice": LLM_VOICE_MODEL,
    "lesson": LLM_LESSON_MODEL,
    "assistant": LLM_ASSISTANT_MODEL,
    "vision": LLM_VISION_MODEL,
}
_LLM_FEATURE_KEYS = {
    "chat": LLM_CHAT_API_KEY,
    "voice": LLM_VOICE_API_KEY,
    "lesson": LLM_LESSON_API_KEY,
    "assistant": LLM_ASSISTANT_API_KEY,
    "vision": LLM_VISION_API_KEY,
}
_LLM_FEATURE_BASE_URLS = {
    "chat": LLM_CHAT_BASE_URL,
    "voice": LLM_VOICE_BASE_URL,
    "lesson": LLM_LESSON_BASE_URL,
    "assistant": LLM_ASSISTANT_BASE_URL,
    "vision": LLM_VISION_BASE_URL,
}


# Features that are tiny background classifiers — they get the provider's fast model.
_SIDE_CARS = ("voice_affect", "image_select", "voice_understanding")


def _feature_provider(feature: str) -> str | None:
    """Provider name for a feature: LLM_<FEATURE>_PROVIDER = primary|secondary|groq|mistral|gemini.

    Defaults: lesson -> secondary (if configured); side-car classifiers -> primary (fast model).
    Returns None to use the global primary provider.
    """
    raw = os.environ.get(f"LLM_{feature.upper()}_PROVIDER", "").strip().lower()
    if feature == "chat_indic":  # see chat_brain.INDIC
        return "nvidia"
    if not raw and feature == "chat_chapter":
        raw = "nvidia"  # sends a whole chapter: Groq's free limit refuses a request that size
    if not raw:
        raw = "secondary" if feature == "lesson" else ""
    if raw == "secondary":
        raw = LLM_FALLBACK_PROVIDER
    elif raw == "primary":
        raw = ""
    if raw in _PROVIDERS and _provider_key(raw):
        return raw
    return None


def _provider_for(feature: str) -> str:
    return _feature_provider(feature) or LLM_PROVIDER


def llm_fallback_for(feature: str = "chat") -> dict[str, str] | None:
    """The *other* provider for a feature, used when its own provider 429s or stalls."""
    if feature == "vision":  # when Groq's 100 photos a day for each key are used up
        keys = provider_keys("nvidia") if _feature_provider("vision") == "groq" else []
        model = os.environ.get("NVIDIA_VISION_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
        return {"name": "nvidia", "base_url": _PROVIDERS["nvidia"]["base_url"], "key": keys[0], "keys": keys, "model": model} if keys else None
    if feature == "chat_chapter":  # the same model, free, on OpenRouter; Groq is too small for a whole chapter
        p, keys = _PROVIDERS["openrouter"], provider_keys("openrouter")
        free = p["model"].removesuffix(":free") + ":free"
        return {"name": "openrouter", "base_url": p["base_url"], "key": keys[0], "keys": keys, "model": free} if keys else None
    if feature.startswith("chat_indic"):  # chat_brain has its own next supply; the usual one writes poor Telugu
        return None
    used = _provider_for(feature)
    other = LLM_FALLBACK_PROVIDER if used == LLM_PROVIDER else LLM_PROVIDER
    if not other or other == used or not _provider_key(other):
        return None
    p = _PROVIDERS[other]
    return {
        "name": other,
        "base_url": p["base_url"],
        "key": _provider_key(other) or "",
        "keys": provider_keys(other),
        "model": p["fast_model"] if feature in _SIDE_CARS else p["model"],
    }


def llm_spare_model_for(feature: str = "chat") -> str:
    """A second free model on the same Groq keys, for when the main one is out of requests for the
    day. "" = none. LLM_SPARE_MODEL= (empty) switches it off."""
    if feature == "vision":  # the spare model cannot see pictures
        return ""
    if _provider_for(feature) != "groq" or llm_model_for(feature) != _PROVIDERS["groq"]["model"]:
        return ""
    return os.environ.get("LLM_SPARE_MODEL", "openai/gpt-oss-120b").strip()


def llm_key_pool_for(feature: str = "chat") -> list[str]:
    """All keys usable for a feature's own provider (primary key first)."""
    first = llm_api_key_for(feature)
    if not first:
        return []
    if _LLM_FEATURE_KEYS.get(feature) or (feature == "vision" and not _feature_provider("vision")):
        return [first]  # explicit per-feature key / vision stays single
    prov = _provider_for(feature)
    return [first] + [k for k in provider_keys(prov) if k != first]


def llm_model_for(feature: str = "chat") -> str:
    """Resolve model for a feature (explicit LLM_<F>_MODEL > provider preset)."""
    if feature == "vision" and _feature_provider("vision") == "groq":
        # LLM_VISION_PROVIDER=groq: its fast model reads photos. Mistral began asking for payment (402) on 2027-01-01.
        return _PROVIDERS["groq"]["fast_model"]
    override = _LLM_FEATURE_MODELS.get(feature) or ""
    if override:
        return override
    if feature == "vision":
        return LLM_VISION_MODEL or "pixtral-12b-2409"
    if feature == "chat_indic":
        return os.environ.get("NVIDIA_INDIC_MODEL", "qwen/qwen4-35b-a3b")
    if feature == "chat_indic_small" and _provider_for(feature) == "groq":
        return "openai/gpt-oss-120b"  # its daily limit is separate from the one chat_small uses
    prov = _provider_for(feature)
    if feature == "lesson_clarity" and prov == "groq":
        # Writes and proof-reads saved lesson wording. It found 4 of 4 planted errors where the chat
        # model found 1-2 (2026-12-29), and its quota is separate from the one students' chats use.
        return os.environ.get("LLM_LESSON_CLARITY_MODEL", "openai/gpt-oss-120b")
    if feature == "voice_front" and prov == "groq":
        # One extra request per spoken turn. Groq's free limit (100 a day per account, counted for
        # each model) must go to the answers, so this uses another model. Its smaller sibling (20b) got 13 of 101 lines wrong.
        return os.environ.get("LLM_VOICE_FRONT_MODEL", "openai/gpt-oss-120b")
    if feature in _SIDE_CARS:
        return _PROVIDERS[prov]["fast_model"]
    if prov != LLM_PROVIDER:
        return _PROVIDERS[prov]["model"]
    return LLM_MODEL


def llm_api_key_for(feature: str = "chat") -> str | None:
    """Resolve API key for a feature."""
    if _LLM_FEATURE_KEYS.get(feature):
        return _LLM_FEATURE_KEYS[feature]
    if feature == "vision":
        return _provider_key(_feature_provider("vision") or "mistral") or LLM_API_KEY
    prov = _provider_for(feature)
    return (_provider_key(prov) if prov != LLM_PROVIDER else None) or LLM_API_KEY


def llm_base_url_for(feature: str = "chat") -> str:
    """Resolve base URL for a feature."""
    override = (_LLM_FEATURE_BASE_URLS.get(feature) or "").rstrip("/")
    if override:
        return override
    if feature == "vision":
        return _PROVIDERS[_feature_provider("vision") or "mistral"]["base_url"]  # Pixtral lives on Mistral
    prov = _provider_for(feature)
    return _PROVIDERS[prov]["base_url"] if prov != LLM_PROVIDER else LLM_BASE_URL


# Back-compat aliases — same resolved values so existing imports keep working.
MISTRAL_API_KEY = LLM_API_KEY
MISTRAL_MODEL = LLM_MODEL
MISTRAL_TEMPERATURE = LLM_TEMPERATURE
MISTRAL_MAX_TOKENS = LLM_MAX_TOKENS

# Edge TTS prosody — slightly slow for classroom clarity; heuristics layer expression on top.
VOICE_TTS_RATE = os.environ.get("VOICE_TTS_RATE", "-3%")
VOICE_TTS_PITCH = os.environ.get("VOICE_TTS_PITCH", "+1Hz")
VOICE_TTS_VOLUME = os.environ.get("VOICE_TTS_VOLUME", "+0%")

# Premium TTS provider — ElevenLabs when a key is configured, edge-tts (free,
# no SLA) otherwise. Set VOICE_TTS_PROVIDER=edge to force the free voice even
# with a key present.
ELEVENLABS_API_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
ELEVENLABS_MODEL_ID = os.environ.get("ELEVENLABS_MODEL_ID", "eleven_turbo_v2_5")
ELEVENLABS_VOICE_ID_FEMALE = os.environ.get("ELEVENLABS_VOICE_ID_FEMALE", "21m00Tcm4TlvDq8ikWAM")
ELEVENLABS_VOICE_ID_MALE = os.environ.get("ELEVENLABS_VOICE_ID_MALE", "pNInz6obpgDQGcFmaJgB")
VOICE_TTS_PROVIDER = os.environ.get(
    "VOICE_TTS_PROVIDER", "elevenlabs" if ELEVENLABS_API_KEY else "edge"
).strip().lower()

# Voice pipeline tuning (config-driven; override via env)
VOICE_TTS_PREFETCH = os.environ.get("VOICE_TTS_PREFETCH", "true").lower() in ("1", "true", "yes")
VOICE_TTS_WORKERS = int(os.environ.get("VOICE_TTS_WORKERS", "1"))  # prefetch is separate
VOICE_IDLE_FLUSH_SEC = float(os.environ.get("VOICE_IDLE_FLUSH_SEC", "0.12"))
VOICE_IDLE_FLUSH_STEADY_SEC = float(os.environ.get("VOICE_IDLE_FLUSH_STEADY_SEC", "0.22"))
# First speech unit: a full short sentence (not 3-word fragments — those reset pitch).
# Steady units: ~1–2 sentences so Edge-TTS can apply its own contour inside one Communicate().
VOICE_SPEECH_FIRST_WORDS = int(os.environ.get("VOICE_SPEECH_FIRST_WORDS", "8"))
VOICE_SPEECH_FIRST_CHARS = int(os.environ.get("VOICE_SPEECH_FIRST_CHARS", "42"))
VOICE_SPEECH_STEADY_WORDS = int(os.environ.get("VOICE_SPEECH_STEADY_WORDS", "16"))
VOICE_SPEECH_STEADY_CHARS = int(os.environ.get("VOICE_SPEECH_STEADY_CHARS", "72"))
VOICE_SPEECH_MAX_WORDS = int(os.environ.get("VOICE_SPEECH_MAX_WORDS", "28"))
VOICE_INTERRUPT_CANCEL_SEC = float(os.environ.get("VOICE_INTERRUPT_CANCEL_SEC", "0.45"))
# Max speech units waiting for TTS; 0 = unbounded (not recommended for production)
VOICE_SPEECH_QUEUE_MAXSIZE = int(os.environ.get("VOICE_SPEECH_QUEUE_MAXSIZE", "6"))

# Hard cap on any single uploaded/decoded voice audio clip (utterance, enrollment,
# barge-check) — a few minutes of real speech at typical webm/opus bitrates fits
# well under this; anything larger is abuse, not a legitimate student clip.
VOICE_MAX_AUDIO_BYTES = int(os.environ.get("VOICE_MAX_AUDIO_BYTES", str(5 * 1024 * 1024)))
# Cap on concurrent unauthenticated /ws/voice sessions server-wide (per worker) —
# guest voice access is intentionally allowed (mirrors the unauthenticated REST
# fallback), but each turn calls paid LLM/TTS APIs, so it must not be unbounded.
VOICE_ANON_MAX_CONCURRENT = int(os.environ.get("VOICE_ANON_MAX_CONCURRENT", "20"))

# Server-side Whisper STT (optional — requires faster-whisper)
VOICE_WHISPER_ENABLED = os.environ.get("VOICE_WHISPER_ENABLED", "true").lower() in (
    "1",
    "true",
    "yes",
)
# distil-small.en: ~5x faster than small.en on CPU at similar accuracy, far better than tiny/base.
# base.en: ~0.5 s/turn and correct on the en-IN test set. distil-small.en/small.en were ~3x slower
# for no accuracy gain there — the encoder always runs a padded 30 s window and dominates CPU cost.
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "base.en")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "cpu")
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")
WHISPER_CPU_THREADS = int(os.environ.get("WHISPER_CPU_THREADS", "2"))
# Concurrent transcriptions; beyond this requests queue instead of thrashing the CPU.
WHISPER_MAX_CONCURRENCY = int(os.environ.get("WHISPER_MAX_CONCURRENCY", "2"))

# ---------------------------------------------------------------------------
# Voice protection (barge-in / false-interrupt hardening)
# Keep Browser STT + Edge TTS + WS; these gates only filter interrupts.
# ---------------------------------------------------------------------------
def _env_bool(name: str, default: str = "true") -> bool:
    return os.environ.get(name, default).lower() in ("1", "true", "yes")


VOICE_PROTECTION_ENABLED = _env_bool("VOICE_PROTECTION_ENABLED", "true")
VAD_ENABLED = _env_bool("VAD_ENABLED", "true")
VAD_THRESHOLD = float(os.environ.get("VAD_THRESHOLD", "0.75"))
MIN_SPEECH_MS = int(os.environ.get("MIN_SPEECH_MS", "300"))
POST_PLAYBACK_STT_DELAY_MS = int(os.environ.get("POST_PLAYBACK_STT_DELAY_MS", "1200"))
ECHO_SIMILARITY_THRESHOLD = float(os.environ.get("ECHO_SIMILARITY_THRESHOLD", "0.7"))
SPEAKER_VERIFICATION_ENABLED = _env_bool("SPEAKER_VERIFICATION_ENABLED", "true")
SPEAKER_SIMILARITY_THRESHOLD = float(os.environ.get("SPEAKER_SIMILARITY_THRESHOLD", "0.7"))
NOISE_SUPPRESSION_ENABLED = _env_bool("NOISE_SUPPRESSION_ENABLED", "true")
NOISE_SUPPRESSION_PROVIDER = os.environ.get("NOISE_SUPPRESSION_PROVIDER", "rnnoise").strip().lower()
WAKE_WORD_ENABLED = _env_bool("WAKE_WORD_ENABLED", "false")
WAKE_WORDS = [
    w.strip().lower()
    for w in os.environ.get("WAKE_WORDS", "hey tutor,teacher").split(",")
    if w.strip()
]

# Confidence-based barge-in (weights must sum ~1.0)
INTERRUPT_SCORE_THRESHOLD = float(os.environ.get("INTERRUPT_SCORE_THRESHOLD", "0.55"))
INTERRUPT_WEIGHT_VAD = float(os.environ.get("INTERRUPT_WEIGHT_VAD", "0.4"))
INTERRUPT_WEIGHT_SPEAKER = float(os.environ.get("INTERRUPT_WEIGHT_SPEAKER", "0.4"))
INTERRUPT_WEIGHT_INTENT = float(os.environ.get("INTERRUPT_WEIGHT_INTENT", "0.2"))

# Session-scoped voice profile (bootstrap from first question, auto-delete on session end)
VOICE_SESSION_PROFILE = _env_bool("VOICE_SESSION_PROFILE", "true")
VOICE_SESSION_PROFILE_MIN_MS = int(os.environ.get("VOICE_SESSION_PROFILE_MIN_MS", "1200"))
VOICE_SESSION_TTL_SEC = int(os.environ.get("VOICE_SESSION_TTL_SEC", "14400"))
VOICE_SESSION_REDIS = _env_bool("VOICE_SESSION_REDIS", "true")
# Rate/pitch heuristics for Edge Communicate (not inline SSML — name is historical).
VOICE_SSML_PROSODY = _env_bool("VOICE_SSML_PROSODY", "true")

# TTS continuity
VOICE_TTS_PREFETCH_DEPTH = int(os.environ.get("VOICE_TTS_PREFETCH_DEPTH", "2"))
VOICE_TTS_LOOKAHEAD_CHARS = int(os.environ.get("VOICE_TTS_LOOKAHEAD_CHARS", "24"))
VOICE_DEBUG_LOGGING = _env_bool("VOICE_DEBUG_LOGGING", "false")
VOICE_PROTECTION_PRELOAD = _env_bool("VOICE_PROTECTION_PRELOAD", "true")

CHROMA_PATH = "chroma_db"
UPLOADS_DIR = os.path.join(PROJECT_ROOT, "uploads")

# RAG chunking: ~512-token targets with ~10% overlap (tiktoken cl100k_base).
CHUNK_SIZE_TOKENS = int(os.environ.get("CHUNK_SIZE_TOKENS", "512"))
CHUNK_OVERLAP_TOKENS = int(os.environ.get("CHUNK_OVERLAP_TOKENS", "51"))

# Top-k chunks sent to the LLM (typical practice: 3–5).
RETRIEVAL_K = int(os.environ.get("RETRIEVAL_K", "5"))

# Voice mode: keep k small for narrow questions; heading-aware / broad
# retrieval expands coverage without raising this for every turn.
VOICE_RETRIEVAL_K = int(os.environ.get("VOICE_RETRIEVAL_K", "3"))
VOICE_CONTEXT_CHAR_BUDGET = int(os.environ.get("VOICE_CONTEXT_CHAR_BUDGET", "6000"))
# Must stay above VOICE_PROMPT_EXPAND_WORDS in *tokens* (math symbols burn
# extra). 220 cut Class 8 explanations mid-sentence ("Want an example? Let's").
VOICE_MAX_TOKENS = int(os.environ.get("VOICE_MAX_TOKENS", "400"))
VOICE_EARLY_IMAGE_MIN_CHARS = int(os.environ.get("VOICE_EARLY_IMAGE_MIN_CHARS", "40"))
# Spoken-turn word caps injected into voice prompts (not hard token limits)
# 110 words is ~40 s of speech with stacked questions; a listener can answer one thing at a time.
VOICE_PROMPT_MAX_WORDS = int(os.environ.get("VOICE_PROMPT_MAX_WORDS", "70"))
VOICE_PROMPT_EXPAND_WORDS = int(os.environ.get("VOICE_PROMPT_EXPAND_WORDS", "120"))
# Whole-chapter / topic-list spoken turns need more room than a single-concept answer.
VOICE_PROMPT_CHAPTER_WORDS = int(os.environ.get("VOICE_PROMPT_CHAPTER_WORDS", "220"))
# Phase 6 — cold-start overlap + HTTP fallback TTS prefetch
VOICE_EMBEDDING_WARMUP = os.environ.get("VOICE_EMBEDDING_WARMUP", "true").lower() in (
    "1",
    "true",
    "yes",
)
VOICE_RAG_PREWARM = os.environ.get("VOICE_RAG_PREWARM", "true").lower() in ("1", "true", "yes")
VOICE_HTTP_TTS_PREFETCH = os.environ.get("VOICE_HTTP_TTS_PREFETCH", "true").lower() in (
    "1",
    "true",
    "yes",
)

# Voice conversational affect engine (hybrid regex → BGE → LLM)
VOICE_AFFECT_ENGINE = _env_bool("VOICE_AFFECT_ENGINE", "true")
# Off: the student waited in silence for this extra AI call; the word rules already read the mood.
VOICE_AFFECT_LLM_FALLBACK = _env_bool("VOICE_AFFECT_LLM_FALLBACK", "false")
VOICE_NATURAL_CHECKINS = _env_bool("VOICE_NATURAL_CHECKINS", "false")
VOICE_LLM_TEMPERATURE_DIALOGUE = float(
    os.environ.get("VOICE_LLM_TEMPERATURE_DIALOGUE", "0.45")
)

# Rough cap on retrieved context size (~4k tokens; avoids huge prompts / latency).
CONTEXT_CHAR_BUDGET = int(os.environ.get("CONTEXT_CHAR_BUDGET", "14000"))

# Whole-chapter walkthroughs ("explain this chapter"). The topic list + per-topic lesson
# excerpts already ground the answer, so the raw retrieved pages are mostly duplicates.
# Without these caps the prompt was ~7.4k tokens and Groq rejected it (per-key TPM limit).
OVERVIEW_CONTEXT_CHAR_BUDGET = int(os.environ.get("OVERVIEW_CONTEXT_CHAR_BUDGET", "3000"))
# Same, for a chapter with no lesson outline (raw pages are the only grounding).
OVERVIEW_CONTEXT_CHAR_BUDGET_NO_EXCERPTS = int(
    os.environ.get("OVERVIEW_CONTEXT_CHAR_BUDGET_NO_EXCERPTS", "6000")
)
# Longer chapters are taught in parts of this many topics; the student presses Continue.
OVERVIEW_TOPICS_PER_PART = int(os.environ.get("OVERVIEW_TOPICS_PER_PART", "2"))

# Related textbook diagrams returned with chapter-aware answers (ranked).
TOP_RELATED_IMAGES = int(os.environ.get("TOP_RELATED_IMAGES", "3"))
# Cap when student asks to list all chapter figures (DB catalog short-circuit).
MAX_CHAPTER_FIGURE_LIST = int(os.environ.get("MAX_CHAPTER_FIGURE_LIST", "24"))
# Minimum fused relevance score (weighted CLIP+page+keywords; typical good hit ≈ 22–32).
MIN_IMAGE_RELEVANCE_SCORE = float(os.environ.get("MIN_IMAGE_RELEVANCE_SCORE", "22"))
# Drop candidates scoring below this fraction of the top hit (dynamic count).
MIN_IMAGE_RELATIVE_TO_TOP = float(os.environ.get("MIN_IMAGE_RELATIVE_TO_TOP", "0.62"))
# CLIP cosine similarity floor when multimodal retrieval is enabled.
MIN_CLIP_IMAGE_SIMILARITY = float(os.environ.get("MIN_CLIP_IMAGE_SIMILARITY", "0.18"))
# Auto-named assets (Im0.jp2, p1_2.png) need stronger keyword overlap.
MIN_TOPIC_SCORE_GENERIC_ASSET = float(os.environ.get("MIN_TOPIC_SCORE_GENERIC_ASSET", "4"))
# Page proximity required for fallback when semantic gates return nothing.
MIN_PAGE_PROXIMITY_FALLBACK = float(os.environ.get("MIN_PAGE_PROXIMITY_FALLBACK", "10"))
# Start image search once the streamed answer reaches this length with a sentence end.
EARLY_IMAGE_MIN_CHARS = int(os.environ.get("EARLY_IMAGE_MIN_CHARS", "100"))

# Max seconds to wait for ranked images while the LLM answer is generated.
IMAGE_RETRIEVAL_TIMEOUT_SEC = float(os.environ.get("IMAGE_RETRIEVAL_TIMEOUT_SEC", "60"))

# Multimodal image index + retrieval (CLIP in Chroma, scoped by chapter upload IDs).
USE_MULTIMODAL_IMAGE_RETRIEVAL = os.environ.get("USE_MULTIMODAL_IMAGE_RETRIEVAL", "true").lower() in (
    "1",
    "true",
    "yes",
)
MULTIMODAL_IMAGE_MODEL = os.environ.get(
    "MULTIMODAL_IMAGE_MODEL",
    "openai/clip-vit-base-patch32",
)
MULTIMODAL_RETRIEVAL_K = int(os.environ.get("MULTIMODAL_RETRIEVAL_K", "24"))
IMAGE_COLLECTION_SUFFIX = os.environ.get("IMAGE_COLLECTION_SUFFIX", "_images")

# Hugging Face token — required to download/load CLIP (and optional BGE) weights.
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

# Pre-load CLIP in a background thread on startup (avoids first-request timeout).
WARM_MULTIMODAL_ON_STARTUP = os.environ.get("WARM_MULTIMODAL_ON_STARTUP", "true").lower() in (
    "1",
    "true",
    "yes",
)

# Vision captioning for figures with weak PDF/OCR captions (BLIP via Transformers).
VISION_CAPTION_ENABLED = os.environ.get("VISION_CAPTION_ENABLED", "true").lower() in (
    "1",
    "true",
    "yes",
)
VISION_CAPTION_MODEL = os.environ.get(
    "VISION_CAPTION_MODEL",
    "Salesforce/blip-image-captioning-base",
)

# Student-facing figure captions written by the vision LLM (LLM_VISION_* settings), one
# figure per call with the printed caption and surrounding text. Replaces BLIP for figures.
FIGURE_CAPTION_VLM_ENABLED = os.environ.get("FIGURE_CAPTION_VLM_ENABLED", "true").lower() in (
    "1",
    "true",
    "yes",
)
FIGURE_CAPTION_VLM_TIMEOUT_SEC = float(os.environ.get("FIGURE_CAPTION_VLM_TIMEOUT_SEC", "45"))
FIGURE_CAPTION_VLM_MAX_PX = int(os.environ.get("FIGURE_CAPTION_VLM_MAX_PX", "1024"))

# ---------------------------------------------------------------------------
# Precision pedagogy-centric retrieval thresholds
# ---------------------------------------------------------------------------

# Minimum final pedagogy score (0-100) to include a figure in the response.
# Symbolic-first formula: 0.35*concept + 0.25*section + 0.20*bge + 0.10*type + ...
MIN_FINAL_SCORE = float(os.environ.get("MIN_FINAL_SCORE", "40.0"))

# Multimodal path uses same floor (no longer 30% of heuristic threshold).
MIN_FINAL_SCORE_MULTIMODAL = float(os.environ.get("MIN_FINAL_SCORE_MULTIMODAL", "40.0"))

# Hard reject concept_specificity when combined with failed symbolic gates.
HARD_REJECT_SPECIFICITY = float(os.environ.get("HARD_REJECT_SPECIFICITY", "3.0"))

# Minimum topic_purity (0-1) for multi-word concepts when specificity is low.
MIN_TOPIC_PURITY = float(os.environ.get("MIN_TOPIC_PURITY", "0.25"))

# sidebar_example / decorative images need concept_specificity >= this to pass.
SIDEBAR_MIN_SPECIFICITY = float(os.environ.get("SIDEBAR_MIN_SPECIFICITY", "70.0"))

# Maximum number of primary images (always returned if above MIN_FINAL_SCORE).
MAX_PRIMARY_IMAGES = int(os.environ.get("MAX_PRIMARY_IMAGES", "2"))

# Extra images are included ONLY if their score >= top_score * this ratio.
# 0.92 means second image must score at least 92 % of the top image.
EXTRA_IMAGE_SCORE_RATIO = float(os.environ.get("EXTRA_IMAGE_SCORE_RATIO", "0.92"))

# MMR lambda: 1.0 = pure relevance, 0.0 = pure diversity.
MMR_LAMBDA = float(os.environ.get("MMR_LAMBDA", "0.70"))

# Topic-centric figure grounding (mandatory stage bypasses ranking; no score bonus)
MAX_GROUNDED_IMAGES = int(os.environ.get("MAX_GROUNDED_IMAGES", "3"))
# When true, page-proximity / citation fallbacks cannot rescue symbolically rejected images.
DISABLE_PAGE_PROXIMITY_FALLBACK = os.environ.get(
    "DISABLE_PAGE_PROXIMITY_FALLBACK", "true"
).lower() in ("1", "true", "yes")

# Visual intent gating (conversation_context.should_retrieve_images).
ENABLE_VISUAL_INTENT_DETECTION = os.environ.get(
    "ENABLE_VISUAL_INTENT_DETECTION", "true"
).lower() in ("1", "true", "yes")

# ChatGPT-style final image pick: retrieve candidates, LLM-select against Q+A.
ENABLE_LLM_IMAGE_SELECT = os.environ.get(
    "ENABLE_LLM_IMAGE_SELECT", "true"
).lower() in ("1", "true", "yes")
LLM_IMAGE_SELECT_CANDIDATES = int(os.environ.get("LLM_IMAGE_SELECT_CANDIDATES", "12"))
LLM_IMAGE_SELECT_MAX = int(os.environ.get("LLM_IMAGE_SELECT_MAX", "5"))
LLM_IMAGE_SELECT_MIN_CONFIDENCE = float(
    os.environ.get("LLM_IMAGE_SELECT_MIN_CONFIDENCE", "0.65")
)
LLM_IMAGE_SELECT_TIMEOUT_SEC = float(
    os.environ.get("LLM_IMAGE_SELECT_TIMEOUT_SEC", "8")
)
# Let the vision model (LLM_VISION_MODEL) look at candidate thumbnails: extracted captions
# are sometimes paired with the wrong image, which text-only selection can't detect.
# Falls back to text-only selection on error/timeout.
LLM_IMAGE_SELECT_VISION = os.environ.get(
    "LLM_IMAGE_SELECT_VISION", "true"
).lower() in ("1", "true", "yes")
LLM_IMAGE_SELECT_VISION_MAX = int(os.environ.get("LLM_IMAGE_SELECT_VISION_MAX", "8"))
LLM_IMAGE_SELECT_VISION_TIMEOUT_SEC = float(
    os.environ.get("LLM_IMAGE_SELECT_VISION_TIMEOUT_SEC", "12")
)

# Frontend defers figure blocks until safe markdown boundaries (see stream-safe util).
ENABLE_STREAM_SAFE_INSERTION = os.environ.get(
    "ENABLE_STREAM_SAFE_INSERTION", "true"
).lower() in ("1", "true", "yes")

# Entity geographic conflict penalty magnitude (applied in _pedagogy_score).
ENTITY_CONFLICT_PENALTY = float(os.environ.get("ENTITY_CONFLICT_PENALTY", "25.0"))

# Enforce required-term gate in symbolic filters (see symbolic_image_filters).
REQUIRED_TERM_GATE_ENABLED = os.environ.get(
    "REQUIRED_TERM_GATE_ENABLED", "true"
).lower() in ("1", "true", "yes")

# Legacy aliases (kept for backward compat with existing env-var deployments)
MIN_PEDAGOGY_SCORE = MIN_FINAL_SCORE
MIN_CAPTION_BGE_SCORE = float(os.environ.get("MIN_CAPTION_BGE_SCORE", "0.0"))
MIN_CONCEPT_SCORE = float(os.environ.get("MIN_CONCEPT_SCORE", "0.0"))

# ---------------------------------------------------------------------------
# Storage backend
# ---------------------------------------------------------------------------

# "s3" (default) or "local"
STORAGE_BACKEND = os.environ.get("STORAGE_BACKEND", "s3")
S3_BUCKET = os.environ.get("S3_BUCKET", "")
S3_ENDPOINT_URL = os.environ.get("S3_ENDPOINT_URL", "")
S3_REGION = os.environ.get("S3_REGION", "ap-south-1")
AWS_ACCESS_KEY_ID = os.environ.get("AWS_ACCESS_KEY_ID", "")
AWS_SECRET_ACCESS_KEY = os.environ.get("AWS_SECRET_ACCESS_KEY", "")
# CDN prefix for public image URLs (e.g. "https://cdn.example.com/images")
CDN_BASE_URL = os.environ.get("CDN_BASE_URL", "")
# Thumbnail dimensions "WxH", e.g. "320x240". Empty = no thumbnails.
IMAGE_THUMB_SIZE = os.environ.get("IMAGE_THUMB_SIZE", "")

# ---------------------------------------------------------------------------
# Vector backend
# ---------------------------------------------------------------------------

# "qdrant" (default) or "chroma" (local persist)
VECTOR_BACKEND = os.environ.get("VECTOR_BACKEND", "qdrant").strip().lower() or "qdrant"
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333").rstrip("/")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
QDRANT_TIMEOUT = float(os.environ.get("QDRANT_TIMEOUT", "60") or "60")

# ---------------------------------------------------------------------------
# OCR service
# ---------------------------------------------------------------------------

# Master on/off switch for OCR (applies to scanned PDF detection and per-image OCR)
OCR_ENABLED = os.environ.get("OCR_ENABLED", "true").lower() in ("1", "true", "yes")
# Tesseract language code(s) for pytesseract / PyMuPDF OCR
OCR_LANG = os.environ.get("OCR_LANG", "eng")
# Pages with fewer than this many characters are treated as scanned
OCR_MIN_CHARS_PER_PAGE = int(os.environ.get("OCR_MIN_CHARS_PER_PAGE", "80"))
# DPI for rasterising scanned pages before OCR
OCR_DPI = int(os.environ.get("OCR_DPI", "200"))

# ---------------------------------------------------------------------------
# Native multi-model PDF extraction (layout → formula → OCR → table VLM)
# ---------------------------------------------------------------------------

PDF_EXTRACTION_MODELS_DIR = os.environ.get(
    "PDF_EXTRACTION_MODELS_DIR",
    os.environ.get(
        "PDF_EXTRACT_KIT_ROOT",
        os.path.join(PROJECT_ROOT, "models"),
    ),
)
PDF_EXTRACTION_PIPELINE_ENABLED = os.environ.get(
    "PDF_EXTRACTION_PIPELINE_ENABLED",
    os.environ.get("PDF_EXTRACT_PIPELINE_ENABLED", "true"),
).lower() in ("1", "true", "yes")
PDF_EXTRACTION_CONFIG_PATH = os.environ.get(
    "PDF_EXTRACTION_CONFIG_PATH",
    os.environ.get(
        "PDF_EXTRACT_CONFIG_PATH",
        os.path.join(PROJECT_ROOT, "configs", "pdf_extraction_pipeline.yaml"),
    ),
)
PDF_EXTRACTION_DPI = int(
    os.environ.get("PDF_EXTRACTION_DPI", os.environ.get("PDF_EXTRACT_DPI", "144"))
)
PDF_EXTRACTION_ENABLE_TABLE_VLM = os.environ.get(
    "PDF_EXTRACTION_ENABLE_TABLE_VLM",
    os.environ.get("PDF_EXTRACT_ENABLE_TABLE_VLM", "false"),
).lower() in ("1", "true", "yes")

# ---------------------------------------------------------------------------
# Student chat image understanding (homework / textbook photos)
# ---------------------------------------------------------------------------

IMAGE_VISION_PROVIDER = os.environ.get("IMAGE_VISION_PROVIDER", "openai_compatible").strip() or "openai_compatible"
IMAGE_MAX_SIZE_MB = float(os.environ.get("IMAGE_MAX_SIZE_MB", os.environ.get("MAX_TUTOR_IMAGE_SIZE_MB", "8")))
IMAGE_MAX_WIDTH = int(os.environ.get("IMAGE_MAX_WIDTH", os.environ.get("MAX_TUTOR_IMAGE_WIDTH", "4096")))
IMAGE_MAX_HEIGHT = int(os.environ.get("IMAGE_MAX_HEIGHT", os.environ.get("MAX_TUTOR_IMAGE_HEIGHT", "4096")))
IMAGE_ALLOWED_MIME = tuple(
    m.strip().lower()
    for m in os.environ.get(
        "IMAGE_ALLOWED_MIME",
        "image/jpeg,image/jpg,image/png,image/webp",
    ).split(",")
    if m.strip()
)
IMAGE_ANALYSIS_TIMEOUT = float(os.environ.get("IMAGE_ANALYSIS_TIMEOUT", "45"))
IMAGE_CACHE_ENABLED = os.environ.get("IMAGE_CACHE_ENABLED", "true").lower() in ("1", "true", "yes")
IMAGE_CACHE_TTL = int(os.environ.get("IMAGE_CACHE_TTL", "3600"))
IMAGE_MAX_IMAGES_PER_REQUEST = int(os.environ.get("IMAGE_MAX_IMAGES_PER_REQUEST", "1"))
IMAGE_TEMP_TTL_SEC = int(os.environ.get("IMAGE_TEMP_TTL_SEC", "600"))
IMAGE_ANALYSIS_VERSION = os.environ.get("IMAGE_ANALYSIS_VERSION", "1")
IMAGE_TEMP_DIR = os.environ.get(
    "IMAGE_TEMP_DIR",
    os.path.join(PROJECT_ROOT, "uploads", "_tutor_user_images"),
)
# Pixtral retries for transient failures (timeout, 429, 5xx, malformed JSON). Total calls = 1 + this.
VISION_MAX_RETRIES = max(0, int(os.environ.get("VISION_MAX_RETRIES", "1")))

# Local Tesseract OCR before vision. Thresholds are routing heuristics, not correctness claims.
TESSERACT_ENABLED = os.environ.get("TESSERACT_ENABLED", "true").lower() in ("1", "true", "yes")
TESSERACT_CMD = os.environ.get("TESSERACT_CMD", "").strip()
TESSERACT_LANG = os.environ.get("TESSERACT_LANG", "").strip() or OCR_LANG
TESSERACT_MIN_CONFIDENCE = float(os.environ.get("TESSERACT_MIN_CONFIDENCE", "0.85"))
TESSERACT_MIN_TEXT_COVERAGE = float(os.environ.get("TESSERACT_MIN_TEXT_COVERAGE", "0.60"))
TESSERACT_MIN_WORDS = int(os.environ.get("TESSERACT_MIN_WORDS", "3"))
# Max share of words below 0.6 confidence for OCR-only answers (clean pages ≈0–0.02, garbled photos ≥0.08).
TESSERACT_MAX_LOW_CONF_RATIO = float(os.environ.get("TESSERACT_MAX_LOW_CONF_RATIO", "0.05"))
TESSERACT_TIMEOUT_SEC = float(os.environ.get("TESSERACT_TIMEOUT_SEC", "10"))
# Concurrent tesseract processes per worker; extra requests skip OCR and go to vision.
TESSERACT_MAX_CONCURRENCY = max(
    1, int(os.environ.get("TESSERACT_MAX_CONCURRENCY", "") or max(1, (os.cpu_count() or 2) // 2))
)

# ---------------------------------------------------------------------------
# Conversation memory (long follow-up sessions)
# ---------------------------------------------------------------------------

CONVERSATION_RECENT_TURN_WINDOW = int(
    os.environ.get("CONVERSATION_RECENT_TURN_WINDOW", "16")
)
CONVERSATION_FOLD_BATCH_SIZE = int(
    os.environ.get("CONVERSATION_FOLD_BATCH_SIZE", "4")
)
CONVERSATION_SUMMARY_MAX_CHARS = int(
    os.environ.get("CONVERSATION_SUMMARY_MAX_CHARS", "3500")
)
