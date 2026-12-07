"""Runtime settings. Everything comes from environment variables (or a .env file in the project root).

Defaults match the spec's START VALUES. Anything marked START VALUE must be tuned on the labeled
evaluation set before the demo is treated as final.

Model providers
  GEMINI_API_KEY  enables live voice (Gemini Live). Also used for multilingual embeddings when set.
  GROQ_API_KEY    enables text answers written by a Groq model. Voice is not available with Groq.
  MODEL_PROVIDER  auto (default: Gemini if its key is set, else Groq, else offline), gemini, or groq.
  With neither key the server runs the offline text driver with template answers.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

log = logging.getLogger(__name__)

ROOT_DIR = Path(__file__).resolve().parent.parent
VALID_PROVIDERS = ("auto", "gemini", "groq")


def _get(name: str, default, cast=str):
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    raw = raw.strip()
    if cast is bool:
        return raw.lower() in {"1", "true", "yes", "on"}
    return cast(raw)


def _tuple(name: str, default: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in _get(name, default).split(",") if item.strip())


def resolve_provider(model_provider: str, gemini_api_key: str, groq_api_key: str) -> str:
    """Return the active provider: 'gemini' (live voice), 'groq' (text answers) or 'offline'."""
    if model_provider == "gemini":
        return "gemini" if gemini_api_key else "offline"
    if model_provider == "groq":
        return "groq" if groq_api_key else "offline"
    if gemini_api_key:
        return "gemini"
    if groq_api_key:
        return "groq"
    return "offline"


@dataclass(frozen=True)
class Settings:
    app_env: str
    model_provider: str  # auto | gemini | groq
    gemini_api_key: str
    gemini_live_model: str
    embedding_model: str
    groq_api_key: str
    groq_model: str
    groq_base_url: str
    groq_timeout_seconds: float
    live_function_scheduling: str  # WHEN_IDLE | SILENT | INTERRUPT | "" to disable
    language_hints: tuple[str, ...]
    proactive_audio: bool
    vad_start_sensitivity: str
    vad_end_sensitivity: str
    allow_text_input: bool
    database_path: str
    seed_path: str
    cache_dir: str
    mock_backend_url: str  # empty = mock backend runs in-process
    backend_timeout_seconds: float
    retrieval_top_k: int
    rerank_keep: int
    mmr_lambda: float
    mmr_k: int
    accept_threshold: float  # START VALUE
    abstain_threshold: float  # START VALUE
    draft_ttl_seconds: int  # START VALUE
    undo_window_seconds: int  # START VALUE
    confirm_max_words: int
    transcript_wait_ms: int  # START VALUE
    min_transcript_confidence: float  # START VALUE
    memory_prefetch_timeout_ms: int
    allowed_origins: tuple[str, ...]
    live_max_reconnects: int
    max_upload_mb: int

    @property
    def provider(self) -> str:
        return resolve_provider(self.model_provider, self.gemini_api_key, self.groq_api_key)

    @property
    def voice_enabled(self) -> bool:
        """Live voice needs the Gemini Live API. Groq has no equivalent live audio session here."""
        return self.provider == "gemini"

    @property
    def offline(self) -> bool:
        """No model key at all: the server runs the offline text driver with template answers."""
        return self.provider == "offline"


def load_dotenv_file() -> None:
    """Load ROOT_DIR/.env into the environment. Real environment variables take precedence."""
    load_dotenv(ROOT_DIR / ".env", override=False)


def load_settings() -> Settings:
    model_provider = _get("MODEL_PROVIDER", "auto").lower()
    if model_provider not in VALID_PROVIDERS:
        raise ValueError(f"MODEL_PROVIDER must be one of {', '.join(VALID_PROVIDERS)}, not {model_provider!r}")
    gemini_key = _get("GEMINI_API_KEY", "")
    groq_key = _get("GROQ_API_KEY", "")
    provider = resolve_provider(model_provider, gemini_key, groq_key)
    if model_provider != "auto" and provider == "offline":
        log.warning("MODEL_PROVIDER=%s but its API key is not set; running the offline text driver", model_provider)
    return Settings(
        app_env=_get("APP_ENV", "development"),
        model_provider=model_provider,
        gemini_api_key=gemini_key,
        gemini_live_model=_get("GEMINI_LIVE_MODEL", "gemini-3.8-live"),
        embedding_model=_get("EMBEDDING_MODEL", "gemini-embedding-001"),
        groq_api_key=groq_key,
        # openai/gpt-oss-* are the production replacements Groq lists for the retired Llama 3.x models.
        groq_model=_get("GROQ_MODEL", "openai/gpt-oss-120b"),
        groq_base_url=_get("GROQ_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/"),
        groq_timeout_seconds=_get("GROQ_TIMEOUT_SECONDS", 10.0, float),
        live_function_scheduling=_get("LIVE_FUNCTION_SCHEDULING", "WHEN_IDLE"),
        language_hints=_tuple("LANGUAGE_HINTS", "en-IN,hi-IN,ta-IN"),
        proactive_audio=_get("PROACTIVE_AUDIO", False, bool),
        vad_start_sensitivity=_get("VAD_START_SENSITIVITY", "START_SENSITIVITY_LOW"),
        vad_end_sensitivity=_get("VAD_END_SENSITIVITY", "END_SENSITIVITY_LOW"),
        allow_text_input=_get("ALLOW_TEXT_INPUT", provider != "gemini", bool),
        database_path=_get("DATABASE_PATH", str(ROOT_DIR / "data" / "agent.db")),
        seed_path=_get("SEED_PATH", str(ROOT_DIR / "data" / "seed.json")),
        cache_dir=_get("CACHE_DIR", str(ROOT_DIR / "data" / "cache")),
        mock_backend_url=_get("MOCK_BACKEND_URL", ""),
        backend_timeout_seconds=_get("BACKEND_TIMEOUT_SECONDS", 3.0, float),
        retrieval_top_k=_get("RETRIEVAL_TOP_K", 20, int),
        rerank_keep=_get("RERANK_KEEP", 10, int),
        mmr_lambda=_get("MMR_LAMBDA", 0.7, float),
        mmr_k=_get("MMR_K", 5, int),
        accept_threshold=_get("ACCEPT_THRESHOLD", 0.70, float),
        abstain_threshold=_get("ABSTAIN_THRESHOLD", 0.40, float),
        draft_ttl_seconds=_get("DRAFT_TTL_SECONDS", 90, int),
        undo_window_seconds=_get("UNDO_WINDOW_SECONDS", 120, int),
        confirm_max_words=_get("CONFIRM_MAX_WORDS", 6, int),
        transcript_wait_ms=_get("TRANSCRIPT_WAIT_MS", 800, int),
        min_transcript_confidence=_get("MIN_TRANSCRIPT_CONFIDENCE", 0.6, float),
        memory_prefetch_timeout_ms=_get("MEMORY_PREFETCH_TIMEOUT_MS", 800, int),
        allowed_origins=_tuple("ALLOWED_ORIGINS", ""),
        live_max_reconnects=_get("LIVE_MAX_RECONNECTS", 5, int),
        max_upload_mb=_get("MAX_UPLOAD_MB", 10, int),
    )
