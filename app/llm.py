"""Shared google-genai helper with model fallback, 25s timeout, 429 fast-fail, and 503 retry."""

from __future__ import annotations

import logging
import os
from pathlib import Path
import threading
import time
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

logger = logging.getLogger(__name__)

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODEL = "gemini-3.5-flash"
DEFAULT_TIMEOUT_MS = 25_000  # 25 seconds in google-genai HttpOptions (milliseconds)

_PROJECT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"
_CLIENT_LOCK = threading.RLock()
_SHARED_CLIENTS: dict[tuple[str, int], genai.Client] = {}


def reset_shared_clients() -> None:
    """Clear cached genai.Client instances (primarily for test isolation)."""
    with _CLIENT_LOCK:
        _SHARED_CLIENTS.clear()


def get_shared_genai_client(api_key: str, timeout_ms: int = DEFAULT_TIMEOUT_MS) -> Any:
    """Return a reused genai.Client instance keyed by (api_key, timeout_ms)."""
    cache_key = (api_key, timeout_ms)
    with _CLIENT_LOCK:
        cached = _SHARED_CLIENTS.get(cache_key)
        if cached is not None:
            return cached
        created = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )
        if isinstance(genai.Client, type) and isinstance(created, genai.Client):
            _SHARED_CLIENTS[cache_key] = created
        return created


def _load_gemini_api_key(explicit_key: str | None = None) -> str:
    """Load GEMINI_API_KEY from explicit argument, environment, or project .env."""
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    if _PROJECT_ENV_PATH.exists():
        load_dotenv(dotenv_path=_PROJECT_ENV_PATH, override=False)
    else:
        load_dotenv(override=False)
    return os.getenv("GEMINI_API_KEY", "").strip()


def _extract_error_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    return None


def is_quota_or_rate_limit_error(exc: Exception) -> bool:
    """Return True if exc represents a 429 / RESOURCE_EXHAUSTED error."""
    if _extract_error_code(exc) == 429:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    if "RESOURCE_EXHAUSTED" in status:
        return True
    text = str(exc).upper()
    return "RESOURCE_EXHAUSTED" in text or "429" in text


def is_transient_503_error(exc: Exception) -> bool:
    """Return True if exc represents a transient 503 UNAVAILABLE error."""
    if _extract_error_code(exc) == 503:
        return True
    status = str(getattr(exc, "status", "") or "").upper()
    if "UNAVAILABLE" in status:
        return True
    text = str(exc).upper()
    return "503" in text or "UNAVAILABLE" in text


def is_thinking_config_rejected(exc: Exception) -> bool:
    """Return True if the Gemini endpoint rejected ThinkingConfig."""
    code = _extract_error_code(exc)
    status = str(getattr(exc, "status", "") or "").upper()
    text = str(exc).lower()
    if "thinking" in text:
        return True
    return code == 400 or "INVALID_ARGUMENT" in status


class GeminiClient:
    """Wrapper around google.genai.Client with primary/fallback models and error handling."""

    def __init__(
        self,
        api_key: str | None = None,
        primary_model: str = PRIMARY_MODEL,
        fallback_model: str = FALLBACK_MODEL,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
        max_503_retries: int = 2,
        retry_delay: float = 0.5,
        client: Any | None = None,
    ) -> None:
        self._explicit_api_key = api_key
        self.primary_model = primary_model
        self.fallback_model = fallback_model
        self.timeout_ms = timeout_ms
        self.max_503_retries = max(0, max_503_retries)
        self.retry_delay = max(0.0, retry_delay)
        self._client = client
        self.last_model_used: str | None = None

    def get_client(self) -> Any:
        """Return a reused google.genai.Client configured with a 25s HTTP timeout."""
        if self._client is not None:
            return self._client

        api_key = _load_gemini_api_key(self._explicit_api_key)
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is missing. Set it in .env or pass api_key to GeminiClient."
            )
        self._client = get_shared_genai_client(api_key=api_key, timeout_ms=self.timeout_ms)
        return self._client

    def _model_candidates(
        self,
        primary_model: str | None = None,
        fallback_model: str | None = None,
    ) -> list[str]:
        primary = primary_model or self.primary_model
        fallback = fallback_model or self.fallback_model
        if fallback and fallback != primary:
            return [primary, fallback]
        return [primary]

    def generate_content(
        self,
        *,
        contents: Any,
        config: types.GenerateContentConfig | None = None,
        primary_model: str | None = None,
        fallback_model: str | None = None,
    ) -> Any:
        """Call models.generate_content with 429 fast-fail fallback and 503 retries."""
        client = self.get_client()
        candidates = self._model_candidates(primary_model, fallback_model)
        last_exc: Exception | None = None

        for model_idx, model_name in enumerate(candidates):
            has_next_model = model_idx + 1 < len(candidates)
            for attempt in range(self.max_503_retries + 1):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    self.last_model_used = model_name
                    return response
                except Exception as exc:
                    last_exc = exc
                    if is_quota_or_rate_limit_error(exc):
                        logger.warning(
                            "Model %s hit 429/RESOURCE_EXHAUSTED; fast-failing%s.",
                            model_name,
                            f" to {candidates[model_idx + 1]}" if has_next_model else "",
                        )
                        break
                    if is_transient_503_error(exc):
                        if attempt < self.max_503_retries:
                            delay = self.retry_delay * (attempt + 1)
                            logger.warning(
                                "Model %s hit transient 503 (attempt %d/%d); retrying in %.2fs.",
                                model_name,
                                attempt + 1,
                                self.max_503_retries + 1,
                                delay,
                            )
                            if delay > 0:
                                time.sleep(delay)
                            continue
                        logger.warning(
                            "Model %s exhausted 503 retries%s.",
                            model_name,
                            f"; falling back to {candidates[model_idx + 1]}" if has_next_model else "",
                        )
                        break
                    raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No candidate Gemini models configured.")


_DEFAULT_CLIENT: GeminiClient | None = None


def get_default_llm_client() -> GeminiClient:
    """Return a shared module-level GeminiClient instance."""
    global _DEFAULT_CLIENT
    if _DEFAULT_CLIENT is None:
        _DEFAULT_CLIENT = GeminiClient()
    return _DEFAULT_CLIENT
