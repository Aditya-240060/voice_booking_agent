"""Multimodal speech-to-text with local WAV preprocessing, RMS silence detection, and diagnostics."""

from __future__ import annotations

import io
import json
import logging
import os
from pathlib import Path
import re
import wave

from dotenv import load_dotenv
from google.genai import types
import numpy as np
from pydantic import BaseModel, Field

from app.llm import GeminiClient, get_default_llm_client, is_thinking_config_rejected
from app.models import LanguageCode, STTResult

logger = logging.getLogger(__name__)

MIN_AUDIO_BYTES = 64
MIN_NON_WAV_BYTES = 256
MIN_SPEECH_DURATION_MS = 150.0
SILENCE_RMS_THRESHOLD = 0.005
TRIM_PADDING_SECONDS = 0.15
TARGET_PEAK_LEVEL = 0.85

DEFAULT_STT_MODEL = "gemini-3.5-flash"
DEFAULT_STT_FALLBACK_MODEL = "gemini-3.5-flash-lite"

LAST_INPUT_WAV_PATH = Path(__file__).resolve().parent.parent / "data" / "last_input.wav"
_PROJECT_ENV_PATH = Path(__file__).resolve().parent.parent / ".env"

_VALID_LANGUAGES: set[str] = {"en", "hi", "hinglish", "unknown"}

_BASE_STT_PROMPT = """Transcribe the caller's spoken audio verbatim for UrbanCare Clinic & Salon.
Vocabulary hints: UrbanCare, haircut, beard trim, facial, dental checkup, skin consultation, book, confirm, reschedule, cancel, slot, baje, kal, aaj, shaam, subah.
Rules:
- Transcribe exact spoken words verbatim without paraphrasing, summarizing, or inventing words.
- Use natural Latin/Roman script for English and Hinglish (or Devanagari if pure Hindi).
- Return JSON with keys: text, language ("en"|"hi"|"hinglish"|"unknown"), is_unclear (boolean), confidence (0.0-1.0).
- Only set is_unclear=true if the audio is genuinely silent, unintelligible noise, or completely garbled."""


class _STTModelPayload(BaseModel):
    text: str = ""
    language: str = "unknown"
    is_unclear: bool = False
    confidence: float = Field(default=0.0)


def _get_stt_models() -> tuple[str, str]:
    if _PROJECT_ENV_PATH.exists():
        load_dotenv(dotenv_path=_PROJECT_ENV_PATH, override=False)
    else:
        load_dotenv(override=False)
    primary = os.getenv("STT_MODEL", "").strip() or DEFAULT_STT_MODEL
    fallback = (
        DEFAULT_STT_FALLBACK_MODEL
        if primary != DEFAULT_STT_FALLBACK_MODEL
        else DEFAULT_STT_MODEL
    )
    return primary, fallback


def _build_stt_prompt(context_hint: str | None = None) -> str:
    clean_hint = re.sub(r"\s+", " ", (context_hint or "")).strip()
    if not clean_hint:
        return _BASE_STT_PROMPT
    truncated = clean_hint[:240]
    return (
        f"{_BASE_STT_PROMPT}\n"
        f'Context (last receptionist prompt to caller; do not copy): "{truncated}"'
    )


def _save_last_input(audio_bytes: bytes, path: Path = LAST_INPUT_WAV_PATH) -> None:
    """Persist the latest received audio clip for local diagnostic playback."""
    if not audio_bytes:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(audio_bytes)
    except OSError as exc:
        logger.warning("Failed to write diagnostic audio to %s: %s", path, exc)


def _pcm_to_float(raw_frames: bytes, sampwidth: int) -> np.ndarray | None:
    """Convert raw PCM frames into normalized float32 samples in [-1.0, 1.0]."""
    if sampwidth == 1:
        arr = np.frombuffer(raw_frames, dtype=np.uint8)
        return (arr.astype(np.float32) - 128.0) / 128.0
    if sampwidth == 2:
        arr = np.frombuffer(raw_frames, dtype=np.int16)
        return arr.astype(np.float32) / 32768.0
    if sampwidth == 3:
        trimmed_len = (len(raw_frames) // 3) * 3
        if trimmed_len == 0:
            return np.empty(0, dtype=np.float32)
        arr = np.frombuffer(raw_frames[:trimmed_len], dtype=np.uint8).reshape(-1, 3)
        signed = (
            arr[:, 0].astype(np.int32)
            | (arr[:, 1].astype(np.int32) << 8)
            | (arr[:, 2].astype(np.int8).astype(np.int32) << 16)
        )
        return signed.astype(np.float32) / 8388608.0
    if sampwidth == 4:
        arr = np.frombuffer(raw_frames, dtype=np.int32)
        return arr.astype(np.float32) / 2147483648.0
    return None


def _encode_pcm16_wav(mono_samples: np.ndarray, sample_rate: int) -> bytes:
    """Encode mono float32 samples in [-1.0, 1.0] into 16-bit PCM WAV bytes."""
    clipped = np.clip(mono_samples, -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _trim_silence_and_normalize(mono: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim leading/trailing silence (keeping ~150ms pads) and peak-normalize to ~0.85."""
    if mono.size == 0:
        return mono

    win_len = max(1, int(sample_rate * 0.02))  # 20ms analysis window
    n_windows = max(1, (mono.size + win_len - 1) // win_len)
    padded_len = n_windows * win_len
    if padded_len > mono.size:
        padded = np.pad(mono, (0, padded_len - mono.size))
    else:
        padded = mono

    windows = padded.reshape(n_windows, win_len)
    win_rms = np.sqrt(np.mean(np.square(windows), axis=1))
    peak = float(np.max(np.abs(mono)))
    frame_thresh = max(SILENCE_RMS_THRESHOLD, min(0.015, peak * 0.08))

    active_indices = np.flatnonzero(win_rms >= frame_thresh)
    if active_indices.size > 0:
        pad_samples = int(sample_rate * TRIM_PADDING_SECONDS)
        start_idx = max(0, int(active_indices[0]) * win_len - pad_samples)
        end_idx = min(mono.size, (int(active_indices[-1]) + 1) * win_len + pad_samples)
        trimmed = mono[start_idx:end_idx]
    else:
        trimmed = mono

    trimmed_peak = float(np.max(np.abs(trimmed)))
    if trimmed_peak > 1e-6:
        scale = TARGET_PEAK_LEVEL / trimmed_peak
        return np.clip(trimmed * scale, -1.0, 1.0).astype(np.float32)
    return trimmed


def _inspect_and_preprocess_wav(audio_bytes: bytes) -> tuple[bool, float, bytes]:
    """Inspect WAV PCM bytes, reject pure silence/short clips, trim silence, and peak-normalize.

    Returns (should_reject_locally, duration_ms, preprocessed_wav_bytes).
    """
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_frames = wf.readframes(n_frames)
    except (wave.Error, EOFError) as exc:
        logger.warning("STT invalid WAV header (%d bytes): %s", len(audio_bytes), exc)
        return True, 0.0, audio_bytes

    duration_ms = (n_frames / framerate) * 1000.0 if framerate > 0 else 0.0
    if n_frames == 0 or not raw_frames or duration_ms < MIN_SPEECH_DURATION_MS:
        logger.info(
            "STT WAV rejected locally (too short/empty): sample_rate=%d Hz, channels=%d, duration=%.1f ms, bytes=%d",
            framerate,
            n_channels,
            duration_ms,
            len(audio_bytes),
        )
        return True, round(duration_ms, 2), audio_bytes

    samples = _pcm_to_float(raw_frames, sampwidth)
    if samples is None or samples.size == 0:
        logger.info(
            "STT WAV rejected locally (unsupported sampwidth=%d): sample_rate=%d Hz, duration=%.1f ms",
            sampwidth,
            framerate,
            duration_ms,
        )
        return True, round(duration_ms, 2), audio_bytes

    if n_channels > 1:
        usable = (samples.size // n_channels) * n_channels
        mono = samples[:usable].reshape(-1, n_channels).mean(axis=1).astype(np.float32)
    else:
        mono = samples

    rms = float(np.sqrt(np.mean(np.square(mono))))
    logger.info(
        "STT WAV stats: sample_rate=%d Hz, channels=%d, sampwidth=%d, duration=%.1f ms, rms=%.5f, bytes=%d",
        framerate,
        n_channels,
        sampwidth,
        duration_ms,
        rms,
        len(audio_bytes),
    )
    if rms < SILENCE_RMS_THRESHOLD:
        logger.info(
            "STT WAV rejected locally (below silence RMS threshold %.5f): rms=%.5f",
            SILENCE_RMS_THRESHOLD,
            rms,
        )
        return True, round(duration_ms, 2), audio_bytes

    processed_mono = _trim_silence_and_normalize(mono, framerate)
    processed_duration_ms = (processed_mono.size / framerate) * 1000.0 if framerate > 0 else duration_ms
    processed_wav = _encode_pcm16_wav(processed_mono, framerate)
    logger.info(
        "STT WAV preprocessed: orig=%.1f ms -> trimmed=%.1f ms, peak=%.3f, bytes=%d",
        duration_ms,
        processed_duration_ms,
        float(np.max(np.abs(processed_mono))) if processed_mono.size else 0.0,
        len(processed_wav),
    )
    return False, round(processed_duration_ms, 2), processed_wav


def _strip_json_fences(raw_text: str) -> str:
    cleaned = raw_text.strip()
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _normalize_language(raw_lang: str) -> LanguageCode:
    lowered = (raw_lang or "").strip().lower()
    if lowered in _VALID_LANGUAGES:
        return lowered  # type: ignore[return-value]
    return "unknown"


def _build_stt_config(*, include_thinking: bool) -> types.GenerateContentConfig:
    kwargs: dict[str, object] = {
        "temperature": 0.0,
        "response_mime_type": "application/json",
        "response_schema": _STTModelPayload,
    }
    if include_thinking:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kwargs)  # type: ignore[arg-type]


def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
    llm_client: GeminiClient | None = None,
    context_hint: str | None = None,
) -> STTResult:
    """Preprocess WAV audio and transcribe English/Hindi/Hinglish speech verbatim."""
    if not audio_bytes or len(audio_bytes) < MIN_AUDIO_BYTES:
        logger.info("STT audio rejected locally (empty/tiny %d bytes).", len(audio_bytes or b""))
        return STTResult(
            text="",
            language="unknown",
            is_unclear=True,
            confidence=0.0,
            duration_ms=0.0,
        )

    _save_last_input(audio_bytes)

    is_wav = "wav" in mime_type.lower() or audio_bytes[:4] == b"RIFF"
    wav_duration_ms: float | None = None
    payload_audio = audio_bytes
    if is_wav:
        reject_locally, duration_ms, payload_audio = _inspect_and_preprocess_wav(audio_bytes)
        wav_duration_ms = duration_ms
        if reject_locally:
            return STTResult(
                text="",
                language="unknown",
                is_unclear=True,
                confidence=0.0,
                duration_ms=duration_ms,
            )
    elif len(audio_bytes) < MIN_NON_WAV_BYTES:
        logger.info("STT non-WAV audio rejected locally (%d bytes, mime=%s).", len(audio_bytes), mime_type)
        return STTResult(
            text="",
            language="unknown",
            is_unclear=True,
            confidence=0.0,
            duration_ms=0.0,
        )

    client = llm_client or get_default_llm_client()
    primary_model, fallback_model = _get_stt_models()
    prompt_text = _build_stt_prompt(context_hint)
    contents = [
        types.Part.from_bytes(data=payload_audio, mime_type=mime_type),
        types.Part.from_text(text=prompt_text),
    ]

    try:
        try:
            response = client.generate_content(
                contents=contents,
                config=_build_stt_config(include_thinking=True),
                primary_model=primary_model,
                fallback_model=fallback_model,
            )
        except Exception as exc:
            if not is_thinking_config_rejected(exc):
                raise
            logger.info("STT model rejected ThinkingConfig; retrying without thinking_config.")
            response = client.generate_content(
                contents=contents,
                config=_build_stt_config(include_thinking=False),
                primary_model=primary_model,
                fallback_model=fallback_model,
            )
    except Exception as exc:
        logger.error("Gemini STT API call failed (%s, %d bytes): %s", mime_type, len(payload_audio), exc, exc_info=True)
        raise

    raw_text = (getattr(response, "text", None) or "").strip()
    parsed_attr = getattr(response, "parsed", None)
    logger.info("Gemini STT raw response: text=%r parsed=%r", raw_text, parsed_attr)

    payload: _STTModelPayload | None = None
    if raw_text:
        try:
            data = json.loads(_strip_json_fences(raw_text))
            if isinstance(data, dict):
                payload = _STTModelPayload.model_validate(data)
        except (json.JSONDecodeError, ValueError) as parse_exc:
            logger.warning(
                "Gemini STT returned non-JSON text (%s); using plain-text fallback: %r",
                parse_exc,
                raw_text,
            )
            payload = _STTModelPayload(
                text=raw_text,
                language="unknown",
                is_unclear=False,
                confidence=0.75,
            )
    elif parsed_attr is not None:
        if isinstance(parsed_attr, _STTModelPayload):
            payload = parsed_attr
        elif isinstance(parsed_attr, dict):
            payload = _STTModelPayload.model_validate(parsed_attr)

    if payload is None:
        logger.warning(
            "Gemini STT returned empty payload (candidates=%r)",
            getattr(response, "candidates", None),
        )
        return STTResult(
            text="",
            language="unknown",
            is_unclear=True,
            confidence=0.0,
            duration_ms=wav_duration_ms or 0.0,
        )

    clean_text = payload.text.strip()
    confidence = max(0.0, min(1.0, float(payload.confidence)))
    language = _normalize_language(payload.language)
    is_unclear = bool(payload.is_unclear) or not clean_text

    return STTResult(
        text=clean_text,
        language=language,
        is_unclear=is_unclear,
        confidence=confidence,
        duration_ms=wav_duration_ms if wav_duration_ms is not None else 0.0,
    )
