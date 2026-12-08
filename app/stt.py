"""Multimodal speech-to-text with fast local WAV RMS silence detection."""

from __future__ import annotations

import io
import json
import re
import wave

from google.genai import types
import numpy as np
from pydantic import BaseModel, Field

from app.llm import GeminiClient, get_default_llm_client
from app.models import LanguageCode, STTResult

MIN_AUDIO_BYTES = 64
MIN_NON_WAV_BYTES = 256
MIN_SPEECH_DURATION_MS = 150.0
SILENCE_RMS_THRESHOLD = 0.005

_VALID_LANGUAGES: set[str] = {"en", "hi", "hinglish", "unknown"}

_STT_PROMPT = """Transcribe the caller's spoken audio accurately for an Indian salon and clinic booking receptionist.

Rules:
- Support English, Hindi, and mixed Hinglish speech.
- Keep natural Hinglish words in readable Latin/Romanized form if mixed with English (for example: "Mujhe kal 3 baje haircut chahiye"), or Devanagari/English as spoken.
- Classify "language" strictly as one of: "en", "hi", "hinglish", or "unknown".
- Set "is_unclear": true if the audio is silent, only background noise, cut off/unintelligible, or garbled so no clear request can be understood; otherwise false.
- Provide "confidence" between 0.0 and 1.0.
- Return ONLY valid JSON matching the schema."""


class _STTModelPayload(BaseModel):
    text: str = ""
    language: str = "unknown"
    is_unclear: bool = False
    confidence: float = Field(default=0.0)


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


def _inspect_wav_audio(audio_bytes: bytes) -> tuple[bool, float]:
    """Inspect WAV PCM bytes locally.

    Returns (should_reject_locally, duration_ms).
    """
    try:
        with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            n_frames = wf.getnframes()
            raw_frames = wf.readframes(n_frames)
    except (wave.Error, EOFError):
        return True, 0.0

    duration_ms = (n_frames / framerate) * 1000.0 if framerate > 0 else 0.0
    if n_frames == 0 or not raw_frames or duration_ms < MIN_SPEECH_DURATION_MS:
        return True, round(duration_ms, 2)

    samples = _pcm_to_float(raw_frames, sampwidth)
    if samples is None or samples.size == 0:
        return True, round(duration_ms, 2)

    rms = float(np.sqrt(np.mean(np.square(samples))))
    if rms < SILENCE_RMS_THRESHOLD:
        return True, round(duration_ms, 2)

    return False, round(duration_ms, 2)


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


def transcribe_audio(
    audio_bytes: bytes,
    mime_type: str = "audio/wav",
    llm_client: GeminiClient | None = None,
) -> STTResult:
    """Transcribe English/Hindi/Hinglish speech after fast local silence/clip checks."""
    if not audio_bytes or len(audio_bytes) < MIN_AUDIO_BYTES:
        return STTResult(
            text="",
            language="unknown",
            is_unclear=True,
            confidence=0.0,
            duration_ms=0.0,
        )

    is_wav = "wav" in mime_type.lower() or audio_bytes[:4] == b"RIFF"
    wav_duration_ms: float | None = None
    if is_wav:
        reject_locally, duration_ms = _inspect_wav_audio(audio_bytes)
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
        return STTResult(
            text="",
            language="unknown",
            is_unclear=True,
            confidence=0.0,
            duration_ms=0.0,
        )

    client = llm_client or get_default_llm_client()
    contents = [
        types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        types.Part.from_text(text=_STT_PROMPT),
    ]
    config = types.GenerateContentConfig(
        temperature=0.0,
        response_mime_type="application/json",
        response_schema=_STTModelPayload,
    )
    response = client.generate_content(contents=contents, config=config)

    raw_text = (getattr(response, "text", None) or "").strip()
    payload: _STTModelPayload | None = None
    if raw_text:
        try:
            data = json.loads(_strip_json_fences(raw_text))
            if isinstance(data, dict):
                payload = _STTModelPayload.model_validate(data)
        except (json.JSONDecodeError, ValueError):
            payload = _STTModelPayload(
                text=raw_text,
                language="unknown",
                is_unclear=False,
                confidence=0.7,
            )
    elif getattr(response, "parsed", None) is not None:
        parsed = response.parsed
        if isinstance(parsed, _STTModelPayload):
            payload = parsed
        elif isinstance(parsed, dict):
            payload = _STTModelPayload.model_validate(parsed)

    if payload is None:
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
