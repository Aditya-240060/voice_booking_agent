"""Streaming Indian neural TTS using edge-tts with sentence chunking and barge-in."""

from __future__ import annotations

import asyncio
import re
import time
from typing import Any, AsyncGenerator, AsyncIterator

import edge_tts

VOICE_EN = "en-IN-NeerjaNeural"
VOICE_HI = "hi-IN-SwaraNeural"

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_BOUNDARY_RE = re.compile(r"[.!?।]+(?=\s+|$)")
_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "rs", "no", "st"}


def select_voice(language: str, text: str = "") -> str:
    """Select the Indian neural TTS voice for English, Hindi, or Hinglish."""
    normalized = (language or "").strip().lower()
    if normalized in ("hi", "hinglish"):
        return VOICE_HI
    if text and _DEVANAGARI_RE.search(text):
        return VOICE_HI
    return VOICE_EN


def split_sentences(text: str) -> list[str]:
    """Split reply text into short speakable sentences to minimize first-audio latency."""
    cleaned = re.sub(r"\s+", " ", (text or "")).strip()
    if not cleaned:
        return []

    sentences: list[str] = []
    start = 0
    for match in _BOUNDARY_RE.finditer(cleaned):
        punct = match.group(0)
        if punct == ".":
            prefix = cleaned[start:match.start()].rstrip()
            last_word = prefix.split()[-1].lower() if prefix.split() else ""
            if last_word in _ABBREVIATIONS:
                continue
        segment = cleaned[start:match.end()].strip()
        if segment:
            sentences.append(segment)
        start = match.end()

    tail = cleaned[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


async def _next_chunk_or_end(stream_iter: AsyncIterator[Any]) -> tuple[bool, Any]:
    try:
        item = await stream_iter.__anext__()
        return True, item
    except StopAsyncIteration:
        return False, None


async def _close_aiter(stream_iter: AsyncIterator[Any]) -> None:
    aclose = getattr(stream_iter, "aclose", None)
    if callable(aclose):
        try:
            await aclose()
        except Exception:
            pass


async def stream_tts_chunks(
    text: str,
    language: str = "en",
    cancel_event: asyncio.Event | None = None,
) -> AsyncGenerator[tuple[bytes, float], None]:
    """Yield (audio_chunk_bytes, first_chunk_ms) and abort immediately on cancel_event."""
    sentences = split_sentences(text)
    if not sentences:
        return
    if cancel_event is not None and cancel_event.is_set():
        return

    voice = select_voice(language, text)
    t_start = time.perf_counter()
    first_chunk_ms: float | None = None

    for sentence in sentences:
        if cancel_event is not None and cancel_event.is_set():
            return

        communicator = edge_tts.Communicate(sentence, voice=voice)
        stream_iter = communicator.stream().__aiter__()
        try:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    return

                if cancel_event is None:
                    has_item, chunk = await _next_chunk_or_end(stream_iter)
                else:
                    next_task = asyncio.create_task(_next_chunk_or_end(stream_iter))
                    cancel_task = asyncio.create_task(cancel_event.wait())
                    done, pending = await asyncio.wait(
                        {next_task, cancel_task},
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in pending:
                        task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)

                    if cancel_task in done or cancel_event.is_set():
                        return
                    has_item, chunk = next_task.result()

                if not has_item:
                    break

                if isinstance(chunk, dict) and chunk.get("type") == "audio":
                    raw_data = chunk.get("data")
                    if raw_data:
                        audio_bytes = bytes(raw_data)
                        if first_chunk_ms is None:
                            first_chunk_ms = round((time.perf_counter() - t_start) * 1000.0, 4)
                        yield audio_bytes, first_chunk_ms
        finally:
            await _close_aiter(stream_iter)


async def synthesize_speech(
    text: str,
    language: str = "en",
    cancel_event: asyncio.Event | None = None,
) -> tuple[bytes, float]:
    """Synthesize complete audio bytes and return (audio_bytes, first_audio_ms)."""
    chunks: list[bytes] = []
    first_audio_ms = 0.0
    async for chunk_bytes, first_ms in stream_tts_chunks(
        text,
        language=language,
        cancel_event=cancel_event,
    ):
        if not chunks:
            first_audio_ms = first_ms
        chunks.append(chunk_bytes)
    return b"".join(chunks), first_audio_ms
