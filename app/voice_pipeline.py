"""End-to-end voice call session orchestrating STT, VoiceBookingAgent, and streaming TTS."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import sys
import time
from typing import Any, AsyncGenerator

from app.agent import VoiceBookingAgent
from app.db import BookingDB
from app.llm import GeminiClient
from app.models import LanguageCode, STTResult, TurnLatency, VoiceTurnOutput
from app.stt import transcribe_audio
from app.tools import BookingToolkit
from app.tts import stream_tts_chunks


def _build_latency(stt_ms: float, llm_ms: float, tts_first_audio_ms: float) -> TurnLatency:
    stt_r = round(stt_ms, 4)
    llm_r = round(llm_ms, 4)
    tts_r = round(tts_first_audio_ms, 4)
    total_r = round(stt_r + llm_r + tts_r, 4)
    return TurnLatency(
        stt_ms=stt_r,
        llm_ms=llm_r,
        tts_first_audio_ms=tts_r,
        total_ms=total_r,
    )


class VoiceCallSession:
    """Stateful per-call voice pipeline with accurate per-stage latency tracking."""

    def __init__(
        self,
        db: BookingDB | None = None,
        llm_client: GeminiClient | None = None,
        toolkit: BookingToolkit | None = None,
        agent: VoiceBookingAgent | None = None,
    ) -> None:
        self.db = db if db is not None else BookingDB()
        self.llm_client = llm_client
        self.toolkit = toolkit if toolkit is not None else BookingToolkit(self.db)
        self.agent = (
            agent
            if agent is not None
            else VoiceBookingAgent(self.toolkit, llm_client=self.llm_client)
        )
        self.last_reply_text: str = ""

    def reset(self) -> None:
        """Reset conversation state for a new call."""
        self.agent.reset()
        self.last_reply_text = ""

    def close(self) -> None:
        """Release underlying database resources."""
        self.db.close()

    async def _transcribe_with_timing(
        self, audio_bytes: bytes, mime_type: str
    ) -> tuple[STTResult, float]:
        t_stt = time.perf_counter()
        kwargs: dict[str, Any] = {}
        try:
            params = inspect.signature(transcribe_audio).parameters
        except (TypeError, ValueError):
            params = {}
        has_varkw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        if self.llm_client is not None and ("llm_client" in params or has_varkw):
            kwargs["llm_client"] = self.llm_client
        if self.last_reply_text and ("context_hint" in params or has_varkw):
            kwargs["context_hint"] = self.last_reply_text

        stt_result = await asyncio.to_thread(
            transcribe_audio,
            audio_bytes,
            mime_type,
            **kwargs,
        )
        stt_ms = (time.perf_counter() - t_stt) * 1000.0
        return stt_result, stt_ms

    async def process_turn_streaming(
        self,
        *,
        audio_bytes: bytes | None = None,
        mime_type: str = "audio/wav",
        text: str | None = None,
        generate_audio: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> AsyncGenerator[dict[str, Any], None]:
        """Stream transcript, reply metadata, TTS chunks, and final latency events."""
        if audio_bytes is None and text is None:
            raise ValueError("Either audio_bytes or text must be provided.")
        if cancel_event is not None and cancel_event.is_set():
            return

        yield {"type": "status", "state": "thinking"}

        if audio_bytes is not None:
            stt_result, stt_ms = await self._transcribe_with_timing(audio_bytes, mime_type)
            transcript = stt_result.text
            is_unclear = stt_result.is_unclear
            language: LanguageCode = stt_result.language
        else:
            stt_ms = 0.0
            transcript = (text or "").strip()
            is_unclear = not bool(transcript)
            language = "unknown"

        if cancel_event is not None and cancel_event.is_set():
            return

        stt_ms_r = round(stt_ms, 4)
        yield {
            "type": "transcript",
            "text": transcript,
            "language": language,
            "is_unclear": is_unclear,
            "stt_ms": stt_ms_r,
        }

        t_llm = time.perf_counter()
        agent_result = await asyncio.to_thread(
            self.agent.handle_turn,
            transcript,
            is_unclear=is_unclear,
            language=language,
        )
        llm_ms_r = round((time.perf_counter() - t_llm) * 1000.0, 4)

        if not is_unclear and agent_result.reply_text:
            self.last_reply_text = agent_result.reply_text

        if cancel_event is not None and cancel_event.is_set():
            return

        yield {
            "type": "reply",
            "text": agent_result.reply_text,
            "language": agent_result.language,
            "tool_calls": agent_result.tool_calls,
            "needs_confirmation": agent_result.needs_confirmation,
            "handoff_triggered": agent_result.handoff_triggered,
            "handoff_id": agent_result.handoff_id,
            "llm_ms": llm_ms_r,
        }

        tts_first_audio_ms = 0.0
        if generate_audio and agent_result.reply_text:
            if cancel_event is not None and cancel_event.is_set():
                return
            yield {"type": "status", "state": "speaking"}
            t_tts = time.perf_counter()
            seq = 0
            async for chunk_bytes, first_chunk_ms in stream_tts_chunks(
                agent_result.reply_text,
                language=agent_result.language,
                cancel_event=cancel_event,
            ):
                if cancel_event is not None and cancel_event.is_set():
                    return
                if seq == 0:
                    measured = (time.perf_counter() - t_tts) * 1000.0
                    tts_first_audio_ms = first_chunk_ms if first_chunk_ms > 0 else measured
                yield {
                    "type": "audio_chunk",
                    "audio_bytes": chunk_bytes,
                    "mime_type": "audio/mpeg",
                    "seq": seq,
                }
                seq += 1

        if cancel_event is not None and cancel_event.is_set():
            return

        latency = _build_latency(stt_ms_r, llm_ms_r, tts_first_audio_ms)
        yield {
            "type": "turn_complete",
            "latency": latency.model_dump(),
            "handoff_triggered": agent_result.handoff_triggered,
            "handoff_id": agent_result.handoff_id,
        }
        yield {
            "type": "status",
            "state": "handoff" if agent_result.handoff_triggered else "listening",
        }

    async def _run_agent_and_tts(
        self,
        *,
        transcript: str,
        is_unclear: bool,
        language: LanguageCode,
        stt_ms: float,
        generate_audio: bool,
        cancel_event: asyncio.Event | None,
    ) -> VoiceTurnOutput:
        stt_ms_r = round(stt_ms, 4)

        if cancel_event is not None and cancel_event.is_set():
            return VoiceTurnOutput(
                transcript=transcript,
                reply_text="",
                language=language if language != "unknown" else self.agent.last_language,
                is_unclear=is_unclear,
                tool_calls=[],
                handoff_triggered=False,
                audio_bytes=b"",
                audio_mime="audio/mpeg",
                latency=TurnLatency(
                    stt_ms=stt_ms_r,
                    llm_ms=0.0,
                    tts_first_audio_ms=0.0,
                    total_ms=stt_ms_r,
                ),
                cancelled=True,
            )

        t_llm = time.perf_counter()
        agent_result = await asyncio.to_thread(
            self.agent.handle_turn,
            transcript,
            is_unclear=is_unclear,
            language=language,
        )
        llm_ms_r = round((time.perf_counter() - t_llm) * 1000.0, 4)

        if not is_unclear and agent_result.reply_text:
            self.last_reply_text = agent_result.reply_text

        audio_chunks: list[bytes] = []
        tts_first_audio_ms = 0.0

        if (
            generate_audio
            and agent_result.reply_text
            and not (cancel_event is not None and cancel_event.is_set())
        ):
            t_tts = time.perf_counter()
            async for chunk_bytes, first_chunk_ms in stream_tts_chunks(
                agent_result.reply_text,
                language=agent_result.language,
                cancel_event=cancel_event,
            ):
                if not audio_chunks:
                    measured = (time.perf_counter() - t_tts) * 1000.0
                    tts_first_audio_ms = first_chunk_ms if first_chunk_ms > 0 else measured
                audio_chunks.append(chunk_bytes)

        latency = _build_latency(stt_ms_r, llm_ms_r, tts_first_audio_ms)
        cancelled = bool(cancel_event is not None and cancel_event.is_set())

        return VoiceTurnOutput(
            transcript=transcript,
            reply_text=agent_result.reply_text,
            language=agent_result.language,
            is_unclear=is_unclear,
            tool_calls=agent_result.tool_calls,
            handoff_triggered=agent_result.handoff_triggered,
            audio_bytes=b"".join(audio_chunks),
            audio_mime="audio/mpeg",
            latency=latency,
            cancelled=cancelled,
        )

    async def process_audio_turn(
        self,
        audio_bytes: bytes,
        mime_type: str = "audio/wav",
        cancel_event: asyncio.Event | None = None,
        generate_audio: bool = True,
    ) -> VoiceTurnOutput:
        """Run STT -> VoiceBookingAgent -> streaming TTS for an audio turn."""
        stt_result, stt_ms = await self._transcribe_with_timing(audio_bytes, mime_type)

        return await self._run_agent_and_tts(
            transcript=stt_result.text,
            is_unclear=stt_result.is_unclear,
            language=stt_result.language,
            stt_ms=stt_ms,
            generate_audio=generate_audio,
            cancel_event=cancel_event,
        )

    async def process_text_turn(
        self,
        text: str,
        generate_audio: bool = True,
        cancel_event: asyncio.Event | None = None,
    ) -> VoiceTurnOutput:
        """Run VoiceBookingAgent -> optional streaming TTS for a text turn."""
        cleaned = (text or "").strip()
        return await self._run_agent_and_tts(
            transcript=cleaned,
            is_unclear=not bool(cleaned),
            language="unknown",
            stt_ms=0.0,
            generate_audio=generate_audio,
            cancel_event=cancel_event,
        )


async def _run_cli(args: argparse.Namespace) -> int:
    db = BookingDB(db_path=args.db_path)
    session = VoiceCallSession(db=db)
    try:
        output = await session.process_text_turn(
            args.text,
            generate_audio=not args.no_audio,
        )
        print(f"Transcript: {output.transcript}")
        print(f"Language:   {output.language}")
        print(f"Reply:      {output.reply_text}")
        if output.tool_calls:
            print("Tool calls:")
            for tc in output.tool_calls:
                print(
                    f"  - {tc.get('name')}({json.dumps(tc.get('args', {}), ensure_ascii=False)}) "
                    f"-> {tc.get('status')}"
                )
        else:
            print("Tool calls: None")
        if output.handoff_triggered:
            print("Handoff:    Triggered")
        if not args.no_audio:
            print(f"Audio:      {len(output.audio_bytes)} bytes ({output.audio_mime})")
        lat = output.latency
        print(
            f"Latency:    STT {lat.stt_ms:.2f} ms | "
            f"LLM {lat.llm_ms:.2f} ms | "
            f"TTS first-byte {lat.tts_first_audio_ms:.2f} ms | "
            f"Total {lat.total_ms:.2f} ms"
        )
        return 0
    finally:
        session.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="CLI smoke-test for the UrbanCare Hinglish Voice Pipeline."
    )
    parser.add_argument(
        "--text",
        required=True,
        help="Caller message text to run through the conversational booking pipeline.",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Skip edge-tts audio synthesis.",
    )
    parser.add_argument(
        "--db-path",
        default="data/bookings.db",
        help="SQLite database path (default: data/bookings.db).",
    )
    args = parser.parse_args(argv)
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    sys.exit(main())
