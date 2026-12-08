"""End-to-end voice call session orchestrating STT, VoiceBookingAgent, and streaming TTS."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time

from app.agent import VoiceBookingAgent
from app.db import BookingDB
from app.llm import GeminiClient
from app.models import LanguageCode, TurnLatency, VoiceTurnOutput
from app.stt import transcribe_audio
from app.tools import BookingToolkit
from app.tts import stream_tts_chunks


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

    def reset(self) -> None:
        """Reset conversation state for a new call."""
        self.agent.reset()

    def close(self) -> None:
        """Release underlying database resources."""
        self.db.close()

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

        tts_ms_r = round(tts_first_audio_ms, 4)
        total_ms_r = round(stt_ms_r + llm_ms_r + tts_ms_r, 4)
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
            latency=TurnLatency(
                stt_ms=stt_ms_r,
                llm_ms=llm_ms_r,
                tts_first_audio_ms=tts_ms_r,
                total_ms=total_ms_r,
            ),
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
        t_stt = time.perf_counter()
        if self.llm_client is not None:
            stt_result = await asyncio.to_thread(
                transcribe_audio,
                audio_bytes,
                mime_type,
                llm_client=self.llm_client,
            )
        else:
            stt_result = await asyncio.to_thread(
                transcribe_audio,
                audio_bytes,
                mime_type,
            )
        stt_ms = (time.perf_counter() - t_stt) * 1000.0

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
