"""Offline tests for Part 3 (low-latency tuning, FastAPI endpoints, WebSocket streaming, barge-in)."""

from __future__ import annotations

import asyncio
import base64
import io
import json
import math
from pathlib import Path
import struct
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from fastapi.testclient import TestClient
from google.genai import types

from app.agent import MAX_VOICE_OUTPUT_TOKENS, VoiceBookingAgent
from app.db import BookingDB
from app.llm import GeminiClient, reset_shared_clients
from app.main import create_app
from app.tools import BookingToolkit
from app.voice_pipeline import VoiceCallSession


def _make_pcm_wav(duration_ms: int = 400, amplitude: int = 10000, sample_rate: int = 16000) -> bytes:
    n_frames = int(sample_rate * (duration_ms / 1000.0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = bytearray()
        for i in range(n_frames):
            val = int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            samples.extend(struct.pack("<h", val))
        wf.writeframes(bytes(samples))
    return buf.getvalue()


def _text_resp(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        function_calls=None,
        candidates=[
            SimpleNamespace(
                content=types.Content(role="model", parts=[types.Part.from_text(text=text)])
            )
        ],
    )


def _fc_resp(name: str, args: dict, call_id: str = "c1") -> SimpleNamespace:
    fc = types.FunctionCall(id=call_id, name=name, args=args)
    return SimpleNamespace(
        text=None,
        function_calls=[fc],
        candidates=[
            SimpleNamespace(
                content=types.Content(role="model", parts=[types.Part(function_call=fc)])
            )
        ],
    )


class _ThinkingRejectedError(Exception):
    def __init__(self) -> None:
        super().__init__("400 INVALID_ARGUMENT: thinking_config is not supported by this model")
        self.code = 400
        self.status = "INVALID_ARGUMENT"


class TestPart3LowLatencyAndServer(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp_dir.name) / "part3.db"
        self.db = BookingDB(db_path=self.db_path)

    def tearDown(self) -> None:
        self.db.close()
        reset_shared_clients()
        self._tmp_dir.cleanup()

    def test_single_genai_client_reused_across_instances(self) -> None:
        reset_shared_clients()
        with patch("app.llm._load_gemini_api_key", return_value="test-shared-key"):
            c1 = GeminiClient().get_client()
            c2 = GeminiClient().get_client()
            self.assertIs(c1, c2)

    def test_agent_thinking_budget_zero_max_tokens_and_fallback_guard(self) -> None:
        seen_configs: list[types.GenerateContentConfig] = []

        def fake_generate(*, model, contents, config=None):
            seen_configs.append(config)
            if config is not None and getattr(config, "thinking_config", None) is not None:
                raise _ThinkingRejectedError()
            return _text_resp("Namaste! How can I help you today?")

        llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        agent = VoiceBookingAgent(BookingToolkit(self.db), llm_client=llm)

        turn1 = agent.handle_turn("Hello")
        self.assertEqual(turn1.reply_text, "Namaste! How can I help you today?")
        self.assertEqual(len(seen_configs), 2)
        self.assertEqual(seen_configs[0].thinking_config.thinking_budget, 0)
        self.assertEqual(seen_configs[0].max_output_tokens, MAX_VOICE_OUTPUT_TOKENS)
        self.assertIsNone(seen_configs[1].thinking_config)
        self.assertEqual(seen_configs[1].max_output_tokens, MAX_VOICE_OUTPUT_TOKENS)

        # Subsequent turn skips thinking_config automatically without failing again.
        turn2 = agent.handle_turn("What services do you have?")
        self.assertEqual(turn2.reply_text, "Namaste! How can I help you today?")
        self.assertEqual(len(seen_configs), 3)
        self.assertIsNone(seen_configs[2].thinking_config)

    def test_process_turn_streaming_event_order(self) -> None:
        def fake_generate(*, model, contents, config=None):
            time.sleep(0.002)
            return _text_resp("We are open 10 AM to 7 PM. Haircut costs 300 rupees.")

        class FakeCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.text = text

            async def stream(self):
                await asyncio.sleep(0.002)
                yield {"type": "audio", "data": b"mp3-part-"}

        llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        session = VoiceCallSession(db=self.db, llm_client=llm)

        async def collect():
            events = []
            async for ev in session.process_turn_streaming(text="What are your timings?"):
                events.append(ev)
            return events

        with patch("app.tts.edge_tts.Communicate", FakeCommunicate):
            events = asyncio.run(collect())

        event_types = [e["type"] for e in events]
        self.assertEqual(event_types[0], "status")
        self.assertEqual(events[0]["state"], "thinking")
        self.assertEqual(event_types[1], "transcript")
        self.assertEqual(event_types[2], "reply")
        self.assertEqual(event_types[3], "status")
        self.assertEqual(events[3]["state"], "speaking")
        self.assertIn("audio_chunk", event_types)
        self.assertEqual(event_types[-2], "turn_complete")
        self.assertEqual(event_types[-1], "status")
        self.assertEqual(events[-1]["state"], "listening")

    def test_http_health_index_state_and_reset(self) -> None:
        fake_llm = GeminiClient(
            client=SimpleNamespace(
                models=SimpleNamespace(generate_content=lambda **kw: _text_resp("Hi"))
            )
        )
        app = create_app(db=self.db, llm_client=fake_llm)
        with TestClient(app) as client:
            health = client.get("/health")
            self.assertEqual(health.status_code, 200)
            self.assertEqual(health.json(), {"status": "ok"})

            index = client.get("/")
            self.assertEqual(index.status_code, 200)
            self.assertIn("UrbanCare Clinic", index.text)

            js_resp = client.get("/static/app.js")
            self.assertEqual(js_resp.status_code, 200)
            css_resp = client.get("/static/style.css")
            self.assertEqual(css_resp.status_code, 200)

            state = client.get("/api/state")
            self.assertEqual(state.status_code, 200)
            payload = state.json()
            self.assertEqual(len(payload["services"]), 5)
            self.assertEqual(len(payload["bookings"]), 4)
            self.assertEqual(payload["handoffs"], [])

            reset_resp = client.post("/api/reset", json={"session_id": "s1"})
            self.assertEqual(reset_resp.status_code, 200)
            self.assertEqual(reset_resp.json()["status"], "ok")

    def test_websocket_text_and_audio_turns_stream_events_and_latency(self) -> None:
        def fake_generate(*, model, contents, config=None):
            time.sleep(0.003)
            if isinstance(contents, list) and contents and getattr(contents[0], "inline_data", None):
                return _text_resp(
                    json.dumps(
                        {
                            "text": "Mujhe services ki list batao",
                            "language": "hinglish",
                            "is_unclear": False,
                            "confidence": 0.96,
                        }
                    )
                )
            last_content = contents[-1]
            has_fn_resp = any(
                getattr(p, "function_response", None) is not None
                for p in (getattr(last_content, "parts", None) or [])
            )
            if not has_fn_resp and len(contents) in (1, 3):
                return _fc_resp("list_services", {})
            return _text_resp("Hamare paas Haircut, Beard Trim, Facial, Dental Checkup aur Skin Consultation hain.")

        class FakeCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.text = text

            async def stream(self):
                await asyncio.sleep(0.003)
                yield {"type": "audio", "data": b"audio-bytes-0"}
                yield {"type": "audio", "data": b"audio-bytes-1"}

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        app = create_app(db=self.db, llm_client=fake_llm)

        with patch("app.tts.edge_tts.Communicate", FakeCommunicate):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/call/test-sess") as ws:
                    initial = ws.receive_json()
                    self.assertEqual(initial, {"type": "status", "state": "listening"})

                    # 1. Text turn
                    ws.send_json({"type": "text", "text": "List your services"})
                    text_events = []
                    while True:
                        ev = ws.receive_json()
                        text_events.append(ev)
                        if ev["type"] == "status" and ev["state"] == "listening":
                            break

                    types_list = [e["type"] for e in text_events]
                    self.assertIn("transcript", types_list)
                    self.assertIn("reply", types_list)
                    self.assertIn("audio_chunk", types_list)
                    self.assertIn("turn_complete", types_list)

                    audio_chunks = [e for e in text_events if e["type"] == "audio_chunk"]
                    self.assertEqual([c["seq"] for c in audio_chunks], [0, 1])
                    self.assertEqual(audio_chunks[0]["mime_type"], "audio/mpeg")
                    self.assertEqual(base64.b64decode(audio_chunks[0]["data_b64"]), b"audio-bytes-0")

                    tc_event = next(e for e in text_events if e["type"] == "turn_complete")
                    self.assertFalse(tc_event["handoff_triggered"])
                    self.assertGreater(tc_event["latency"]["llm_ms"], 0.0)
                    self.assertGreater(tc_event["latency"]["tts_first_audio_ms"], 0.0)

                    # 2. WAV audio turn
                    wav_b64 = base64.b64encode(_make_pcm_wav()).decode("ascii")
                    ws.send_json({"type": "audio", "data_b64": wav_b64, "mime_type": "audio/wav"})
                    audio_events = []
                    while True:
                        ev = ws.receive_json()
                        audio_events.append(ev)
                        if ev["type"] == "status" and ev["state"] == "listening":
                            break

                    tr_event = next(e for e in audio_events if e["type"] == "transcript")
                    self.assertEqual(tr_event["text"], "Mujhe services ki list batao")
                    self.assertEqual(tr_event["language"], "hinglish")
                    self.assertGreater(tr_event["stt_ms"], 0.0)

                    tc_audio = next(e for e in audio_events if e["type"] == "turn_complete")
                    lat = tc_audio["latency"]
                    self.assertGreater(lat["stt_ms"], 0.0)
                    self.assertGreater(lat["llm_ms"], 0.0)
                    self.assertGreater(lat["tts_first_audio_ms"], 0.0)
                    self.assertAlmostEqual(
                        lat["total_ms"],
                        round(lat["stt_ms"] + lat["llm_ms"] + lat["tts_first_audio_ms"], 4),
                        places=4,
                    )

    def test_websocket_barge_in_cancels_slow_tts_and_emits_interrupted(self) -> None:
        def fake_generate(*, model, contents, config=None):
            return _text_resp("First part of the answer. Second part should be interrupted.")

        class SlowCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.text = text

            async def stream(self):
                yield {"type": "audio", "data": b"first-chunk"}
                await asyncio.sleep(5.0)
                yield {"type": "audio", "data": b"never-sent-chunk"}

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        app = create_app(db=self.db, llm_client=fake_llm)

        with patch("app.tts.edge_tts.Communicate", SlowCommunicate):
            with TestClient(app) as client:
                with client.websocket_connect("/ws/call/barge-sess") as ws:
                    self.assertEqual(ws.receive_json(), {"type": "status", "state": "listening"})

                    t0 = time.perf_counter()
                    ws.send_json({"type": "text", "text": "Tell me everything about facials"})

                    seen_before_barge = []
                    while True:
                        ev = ws.receive_json()
                        seen_before_barge.append(ev)
                        if ev["type"] == "audio_chunk":
                            break

                    self.assertEqual(seen_before_barge[-1]["seq"], 0)
                    ws.send_json({"type": "barge_in"})

                    after_barge = []
                    while True:
                        ev = ws.receive_json()
                        after_barge.append(ev)
                        if ev["type"] == "status" and ev["state"] == "listening":
                            break

                    elapsed = time.perf_counter() - t0
                    self.assertLess(elapsed, 1.0)
                    after_types = [e["type"] for e in after_barge]
                    self.assertIn("interrupted", after_types)
                    self.assertNotIn("turn_complete", after_types)
                    self.assertFalse(
                        any(
                            e.get("type") == "audio_chunk" and e.get("seq", 0) > 0
                            for e in after_barge
                        )
                    )

    def test_no_duplicate_handoff_on_further_unclear_turns(self) -> None:
        fake_llm = GeminiClient(
            client=SimpleNamespace(
                models=SimpleNamespace(generate_content=lambda **kw: _text_resp("Unused"))
            )
        )
        agent = VoiceBookingAgent(BookingToolkit(self.db), llm_client=fake_llm)

        # Turn 1 unclear -> asks to repeat, no handoff yet
        r1 = agent.handle_turn("", is_unclear=True, language="hinglish")
        self.assertFalse(r1.handoff_triggered)
        self.assertIsNone(r1.handoff_id)
        self.assertEqual(len(self.db.list_handoffs()), 0)

        # Turn 2 unclear -> creates single handoff ticket
        r2 = agent.handle_turn("", is_unclear=True, language="hinglish")
        self.assertTrue(r2.handoff_triggered)
        self.assertIsNotNone(r2.handoff_id)
        self.assertEqual(len(r2.tool_calls), 1)
        self.assertEqual(len(self.db.list_handoffs()), 1)

        # Turn 3 unclear -> must reuse existing handoff_id without creating a duplicate row
        r3 = agent.handle_turn("", is_unclear=True, language="hinglish")
        self.assertTrue(r3.handoff_triggered)
        self.assertEqual(r3.handoff_id, r2.handoff_id)
        self.assertEqual(r3.tool_calls, [])
        self.assertIn(str(r2.handoff_id), r3.reply_text)
        self.assertEqual(len(self.db.list_handoffs()), 1)

        # After reset, a new session can create a fresh handoff if needed
        agent.reset()
        self.assertIsNone(agent.active_handoff_id)


if __name__ == "__main__":
    unittest.main()
