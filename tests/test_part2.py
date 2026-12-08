"""Offline unit tests for Part 2 (STT, Hinglish agent, streaming TTS, voice pipeline)."""

from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
from datetime import date, timedelta
import io
import json
import math
import os
from pathlib import Path
import struct
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from google.genai import types
import numpy as np

from app.agent import VoiceBookingAgent, infer_language, strip_markdown
from app.db import BookingDB
from app.llm import FALLBACK_MODEL, PRIMARY_MODEL, GeminiClient
from app.models import AgentTurnResult, STTResult, TurnLatency, VoiceTurnOutput
from app.stt import DEFAULT_STT_FALLBACK_MODEL, DEFAULT_STT_MODEL, transcribe_audio
from app.tools import BookingToolkit
from app.tts import VOICE_EN, VOICE_HI, select_voice, split_sentences, stream_tts_chunks, synthesize_speech
from app.voice_pipeline import VoiceCallSession, main as voice_pipeline_main


def _make_pcm_wav(duration_ms: int, amplitude: int = 0, sample_rate: int = 16000) -> bytes:
    """Create a mono 16-bit PCM WAV buffer with either silence (amplitude=0) or a sine tone."""
    n_frames = int(sample_rate * (duration_ms / 1000.0))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        if amplitude == 0 or n_frames == 0:
            wf.writeframes(b"\x00\x00" * n_frames)
        else:
            samples = bytearray()
            for i in range(n_frames):
                val = int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
                samples.extend(struct.pack("<h", val))
            wf.writeframes(bytes(samples))
    return buf.getvalue()


class _FakeAPIError(Exception):
    def __init__(self, code: int, status: str, message: str = "") -> None:
        super().__init__(f"{code} {status}: {message}")
        self.code = code
        self.status = status
        self.message = message


def _make_text_response(text: str) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        function_calls=None,
        candidates=[
            SimpleNamespace(
                content=types.Content(role="model", parts=[types.Part.from_text(text=text)])
            )
        ],
    )


def _make_fc_response(name: str, args: dict, call_id: str = "call-1") -> SimpleNamespace:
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


class TestPart2ModelsAndHelpers(unittest.TestCase):
    def test_part2_models(self) -> None:
        stt = STTResult(
            text="Kal 3 baje haircut chahiye",
            language="hinglish",
            is_unclear=False,
            confidence=0.93,
            duration_ms=1200.0,
        )
        self.assertEqual(stt.language, "hinglish")

        turn = AgentTurnResult(
            reply_text="Zaroor, main check karti hoon.",
            language="hinglish",
            tool_calls=[{"name": "check_availability", "status": "SUCCESS"}],
            needs_confirmation=False,
            handoff_triggered=False,
            handoff_id=None,
            llm_ms=42.5,
        )
        self.assertEqual(turn.llm_ms, 42.5)

        out = VoiceTurnOutput(
            transcript="Hello",
            reply_text="Hi there!",
            language="en",
            latency=TurnLatency(stt_ms=10.0, llm_ms=20.0, tts_first_audio_ms=30.0, total_ms=60.0),
        )
        self.assertEqual(out.audio_mime, "audio/mpeg")
        self.assertFalse(out.cancelled)

    def test_markdown_stripping_and_language_inference(self) -> None:
        raw = "### Available:\n* **Haircut** (30 mins) — ₹300\n1. Book now at [link](https://example.com)!"
        cleaned = strip_markdown(raw)
        self.assertNotIn("*", cleaned)
        self.assertNotIn("#", cleaned)
        self.assertNotIn("https://example.com", cleaned)
        self.assertIn("Haircut", cleaned)
        self.assertIn("link", cleaned)

        self.assertEqual(infer_language("Mujhe kal 3 baje haircut chahiye"), "hinglish")
        self.assertEqual(infer_language("नमस्ते मुझे हेयरकट बुक करना है"), "hi")
        self.assertEqual(infer_language("I would like to book a haircut tomorrow"), "en")

    def test_llm_client_timeout_429_fast_fail_and_503_retry(self) -> None:
        with patch("app.llm.genai.Client") as mock_client_cls, patch(
            "app.llm._load_gemini_api_key", return_value="fake-key"
        ):
            mock_client_cls.return_value = SimpleNamespace(models=SimpleNamespace())
            client = GeminiClient()
            client.get_client()
            _, kwargs = mock_client_cls.call_args
            self.assertEqual(kwargs["api_key"], "fake-key")
            self.assertEqual(kwargs["http_options"].timeout, 25_000)

        # 429 RESOURCE_EXHAUSTED fast-fails immediately to fallback model (no retry on primary).
        calls_429: list[str] = []

        def fake_gen_429(*, model, contents, config=None):
            calls_429.append(model)
            if model == PRIMARY_MODEL:
                raise _FakeAPIError(429, "RESOURCE_EXHAUSTED", "Daily quota reached")
            return _make_text_response("ok from fallback")

        client_429 = GeminiClient(
            retry_delay=0.0,
            max_503_retries=2,
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_gen_429)),
        )
        resp_429 = client_429.generate_content(contents="hi")
        self.assertEqual(resp_429.text, "ok from fallback")
        self.assertEqual(calls_429, [PRIMARY_MODEL, FALLBACK_MODEL])
        self.assertEqual(client_429.last_model_used, FALLBACK_MODEL)

        # 503 UNAVAILABLE retries on primary model and succeeds without fallback.
        calls_503: list[str] = []

        def fake_gen_503(*, model, contents, config=None):
            calls_503.append(model)
            if len(calls_503) < 3:
                raise _FakeAPIError(503, "UNAVAILABLE", "Temporary overload")
            return _make_text_response("recovered on primary")

        client_503 = GeminiClient(
            retry_delay=0.0,
            max_503_retries=2,
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_gen_503)),
        )
        resp_503 = client_503.generate_content(contents="hi")
        self.assertEqual(resp_503.text, "recovered on primary")
        self.assertEqual(calls_503, [PRIMARY_MODEL, PRIMARY_MODEL, PRIMARY_MODEL])


class TestPart2STT(unittest.TestCase):
    def test_silence_and_tiny_audio_skip_api_calls(self) -> None:
        api_called = False

        def fail_if_called(*args, **kwargs):
            nonlocal api_called
            api_called = True
            raise AssertionError("Gemini API must not be called for empty or silent audio")

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fail_if_called))
        )

        # Empty bytes
        res_empty = transcribe_audio(b"", "audio/wav", llm_client=fake_llm)
        self.assertTrue(res_empty.is_unclear)
        self.assertEqual(res_empty.language, "unknown")

        # 500ms pure silence WAV
        silent_wav = _make_pcm_wav(duration_ms=500, amplitude=0)
        res_silent = transcribe_audio(silent_wav, "audio/wav", llm_client=fake_llm)
        self.assertTrue(res_silent.is_unclear)
        self.assertEqual(res_silent.text, "")
        self.assertAlmostEqual(res_silent.duration_ms, 500.0, delta=5.0)

        # Clipped 50ms non-zero WAV (<150ms)
        clipped_wav = _make_pcm_wav(duration_ms=50, amplitude=10000)
        res_clipped = transcribe_audio(clipped_wav, "audio/wav", llm_client=fake_llm)
        self.assertTrue(res_clipped.is_unclear)
        self.assertFalse(api_called)

    def test_speech_wav_calls_gemini_and_parses_hinglish(self) -> None:
        speech_wav = _make_pcm_wav(duration_ms=500, amplitude=12000)
        captured = {}

        def fake_generate(*, model, contents, config=None):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return _make_text_response(
                json.dumps(
                    {
                        "text": "Mujhe kal 3 baje haircut chahiye",
                        "language": "hinglish",
                        "is_unclear": False,
                        "confidence": 0.94,
                    }
                )
            )

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STT_MODEL", None)
            res = transcribe_audio(speech_wav, "audio/wav", llm_client=fake_llm)
        self.assertFalse(res.is_unclear)
        self.assertEqual(res.language, "hinglish")
        self.assertEqual(res.text, "Mujhe kal 3 baje haircut chahiye")
        self.assertAlmostEqual(res.confidence, 0.94)
        self.assertAlmostEqual(res.duration_ms, 500.0, delta=5.0)
        self.assertEqual(captured["model"], DEFAULT_STT_MODEL)
        self.assertEqual(captured["config"].temperature, 0.0)
        self.assertEqual(captured["config"].thinking_config.thinking_budget, 0)

        # Verify STT_MODEL env var override works
        with patch.dict(os.environ, {"STT_MODEL": DEFAULT_STT_FALLBACK_MODEL}):
            transcribe_audio(speech_wav, "audio/wav", llm_client=fake_llm)
        self.assertEqual(captured["model"], DEFAULT_STT_FALLBACK_MODEL)

    def test_wav_silence_trimming_and_peak_normalization(self) -> None:
        sample_rate = 16000
        lead_silence = np.zeros(int(sample_rate * 0.8), dtype=np.int16)
        n_speech = int(sample_rate * 0.5)
        t = np.arange(n_speech, dtype=np.float32)
        speech_tone = (2000.0 * np.sin(2.0 * math.pi * 440.0 * t / sample_rate)).astype(np.int16)
        trail_silence = np.zeros(int(sample_rate * 0.8), dtype=np.int16)
        combined = np.concatenate([lead_silence, speech_tone, trail_silence])

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(combined.tobytes())
        padded_wav = buf.getvalue()

        sent_audio: dict[str, bytes] = {}

        def fake_generate(*, model, contents, config=None):
            sent_audio["bytes"] = contents[0].inline_data.data
            sent_audio["prompt"] = contents[1].text
            return _make_text_response(
                json.dumps(
                    {
                        "text": "Book a haircut",
                        "language": "en",
                        "is_unclear": False,
                        "confidence": 0.95,
                    }
                )
            )

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        res = transcribe_audio(
            padded_wav,
            "audio/wav",
            llm_client=fake_llm,
            context_hint="Which service would you like to book?",
        )
        self.assertFalse(res.is_unclear)
        self.assertIn("Which service would you like to book?", sent_audio["prompt"])
        self.assertIn("UrbanCare", sent_audio["prompt"])

        with wave.open(io.BytesIO(sent_audio["bytes"]), "rb") as out_wf:
            out_frames = out_wf.readframes(out_wf.getnframes())
            out_duration_ms = (out_wf.getnframes() / out_wf.getframerate()) * 1000.0
        out_samples = np.frombuffer(out_frames, dtype=np.int16).astype(np.float32) / 32768.0
        peak = float(np.max(np.abs(out_samples)))
        # 500ms tone + ~150ms padding on each end (~800ms), far shorter than original 2100ms
        self.assertLess(out_duration_ms, 1000.0)
        self.assertGreater(out_duration_ms, 650.0)
        self.assertAlmostEqual(peak, 0.85, delta=0.03)

    def test_48khz_wav_diagnostics_last_input_and_plain_text_fallback(self) -> None:
        wav_48k = _make_pcm_wav(duration_ms=600, amplitude=9000, sample_rate=48000)

        def fake_plain_text(*, model, contents, config=None):
            return _make_text_response("Hello I need a haircut")

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_plain_text))
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            diag_path = Path(tmp_dir) / "last_input.wav"
            from app import stt as stt_mod

            with self.assertLogs("app.stt", level="INFO") as logs, patch.object(
                stt_mod, "_save_last_input", side_effect=lambda b: diag_path.write_bytes(b)
            ):
                res = transcribe_audio(wav_48k, "audio/wav", llm_client=fake_llm)

            self.assertTrue(diag_path.exists())
            self.assertEqual(diag_path.read_bytes(), wav_48k)

        self.assertFalse(res.is_unclear)
        self.assertEqual(res.text, "Hello I need a haircut")
        self.assertAlmostEqual(res.duration_ms, 600.0, delta=5.0)
        joined_logs = "\n".join(logs.output)
        self.assertIn("sample_rate=48000 Hz", joined_logs)
        self.assertIn("rms=", joined_logs)
        self.assertIn("Gemini STT raw response:", joined_logs)

    def test_stt_api_error_is_logged_and_raised(self) -> None:
        wav_48k = _make_pcm_wav(duration_ms=400, amplitude=8000, sample_rate=48000)

        def fail_api(*, model, contents, config=None):
            raise RuntimeError("Network timeout in STT")

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fail_api))
        )
        with self.assertLogs("app.stt", level="ERROR") as err_logs:
            with self.assertRaises(RuntimeError):
                transcribe_audio(wav_48k, "audio/wav", llm_client=fake_llm)
        self.assertIn("Gemini STT API call failed", "\n".join(err_logs.output))


class TestPart2AgentAndPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp_dir.name) / "part2.db"
        self.db = BookingDB(db_path=self.db_path)
        self.toolkit = BookingToolkit(self.db)
        self.future_date = (date.today() + timedelta(days=3)).isoformat()

    def tearDown(self) -> None:
        self.db.close()
        self._tmp_dir.cleanup()

    def test_two_step_hinglish_booking_flow(self) -> None:
        # Mock Gemini turning:
        # Turn 1 -> calls create_booking(..., confirmed=False) -> gets NEEDS_CONFIRMATION -> asks caller in Hinglish (with accidental markdown)
        # Turn 2 -> user says "Haan confirm kar do" -> calls create_booking(..., confirmed=True) -> SUCCESS -> confirms in Hinglish
        stage = {"step": 0}

        def fake_generate(*, model, contents, config=None):
            stage["step"] += 1
            if stage["step"] == 1:
                return _make_fc_response(
                    "create_booking",
                    {
                        "customer_name": "Priya Sharma",
                        "phone": "9876501234",
                        "service_name": "Haircut",
                        "date_str": self.future_date,
                        "time_str": "15:00",
                        "confirmed": False,
                    },
                )
            if stage["step"] == 2:
                return _make_text_response(
                    f"**Confirm karein?** Priya Sharma ji ke liye {self.future_date} ko 15:00 baje Haircut book kar doon?"
                )
            if stage["step"] == 3:
                return _make_fc_response(
                    "create_booking",
                    {
                        "customer_name": "Priya Sharma",
                        "phone": "9876501234",
                        "service_name": "Haircut",
                        "date_str": self.future_date,
                        "time_str": "15:00",
                        "confirmed": True,
                    },
                    call_id="call-2",
                )
            return _make_text_response("Shukriya Priya ji, aapka Haircut confirm ho gaya hai!")

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        agent = VoiceBookingAgent(self.toolkit, llm_client=fake_llm)

        # Turn 1: asks for confirmation, must NOT mutate SQLite
        turn1 = agent.handle_turn(
            f"Mujhe {self.future_date} ko 3 baje Haircut book karna hai, mera naam Priya Sharma aur number 9876501234 hai"
        )
        self.assertTrue(turn1.needs_confirmation)
        self.assertEqual(turn1.language, "hinglish")
        self.assertNotIn("*", turn1.reply_text)
        self.assertEqual(turn1.tool_calls[0]["status"], "NEEDS_CONFIRMATION")
        self.assertEqual(len(self.db.list_bookings()), 4)

        # Turn 2: confirmation triggers confirmed=True and persists booking
        turn2 = agent.handle_turn("Haan confirm kar do")
        self.assertFalse(turn2.needs_confirmation)
        self.assertEqual(turn2.tool_calls[0]["status"], "SUCCESS")
        self.assertEqual(len(self.db.list_bookings()), 5)
        found = self.toolkit.lookup_bookings("9876501234")
        self.assertTrue(found.ok)
        self.assertEqual(found.data["bookings"][0]["customer_name"], "Priya Sharma")

    def test_two_consecutive_unclear_audio_turns_trigger_handoff(self) -> None:
        silent_wav = _make_pcm_wav(duration_ms=400, amplitude=0)

        class FakeCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.text = text
                self.voice = voice

            async def stream(self):
                yield {"type": "audio", "data": b"fake-mp3-chunk"}

        with patch("app.tts.edge_tts.Communicate", FakeCommunicate):
            session = VoiceCallSession(db=self.db)

            out1 = asyncio.run(session.process_audio_turn(silent_wav))
            self.assertTrue(out1.is_unclear)
            self.assertFalse(out1.handoff_triggered)
            self.assertEqual(len(self.db.list_handoffs()), 0)
            self.assertTrue(len(out1.audio_bytes) > 0)

            out2 = asyncio.run(session.process_audio_turn(silent_wav))
            self.assertTrue(out2.is_unclear)
            self.assertTrue(out2.handoff_triggered)
            self.assertEqual(out2.tool_calls[0]["name"], "handoff_to_human")
            self.assertEqual(out2.tool_calls[0]["status"], "HANDOFF_CREATED")

            handoffs = self.db.list_handoffs()
            self.assertEqual(len(handoffs), 1)
            self.assertIn("unclear", handoffs[0].reason.lower())

    def test_tts_voices_sentence_split_and_barge_in_cancellation(self) -> None:
        self.assertEqual(select_voice("en"), VOICE_EN)
        self.assertEqual(select_voice("hi"), VOICE_HI)
        self.assertEqual(select_voice("hinglish"), VOICE_HI)
        self.assertEqual(
            split_sentences("Haircut costs Rs. 300 at 10.30 AM. Should I confirm?"),
            ["Haircut costs Rs. 300 at 10.30 AM.", "Should I confirm?"],
        )

        synthesized_sentences: list[tuple[str, str]] = []

        class SlowFakeCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                synthesized_sentences.append((text, voice))
                self.text = text

            async def stream(self):
                yield {"type": "WordBoundary", "text": "skip"}
                yield {"type": "audio", "data": b"chunk-1-"}
                await asyncio.sleep(5.0)  # Simulated slow stream interrupted by barge-in
                yield {"type": "audio", "data": b"chunk-2-never-reached"}

        async def run_barge_in():
            cancel_event = asyncio.Event()
            received: list[tuple[bytes, float]] = []
            t0 = time.perf_counter()
            async for chunk, first_ms in stream_tts_chunks(
                "First sentence done. Second sentence should never start.",
                language="hinglish",
                cancel_event=cancel_event,
            ):
                received.append((chunk, first_ms))
                cancel_event.set()
            elapsed = time.perf_counter() - t0
            return received, elapsed

        with patch("app.tts.edge_tts.Communicate", SlowFakeCommunicate):
            received, elapsed = asyncio.run(run_barge_in())

        self.assertEqual(len(received), 1)
        self.assertEqual(received[0][0], b"chunk-1-")
        self.assertGreater(received[0][1], 0.0)
        self.assertLess(elapsed, 0.5)
        self.assertEqual(len(synthesized_sentences), 1)
        self.assertEqual(synthesized_sentences[0][1], VOICE_HI)

        # Verify synthesize_speech joins chunks cleanly when not cancelled
        class FastFakeCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.voice = voice

            async def stream(self):
                yield {"type": "audio", "data": b"a"}
                yield {"type": "audio", "data": b"b"}

        with patch("app.tts.edge_tts.Communicate", FastFakeCommunicate):
            audio, first_ms = asyncio.run(synthesize_speech("Hello. Welcome.", language="en"))
            self.assertEqual(audio, b"abab")
            self.assertGreater(first_ms, 0.0)

    def test_end_to_end_voice_call_session_latency_breakdown(self) -> None:
        speech_wav = _make_pcm_wav(duration_ms=500, amplitude=10000)

        def fake_generate(*, model, contents, config=None):
            time.sleep(0.004)
            # First call is STT (multimodal audio bytes in contents[0])
            if isinstance(contents, list) and contents and getattr(contents[0], "inline_data", None):
                return _make_text_response(
                    json.dumps(
                        {
                            "text": "What services do you offer?",
                            "language": "en",
                            "is_unclear": False,
                            "confidence": 0.98,
                        }
                    )
                )
            # Agent tool call -> list_services -> final reply
            if len(contents) == 1:
                return _make_fc_response("list_services", {})
            return _make_text_response(
                "We offer Haircut, Beard Trim, Facial, Dental Checkup, and Skin Consultation."
            )

        class DelayFakeCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.voice = voice

            async def stream(self):
                await asyncio.sleep(0.004)
                yield {"type": "audio", "data": b"tts-first-"}
                yield {"type": "audio", "data": b"tts-rest"}

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        with patch("app.tts.edge_tts.Communicate", DelayFakeCommunicate):
            session = VoiceCallSession(db=self.db, llm_client=fake_llm)
            out = asyncio.run(session.process_audio_turn(speech_wav))

        self.assertEqual(out.transcript, "What services do you offer?")
        self.assertEqual(out.language, "en")
        self.assertFalse(out.is_unclear)
        self.assertEqual(out.tool_calls[0]["name"], "list_services")
        self.assertEqual(out.audio_bytes, b"tts-first-tts-rest")
        self.assertFalse(out.cancelled)

        lat = out.latency
        self.assertGreater(lat.stt_ms, 0.0)
        self.assertGreater(lat.llm_ms, 0.0)
        self.assertGreater(lat.tts_first_audio_ms, 0.0)
        self.assertAlmostEqual(
            lat.total_ms,
            round(lat.stt_ms + lat.llm_ms + lat.tts_first_audio_ms, 4),
            places=4,
        )

    def test_voice_call_session_passes_context_hint_to_stt(self) -> None:
        speech_wav = _make_pcm_wav(duration_ms=400, amplitude=9000)
        stt_prompts: list[str] = []

        def fake_generate(*, model, contents, config=None):
            if isinstance(contents, list) and contents and getattr(contents[0], "inline_data", None):
                stt_prompts.append(contents[1].text)
                return _make_text_response(
                    json.dumps(
                        {
                            "text": "Mera naam Aarav hai",
                            "language": "hinglish",
                            "is_unclear": False,
                            "confidence": 0.92,
                        }
                    )
                )
            if len(contents) == 1:
                return _make_text_response("Aapka naam aur phone number bataiye?")
            return _make_text_response("Shukriya Aarav ji!")

        fake_llm = GeminiClient(
            client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
        )
        session = VoiceCallSession(db=self.db, llm_client=fake_llm)
        asyncio.run(session.process_text_turn("Haircut book karna hai", generate_audio=False))
        out = asyncio.run(session.process_audio_turn(speech_wav, generate_audio=False))
        self.assertEqual(out.transcript, "Mera naam Aarav hai")
        self.assertEqual(len(stt_prompts), 1)
        self.assertIn("Aapka naam aur phone number bataiye?", stt_prompts[0])

    def test_cli_smoke_entry_point_no_audio(self) -> None:
        fake_llm = GeminiClient(
            client=SimpleNamespace(
                models=SimpleNamespace(
                    generate_content=lambda *, model, contents, config=None: _make_text_response(
                        "Hello! We are open from 10 AM to 7 PM."
                    )
                )
            )
        )
        stdout_buf = io.StringIO()
        with patch("app.llm.get_default_llm_client", return_value=fake_llm), patch(
            "app.agent.get_default_llm_client", return_value=fake_llm
        ), redirect_stdout(stdout_buf):
            code = voice_pipeline_main(
                ["--text", "What are your hours?", "--no-audio", "--db-path", str(self.db_path)]
            )

        self.assertEqual(code, 0)
        output = stdout_buf.getvalue()
        self.assertIn("Reply:", output)
        self.assertIn("We are open from 10 AM to 7 PM.", output)
        self.assertIn("Latency:", output)
        self.assertIn("TTS first-byte 0.00 ms", output)


if __name__ == "__main__":
    unittest.main()
