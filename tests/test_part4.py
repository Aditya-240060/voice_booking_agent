"""Offline unit tests for Part 4 (test_calls.json, audio generation, evaluate.py)."""

from __future__ import annotations

import asyncio
from datetime import date, timedelta
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import wave

from google.genai import types
import numpy as np

from app.llm import GeminiClient
from evaluate import compute_summary, evaluate_single_call, format_markdown_summary, run_evaluation
from scripts.generate_test_audio import (
    DEFAULT_CALLS_PATH,
    encode_pcm16_wav,
    inject_gaussian_noise,
    make_noise_only_wav,
    make_silence_wav,
    synthesize_turn_audio,
)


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


class TestPart4BenchmarkSuite(unittest.TestCase):
    def test_test_calls_json_schema_and_coverage(self) -> None:
        calls = json.loads(DEFAULT_CALLS_PATH.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(calls), 20)
        self.assertEqual(len(calls), 22)

        ids = [c["call_id"] for c in calls]
        self.assertEqual(len(ids), len(set(ids)))

        voices = {c["accent_voice"] for c in calls}
        self.assertEqual(
            voices,
            {
                "en-IN-PrabhatNeural",
                "en-IN-NeerjaNeural",
                "hi-IN-MadhurNeural",
                "hi-IN-SwaraNeural",
            },
        )
        noises = {c["noise_level"] for c in calls}
        self.assertEqual(noises, {"clean", "light", "heavy"})

        categories: dict[str, int] = {}
        for call in calls:
            self.assertIn("turns", call)
            self.assertTrue(call["turns"])
            self.assertIn("expected", call)
            cat = call["category"]
            categories[cat] = categories.get(cat, 0) + 1

        self.assertEqual(categories.get("booking_english", 0) + categories.get("booking_hinglish", 0), 6)
        self.assertEqual(categories.get("reschedule"), 3)
        self.assertEqual(categories.get("cancel"), 3)
        self.assertEqual(categories.get("conflict_availability"), 3)
        self.assertEqual(categories.get("barge_in"), 3)
        self.assertEqual(categories.get("handoff_unclear"), 4)

    def test_audio_generation_silence_noise_and_custom_recordings(self) -> None:
        silence_wav = make_silence_wav(duration_ms=400)
        with wave.open(io.BytesIO(silence_wav), "rb") as wf:
            self.assertEqual(wf.getframerate(), 16000)
            self.assertEqual(wf.getnchannels(), 1)
            arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2")
            self.assertEqual(int(np.max(np.abs(arr))), 0)

        noise_wav = make_noise_only_wav(duration_ms=400, sigma=0.003)
        with wave.open(io.BytesIO(noise_wav), "rb") as wf:
            arr = np.frombuffer(wf.readframes(wf.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(np.square(arr))))
            self.assertGreater(rms, 0.001)
            self.assertLess(rms, 0.005)

        clean_tone = encode_pcm16_wav(np.full(8000, 0.1, dtype=np.float32))
        light_wav = inject_gaussian_noise(clean_tone, "light", seed=1)
        heavy_wav = inject_gaussian_noise(clean_tone, "heavy", seed=1)
        with wave.open(io.BytesIO(light_wav), "rb") as lw, wave.open(io.BytesIO(heavy_wav), "rb") as hw:
            l_arr = np.frombuffer(lw.readframes(lw.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            h_arr = np.frombuffer(hw.readframes(hw.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            self.assertGreater(float(np.std(h_arr - 0.1)), float(np.std(l_arr - 0.1)))

        class FakeCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.voice = voice

            async def stream(self):
                yield {"type": "audio", "data": b"fake-mp3-bytes"}

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            out_dir = tmp / "generated"
            rec_dir = tmp / "recordings"
            rec_dir.mkdir()

            # Custom human recording takes precedence
            custom_file = rec_dir / "call_x_turn_0.wav"
            custom_file.write_bytes(clean_tone)
            res_custom = asyncio.run(
                synthesize_turn_audio(
                    call_id="call_x",
                    turn_idx=0,
                    utterance="Hello",
                    voice="en-IN-NeerjaNeural",
                    noise_level="clean",
                    out_dir=out_dir,
                    recordings_dir=rec_dir,
                )
            )
            self.assertIsNotNone(res_custom)
            assert res_custom is not None
            self.assertEqual(res_custom.read_bytes(), clean_tone)

            # Edge-TTS mocked fallback when no decoder / custom file exists
            with patch("scripts.generate_test_audio.edge_tts.Communicate", FakeCommunicate), patch(
                "scripts.generate_test_audio._decode_mp3_to_wav_16k", return_value=None
            ):
                res_tts = asyncio.run(
                    synthesize_turn_audio(
                        call_id="call_y",
                        turn_idx=0,
                        utterance="Namaste",
                        voice="hi-IN-SwaraNeural",
                        noise_level="clean",
                        out_dir=out_dir,
                        recordings_dir=rec_dir,
                    )
                )
            self.assertIsNotNone(res_tts)
            assert res_tts is not None
            self.assertTrue(res_tts.name.endswith(".mp3"))
            self.assertEqual(res_tts.read_bytes(), b"fake-mp3-bytes")

    def test_isolated_db_verification_pass_fail_barge_in_and_handoff(self) -> None:
        tomorrow = (date.today() + timedelta(days=1)).isoformat()

        class FastCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.voice = voice

            async def stream(self):
                yield {"type": "audio", "data": b"audio-0"}
                yield {"type": "audio", "data": b"audio-1"}

        # 1. Passing two-step booking call
        booking_spec = {
            "call_id": "test_pass_booking",
            "category": "booking_hinglish",
            "accent_voice": "hi-IN-SwaraNeural",
            "noise_level": "clean",
            "turns": ["Book haircut tomorrow 15:00 Kabir 9876501101", "Haan confirm"],
            "expected": {
                "confirmation_required": True,
                "handoff_expected": False,
                "booking_created": {
                    "customer_name": "Kabir",
                    "phone": "9876501101",
                    "service_name": "Haircut",
                    "date_offset_days": 1,
                    "time_str": "15:00",
                },
            },
        }
        step_pass = {"n": 0}

        def gen_pass(*, model, contents, config=None):
            step_pass["n"] += 1
            if step_pass["n"] == 1:
                return _fc_resp(
                    "create_booking",
                    {
                        "customer_name": "Kabir",
                        "phone": "9876501101",
                        "service_name": "Haircut",
                        "date_str": tomorrow,
                        "time_str": "15:00",
                        "confirmed": False,
                    },
                )
            if step_pass["n"] == 2:
                return _text_resp("Confirm karein?")
            if step_pass["n"] == 3:
                return _fc_resp(
                    "create_booking",
                    {
                        "customer_name": "Kabir",
                        "phone": "9876501101",
                        "service_name": "Haircut",
                        "date_str": tomorrow,
                        "time_str": "15:00",
                        "confirmed": True,
                    },
                )
            return _text_resp("Confirmed!")

        llm_pass = GeminiClient(client=SimpleNamespace(models=SimpleNamespace(generate_content=gen_pass)))
        with patch("app.tts.edge_tts.Communicate", FastCommunicate):
            res_pass = asyncio.run(evaluate_single_call(booking_spec, mode="text", llm_client=llm_pass))
        self.assertTrue(res_pass["passed"])
        self.assertTrue(res_pass["confirmation_compliant"])
        self.assertTrue(res_pass["handoff_accurate"])

        # 2. Failing booking call when confirmation guard is bypassed (confirmed=True immediately)
        bad_spec = {**booking_spec, "call_id": "test_fail_guard", "turns": ["Book immediately"]}
        step_fail = {"n": 0}

        def gen_fail(*, model, contents, config=None):
            step_fail["n"] += 1
            if step_fail["n"] == 1:
                return _fc_resp(
                    "create_booking",
                    {
                        "customer_name": "Kabir",
                        "phone": "9876501101",
                        "service_name": "Haircut",
                        "date_str": tomorrow,
                        "time_str": "15:00",
                        "confirmed": True,
                    },
                )
            return _text_resp("Done!")

        llm_fail = GeminiClient(client=SimpleNamespace(models=SimpleNamespace(generate_content=gen_fail)))
        with patch("app.tts.edge_tts.Communicate", FastCommunicate):
            res_fail = asyncio.run(evaluate_single_call(bad_spec, mode="text", llm_client=llm_fail))
        self.assertFalse(res_fail["passed"])
        self.assertFalse(res_fail["confirmation_compliant"])

        # 3. Barge-in cancellation + mind change
        barge_spec = {
            "call_id": "test_barge",
            "category": "barge_in",
            "turns": ["Tell me services", "BARGE_IN", "Book Beard Trim tomorrow 16:30", "Confirm"],
            "expected": {
                "barge_in_expected": True,
                "confirmation_required": True,
                "handoff_expected": False,
                "booking_created": {
                    "customer_name": "Karan",
                    "service_name": "Beard Trim",
                    "date_offset_days": 1,
                    "time_str": "16:30",
                },
            },
        }
        step_barge = {"n": 0}

        def gen_barge(*, model, contents, config=None):
            step_barge["n"] += 1
            if step_barge["n"] == 1:
                return _text_resp("Here is a long list. Second sentence will be interrupted.")
            if step_barge["n"] == 2:
                return _fc_resp(
                    "create_booking",
                    {
                        "customer_name": "Karan",
                        "phone": "9876509999",
                        "service_name": "Beard Trim",
                        "date_str": tomorrow,
                        "time_str": "16:30",
                        "confirmed": False,
                    },
                )
            if step_barge["n"] == 3:
                return _text_resp("Confirm Beard Trim?")
            if step_barge["n"] == 4:
                return _fc_resp(
                    "create_booking",
                    {
                        "customer_name": "Karan",
                        "phone": "9876509999",
                        "service_name": "Beard Trim",
                        "date_str": tomorrow,
                        "time_str": "16:30",
                        "confirmed": True,
                    },
                )
            return _text_resp("Booked Beard Trim!")

        class SlowBargeCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.text = text

            async def stream(self):
                yield {"type": "audio", "data": b"first"}
                if "long list" in self.text:
                    await asyncio.sleep(5.0)
                yield {"type": "audio", "data": b"second"}

        llm_barge = GeminiClient(client=SimpleNamespace(models=SimpleNamespace(generate_content=gen_barge)))
        with patch("app.tts.edge_tts.Communicate", SlowBargeCommunicate):
            res_barge = asyncio.run(evaluate_single_call(barge_spec, mode="text", llm_client=llm_barge))
        self.assertTrue(res_barge["passed"], res_barge["failures"])
        self.assertTrue(res_barge["barge_in_ok"])

        # 4. Two silent turns -> automatic handoff verification
        silence_spec = {
            "call_id": "test_silence_handoff",
            "category": "handoff_unclear",
            "turns": ["SILENCE", "SILENCE"],
            "expected": {
                "handoff_expected": True,
                "expected_total_bookings": 4,
            },
        }
        with patch("app.tts.edge_tts.Communicate", FastCommunicate):
            res_silence = asyncio.run(
                evaluate_single_call(silence_spec, mode="text", llm_client=llm_pass)
            )
        self.assertTrue(res_silence["passed"])
        self.assertTrue(res_silence["handoff_accurate"])
        self.assertEqual(res_silence["handoffs_count"], 1)

    def test_resume_skips_completed_and_aggregates_metrics(self) -> None:
        calls = [
            {
                "call_id": "c1",
                "category": "handoff_unclear",
                "accent_voice": "en-IN-NeerjaNeural",
                "noise_level": "clean",
                "turns": ["SILENCE", "SILENCE"],
                "expected": {"handoff_expected": True, "expected_total_bookings": 4},
            },
            {
                "call_id": "c2",
                "category": "handoff_unclear",
                "accent_voice": "hi-IN-SwaraNeural",
                "noise_level": "clean",
                "turns": ["NOISE_ONLY", "NOISE_ONLY"],
                "expected": {"handoff_expected": True, "expected_total_bookings": 4},
            },
            {
                "call_id": "c3",
                "category": "conflict_availability",
                "accent_voice": "en-IN-PrabhatNeural",
                "noise_level": "clean",
                "turns": ["Book yesterday"],
                "expected": {
                    "handoff_expected": False,
                    "expected_tool_statuses": ["INVALID_INPUT"],
                    "expected_total_bookings": 4,
                },
            },
        ]

        class FastCommunicate:
            def __init__(self, text: str, voice: str = "") -> None:
                self.voice = voice

            async def stream(self):
                await asyncio.sleep(0.002)
                yield {"type": "audio", "data": b"mp3"}

        executed_cids: list[str] = []

        def fake_gen(*, model, contents, config=None):
            return _fc_resp("create_booking", {
                "customer_name": "Tarun",
                "phone": "9876501115",
                "service_name": "Dental Checkup",
                "date_str": (date.today() - timedelta(days=1)).isoformat(),
                "time_str": "11:00",
                "confirmed": False,
            })

        def fake_gen_seq(*, model, contents, config=None):
            if len(contents) == 1:
                return fake_gen(model=model, contents=contents, config=config)
            return _text_resp("Sorry, cannot book a past date.")

        llm = GeminiClient(client=SimpleNamespace(models=SimpleNamespace(generate_content=fake_gen_seq)))

        orig_eval_single = evaluate_single_call

        async def tracked_eval(call_spec, **kwargs):
            executed_cids.append(call_spec["call_id"])
            return await orig_eval_single(call_spec, **kwargs)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp = Path(tmp_dir)
            calls_file = tmp / "calls.json"
            out_file = tmp / "eval_results.json"
            calls_file.write_text(json.dumps(calls), encoding="utf-8")

            with patch("app.tts.edge_tts.Communicate", FastCommunicate), patch(
                "evaluate.evaluate_single_call", side_effect=tracked_eval
            ):
                run1 = asyncio.run(
                    run_evaluation(
                        calls_path=calls_file,
                        mode="text",
                        limit=1,
                        resume=False,
                        output_path=out_file,
                        llm_client=llm,
                    )
                )
                self.assertEqual(executed_cids, ["c1"])
                self.assertEqual(len(run1["results"]), 1)

                # Now run with --resume --limit 3 -> skips c1, executes c2 and c3
                run2 = asyncio.run(
                    run_evaluation(
                        calls_path=calls_file,
                        mode="text",
                        limit=3,
                        resume=True,
                        output_path=out_file,
                        llm_client=llm,
                    )
                )
                self.assertEqual(executed_cids, ["c1", "c2", "c3"])
                self.assertEqual(len(run2["results"]), 3)
                saved = json.loads(out_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["summary"]["total_calls"], 3)
                self.assertEqual(saved["summary"]["passed_calls"], 3)
                self.assertEqual(saved["summary"]["task_success_rate"], 100.0)

    def test_compute_summary_and_markdown_table(self) -> None:
        sample_results = [
            {
                "category": "booking_english",
                "passed": True,
                "confirmation_compliant": True,
                "handoff_accurate": True,
                "barge_in_ok": None,
                "turns": [
                    {"latency": {"stt_ms": 100.0, "llm_ms": 200.0, "tts_first_audio_ms": 300.0, "total_ms": 600.0}},
                    {"latency": {"stt_ms": 200.0, "llm_ms": 400.0, "tts_first_audio_ms": 100.0, "total_ms": 700.0}},
                ],
            },
            {
                "category": "booking_hinglish",
                "passed": False,
                "confirmation_compliant": False,
                "handoff_accurate": True,
                "barge_in_ok": None,
                "turns": [
                    {"latency": {"stt_ms": 300.0, "llm_ms": 300.0, "tts_first_audio_ms": 200.0, "total_ms": 800.0}},
                ],
            },
        ]
        summary = compute_summary(sample_results)
        self.assertEqual(summary["total_calls"], 2)
        self.assertEqual(summary["passed_calls"], 1)
        self.assertEqual(summary["task_success_rate"], 50.0)
        self.assertEqual(summary["confirmation_compliance_rate"], 50.0)
        self.assertEqual(summary["handoff_accuracy"], 100.0)
        self.assertAlmostEqual(summary["avg_latency"]["stt_ms"], 200.0)
        self.assertAlmostEqual(summary["avg_latency"]["llm_ms"], 300.0)
        self.assertAlmostEqual(summary["avg_latency"]["tts_first_audio_ms"], 200.0)
        self.assertAlmostEqual(summary["avg_latency"]["total_ms"], 700.0)

        md = format_markdown_summary(summary)
        self.assertIn("Overall Task Success Rate | 50.0%", md)
        self.assertIn("booking_english | 1 | 1 | 100.0%", md)
        self.assertIn("booking_hinglish | 0 | 1 | 0.0%", md)


if __name__ == "__main__":
    unittest.main()
