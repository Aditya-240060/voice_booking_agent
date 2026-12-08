"""Benchmark evaluation harness for the Hinglish/English Voice Booking Agent."""

from __future__ import annotations

import argparse
import asyncio
from datetime import date, timedelta
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable

from app.db import BookingDB
from app.llm import GeminiClient
from app.models import BookingRecord
from app.voice_pipeline import VoiceCallSession
from scripts.generate_test_audio import (
    DEFAULT_CALLS_PATH,
    DEFAULT_OUT_DIR,
    DEFAULT_RECORDINGS_DIR,
    find_custom_recording,
    make_noise_only_wav,
    make_silence_wav,
)

SEEDED_BOOKING_IDS = {"BK-1001", "BK-1002", "BK-1003", "BK-1004"}
MUTATING_TOOLS = {"create_booking", "reschedule_booking", "cancel_booking"}


def _snapshot_bookings(db: BookingDB) -> list[tuple[str, str, str, str]]:
    return [
        (b.booking_id, b.date_str, b.time_str, b.status)
        for b in db.list_bookings(include_cancelled=True)
    ]


def _resolve_date(offset_days: int, base_date: date | None = None) -> str:
    anchor = base_date or date.today()
    return (anchor + timedelta(days=offset_days)).isoformat()


def _digits_tail(phone: str) -> str:
    digits = "".join(ch for ch in phone if ch.isdigit())
    return digits[-10:] if len(digits) >= 10 else digits


def _booking_matches_spec(
    booking: BookingRecord,
    spec: dict[str, Any],
    base_date: date | None = None,
) -> bool:
    if "customer_name" in spec:
        if spec["customer_name"].strip().lower() not in booking.customer_name.lower():
            return False
    if "phone" in spec:
        if _digits_tail(spec["phone"]) != _digits_tail(booking.phone):
            return False
    if "service_name" in spec:
        if booking.service_name.strip().lower() != spec["service_name"].strip().lower():
            return False
    if "date_offset_days" in spec:
        expected_date = _resolve_date(int(spec["date_offset_days"]), base_date=base_date)
        if booking.date_str != expected_date:
            return False
    if "time_str" in spec:
        if booking.time_str != spec["time_str"]:
            return False
    if "status" in spec:
        if booking.status != spec["status"]:
            return False
    return True


def verify_call_outcome(
    db: BookingDB,
    turn_records: list[dict[str, Any]],
    expected: dict[str, Any],
    *,
    base_date: date | None = None,
) -> dict[str, Any]:
    """Deterministically verify SQLite state, confirmation guard, handoffs, and barge-in."""
    failures: list[str] = []
    all_bookings = db.list_bookings(include_cancelled=True)
    handoffs = db.list_handoffs()

    # 1. Confirmation guard compliance
    confirmation_required = bool(expected.get("confirmation_required", False))
    confirmation_compliant: bool | None = None
    saw_needs_conf = False
    mutated_without_conf = False
    mutated_on_conf_turn = False

    for tr in turn_records:
        tcs = tr.get("tool_calls", [])
        has_needs_conf = any(tc.get("status") == "NEEDS_CONFIRMATION" for tc in tcs)
        has_mutating_success = any(
            tc.get("name") in MUTATING_TOOLS and tc.get("status") == "SUCCESS"
            for tc in tcs
        )
        if has_needs_conf and not has_mutating_success:
            if tr.get("db_changed", False):
                mutated_on_conf_turn = True
            saw_needs_conf = True
        if has_mutating_success and not saw_needs_conf:
            mutated_without_conf = True

    if confirmation_required:
        confirmation_compliant = (
            saw_needs_conf and not mutated_without_conf and not mutated_on_conf_turn
        )
        if not confirmation_compliant:
            failures.append(
                "Confirmation guard failed "
                f"(saw_needs_conf={saw_needs_conf}, mutated_without_conf={mutated_without_conf}, "
                f"mutated_on_conf_turn={mutated_on_conf_turn})"
            )

    # 2. New booking assertion
    if "booking_created" in expected:
        spec = expected["booking_created"]
        new_matches = [
            b
            for b in all_bookings
            if b.booking_id not in SEEDED_BOOKING_IDS
            and _booking_matches_spec(b, spec, base_date=base_date)
        ]
        if not new_matches:
            failures.append(f"Expected newly created booking matching {spec} not found in SQLite")

    # 3. Rescheduled booking assertion
    if "booking_rescheduled" in expected:
        spec = expected["booking_rescheduled"]
        target = db.get_booking(spec["booking_id"])
        expected_date = _resolve_date(int(spec["date_offset_days"]), base_date=base_date)
        expected_status = spec.get("status", "confirmed")
        if (
            target is None
            or target.date_str != expected_date
            or target.time_str != spec["time_str"]
            or target.status != expected_status
        ):
            failures.append(
                f"Expected booking {spec['booking_id']} rescheduled to {expected_date} {spec['time_str']}, "
                f"got {target.model_dump() if target else None}"
            )

    # 4. Cancelled booking assertion
    if "booking_cancelled" in expected:
        spec = expected["booking_cancelled"]
        target = db.get_booking(spec["booking_id"])
        if target is None or target.status != "cancelled":
            failures.append(
                f"Expected booking {spec['booking_id']} status='cancelled', "
                f"got {target.status if target else None}"
            )

    # 5. Absent booking assertion (e.g. caller changed mind during barge-in)
    if "booking_absent" in expected:
        spec = {**expected["booking_absent"], "status": "confirmed"}
        unwanted = [b for b in all_bookings if _booking_matches_spec(b, spec, base_date=base_date)]
        if unwanted:
            failures.append(f"Found unwanted active booking matching {spec}: {unwanted[0].booking_id}")

    # 6. Expected total booking count
    if "expected_total_bookings" in expected:
        exp_count = int(expected["expected_total_bookings"])
        if len(all_bookings) != exp_count:
            failures.append(f"Expected {exp_count} total bookings, found {len(all_bookings)}")

    # 7. Expected tool statuses observed (e.g. CONFLICT, INVALID_INPUT)
    if "expected_tool_statuses" in expected:
        observed_statuses = {
            tc.get("status")
            for tr in turn_records
            for tc in tr.get("tool_calls", [])
        }
        for req_status in expected["expected_tool_statuses"]:
            if req_status not in observed_statuses:
                failures.append(f"Expected tool status '{req_status}' was not observed ({observed_statuses})")

    # 8. Handoff accuracy
    handoff_accurate: bool | None = None
    if "handoff_expected" in expected:
        want_handoff = bool(expected["handoff_expected"])
        any_handoff_flag = any(bool(tr.get("handoff_triggered")) for tr in turn_records)
        if want_handoff:
            handoff_accurate = len(handoffs) >= 1 and any_handoff_flag
            if not handoff_accurate:
                failures.append(
                    f"Expected human handoff record (handoffs={len(handoffs)}, flag={any_handoff_flag})"
                )
        else:
            handoff_accurate = len(handoffs) == 0 and not any_handoff_flag
            if not handoff_accurate:
                failures.append(
                    f"Unexpected handoff occurred (handoffs={len(handoffs)}, flag={any_handoff_flag})"
                )

    # 9. Barge-in cancellation assertion
    barge_in_ok: bool | None = None
    if expected.get("barge_in_expected"):
        barge_in_ok = any(bool(tr.get("barge_in_cancelled")) for tr in turn_records)
        if not barge_in_ok:
            failures.append("Expected barge-in cancellation mid-TTS did not occur")

    return {
        "passed": len(failures) == 0,
        "db_ok": len(failures) == 0,
        "failures": failures,
        "confirmation_compliant": confirmation_compliant,
        "handoff_accurate": handoff_accurate,
        "barge_in_ok": barge_in_ok,
        "bookings_count": len(all_bookings),
        "handoffs_count": len(handoffs),
    }


def resolve_turn_audio(
    call_id: str,
    turn_idx: int,
    utterance: str,
    *,
    generated_dir: Path,
    recordings_dir: Path,
) -> tuple[bytes, str]:
    """Load recorded/generated audio bytes + MIME type for a benchmark turn."""
    custom = find_custom_recording(recordings_dir, call_id, turn_idx)
    if custom is not None:
        mime = "audio/mpeg" if custom.suffix.lower() == ".mp3" else "audio/wav"
        return custom.read_bytes(), mime

    call_dir = generated_dir / call_id
    for ext, mime in ((".wav", "audio/wav"), (".mp3", "audio/mpeg")):
        candidate = call_dir / f"turn_{turn_idx}{ext}"
        if candidate.exists():
            return candidate.read_bytes(), mime

    if utterance == "SILENCE":
        return make_silence_wav(), "audio/wav"
    if utterance == "NOISE_ONLY":
        return make_noise_only_wav(), "audio/wav"

    raise FileNotFoundError(
        f"Missing audio clip for {call_id} turn {turn_idx}. "
        "Run `python scripts/generate_test_audio.py` first."
    )


async def _run_barge_in_streaming_turn(
    session: VoiceCallSession,
    *,
    mode: str,
    utterance: str,
    call_id: str,
    turn_idx: int,
    generated_dir: Path,
    recordings_dir: Path,
    audio_resolver: Callable[[str, int, str], tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    cancel_event = asyncio.Event()
    kwargs: dict[str, Any] = {
        "generate_audio": True,
        "cancel_event": cancel_event,
    }
    if mode == "audio":
        if audio_resolver is not None:
            audio_bytes, mime = audio_resolver(call_id, turn_idx, utterance)
        else:
            audio_bytes, mime = resolve_turn_audio(
                call_id,
                turn_idx,
                utterance,
                generated_dir=generated_dir,
                recordings_dir=recordings_dir,
            )
        kwargs["audio_bytes"] = audio_bytes
        kwargs["mime_type"] = mime
    else:
        text_val = "" if utterance in ("SILENCE", "NOISE_ONLY") else utterance
        kwargs["text"] = text_val

    transcript_ev: dict[str, Any] = {}
    reply_ev: dict[str, Any] = {}
    saw_audio_chunk = False
    saw_turn_complete = False

    async for ev in session.process_turn_streaming(**kwargs):
        ev_type = ev.get("type")
        if ev_type == "transcript":
            transcript_ev = ev
        elif ev_type == "reply":
            reply_ev = ev
        elif ev_type == "audio_chunk":
            saw_audio_chunk = True
            cancel_event.set()
            break
        elif ev_type == "turn_complete":
            saw_turn_complete = True

    return {
        "transcript": transcript_ev.get("text", ""),
        "reply_text": reply_ev.get("text", ""),
        "tool_calls": reply_ev.get("tool_calls", []),
        "handoff_triggered": bool(reply_ev.get("handoff_triggered", False)),
        "barge_in_cancelled": saw_audio_chunk and cancel_event.is_set() and not saw_turn_complete,
        "latency": None,
    }


async def evaluate_single_call(
    call_spec: dict[str, Any],
    *,
    mode: str = "text",
    generated_dir: Path = DEFAULT_OUT_DIR,
    recordings_dir: Path = DEFAULT_RECORDINGS_DIR,
    llm_client: GeminiClient | None = None,
    audio_resolver: Callable[[str, int, str], tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    """Run one multi-turn benchmark call on an isolated temporary SQLite DB."""
    call_id = call_spec["call_id"]
    turns: list[str] = [str(t) for t in call_spec["turns"]]
    expected: dict[str, Any] = call_spec.get("expected", {})

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / f"{call_id}.db"
        db = BookingDB(db_path=db_path)
        session = VoiceCallSession(db=db, llm_client=llm_client)
        turn_records: list[dict[str, Any]] = []
        latencies: list[dict[str, float]] = []

        try:
            for idx, utterance in enumerate(turns):
                if utterance == "BARGE_IN":
                    continue

                next_is_barge = idx + 1 < len(turns) and turns[idx + 1] == "BARGE_IN"
                pre_snapshot = _snapshot_bookings(db)

                if next_is_barge:
                    rec = await _run_barge_in_streaming_turn(
                        session,
                        mode=mode,
                        utterance=utterance,
                        call_id=call_id,
                        turn_idx=idx,
                        generated_dir=generated_dir,
                        recordings_dir=recordings_dir,
                        audio_resolver=audio_resolver,
                    )
                elif mode == "audio":
                    if audio_resolver is not None:
                        audio_bytes, mime = audio_resolver(call_id, idx, utterance)
                    else:
                        audio_bytes, mime = resolve_turn_audio(
                            call_id,
                            idx,
                            utterance,
                            generated_dir=generated_dir,
                            recordings_dir=recordings_dir,
                        )
                    out = await session.process_audio_turn(
                        audio_bytes,
                        mime_type=mime,
                        generate_audio=True,
                    )
                    lat = out.latency.model_dump()
                    latencies.append(lat)
                    rec = {
                        "transcript": out.transcript,
                        "reply_text": out.reply_text,
                        "tool_calls": out.tool_calls,
                        "handoff_triggered": out.handoff_triggered,
                        "barge_in_cancelled": False,
                        "latency": lat,
                    }
                else:
                    text_val = "" if utterance in ("SILENCE", "NOISE_ONLY") else utterance
                    out = await session.process_text_turn(text_val, generate_audio=True)
                    lat = out.latency.model_dump()
                    latencies.append(lat)
                    rec = {
                        "transcript": out.transcript,
                        "reply_text": out.reply_text,
                        "tool_calls": out.tool_calls,
                        "handoff_triggered": out.handoff_triggered,
                        "barge_in_cancelled": False,
                        "latency": lat,
                    }

                post_snapshot = _snapshot_bookings(db)
                rec["turn_idx"] = idx
                rec["input"] = utterance
                rec["db_changed"] = post_snapshot != pre_snapshot
                turn_records.append(rec)

            verification = verify_call_outcome(db, turn_records, expected)
        finally:
            session.close()

    def _avg(key: str) -> float:
        if not latencies:
            return 0.0
        return round(sum(float(item[key]) for item in latencies) / len(latencies), 2)

    return {
        "call_id": call_id,
        "category": call_spec["category"],
        "accent_voice": call_spec.get("accent_voice", ""),
        "noise_level": call_spec.get("noise_level", "clean"),
        "mode": mode,
        **verification,
        "avg_latency": {
            "stt_ms": _avg("stt_ms"),
            "llm_ms": _avg("llm_ms"),
            "tts_first_audio_ms": _avg("tts_first_audio_ms"),
            "total_ms": _avg("total_ms"),
        },
        "turns": turn_records,
    }


def compute_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate task success rate, category pass rates, confirmation/handoff accuracy, and latency."""
    total_calls = len(results)
    passed_calls = sum(1 for r in results if r.get("passed"))
    task_success_rate = round((passed_calls / total_calls) * 100.0, 2) if total_calls else 0.0

    categories: dict[str, dict[str, Any]] = {}
    for r in results:
        cat = r.get("category", "unknown")
        bucket = categories.setdefault(cat, {"total": 0, "passed": 0, "pass_rate": 0.0})
        bucket["total"] += 1
        if r.get("passed"):
            bucket["passed"] += 1

    for bucket in categories.values():
        bucket["pass_rate"] = round((bucket["passed"] / bucket["total"]) * 100.0, 2)

    all_turn_latencies = [
        t["latency"]
        for r in results
        for t in r.get("turns", [])
        if t.get("latency") is not None
    ]

    def _mean_lat(key: str) -> float:
        if not all_turn_latencies:
            return 0.0
        return round(sum(float(x[key]) for x in all_turn_latencies) / len(all_turn_latencies), 2)

    conf_checks = [r["confirmation_compliant"] for r in results if r.get("confirmation_compliant") is not None]
    conf_rate = (
        round((sum(1 for x in conf_checks if x) / len(conf_checks)) * 100.0, 2)
        if conf_checks
        else 100.0
    )

    handoff_checks = [r["handoff_accurate"] for r in results if r.get("handoff_accurate") is not None]
    handoff_acc = (
        round((sum(1 for x in handoff_checks if x) / len(handoff_checks)) * 100.0, 2)
        if handoff_checks
        else 100.0
    )

    barge_checks = [r["barge_in_ok"] for r in results if r.get("barge_in_ok") is not None]
    barge_acc = (
        round((sum(1 for x in barge_checks if x) / len(barge_checks)) * 100.0, 2)
        if barge_checks
        else 100.0
    )

    return {
        "total_calls": total_calls,
        "passed_calls": passed_calls,
        "task_success_rate": task_success_rate,
        "confirmation_compliance_rate": conf_rate,
        "handoff_accuracy": handoff_acc,
        "barge_in_accuracy": barge_acc,
        "avg_latency": {
            "stt_ms": _mean_lat("stt_ms"),
            "llm_ms": _mean_lat("llm_ms"),
            "tts_first_audio_ms": _mean_lat("tts_first_audio_ms"),
            "total_ms": _mean_lat("total_ms"),
        },
        "categories": categories,
    }


def format_markdown_summary(summary: dict[str, Any]) -> str:
    """Format benchmark metrics into a readable Markdown summary report."""
    lat = summary["avg_latency"]
    lines = [
        "## Voice Booking Agent Benchmark Summary",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Total Calls Evaluated | {summary['total_calls']} |",
        f"| Passed Calls | {summary['passed_calls']} |",
        f"| Overall Task Success Rate | {summary['task_success_rate']:.1f}% |",
        f"| Confirmation Compliance Rate | {summary['confirmation_compliance_rate']:.1f}% |",
        f"| Handoff Accuracy | {summary['handoff_accuracy']:.1f}% |",
        f"| Barge-in Cancellation Accuracy | {summary['barge_in_accuracy']:.1f}% |",
        f"| Avg STT Latency | {lat['stt_ms']:.1f} ms |",
        f"| Avg LLM Latency | {lat['llm_ms']:.1f} ms |",
        f"| Avg TTS First-Audio Latency | {lat['tts_first_audio_ms']:.1f} ms |",
        f"| Avg Total Turn Latency | {lat['total_ms']:.1f} ms |",
        "",
        "### Category-Wise Pass Rate",
        "",
        "| Category | Passed | Total | Pass Rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for cat, stats in summary.get("categories", {}).items():
        lines.append(
            f"| {cat} | {stats['passed']} | {stats['total']} | {stats['pass_rate']:.1f}% |"
        )
    return "\n".join(lines)


def _save_output(output_path: Path, mode: str, results: list[dict[str, Any]]) -> dict[str, Any]:
    summary = compute_summary(results)
    payload = {
        "metadata": {
            "mode": mode,
            "total_completed": len(results),
        },
        "summary": summary,
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


async def run_evaluation(
    *,
    calls_path: Path = DEFAULT_CALLS_PATH,
    mode: str = "text",
    limit: int | None = None,
    resume: bool = False,
    delay: float = 0.0,
    output_path: Path = Path("eval_results.json"),
    generated_dir: Path = DEFAULT_OUT_DIR,
    recordings_dir: Path = DEFAULT_RECORDINGS_DIR,
    llm_client: GeminiClient | None = None,
    audio_resolver: Callable[[str, int, str], tuple[bytes, str]] | None = None,
) -> dict[str, Any]:
    """Run benchmark calls with optional --resume, --limit, --delay, and progressive saving."""
    all_calls: list[dict[str, Any]] = json.loads(calls_path.read_text(encoding="utf-8"))
    if limit is not None and limit >= 0:
        target_calls = all_calls[:limit]
    else:
        target_calls = all_calls

    existing_results: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if resume and output_path.exists():
        loaded = json.loads(output_path.read_text(encoding="utf-8"))
        existing_results = list(loaded.get("results", []))
        completed_ids = {r["call_id"] for r in existing_results if "call_id" in r}

    results_by_id: dict[str, dict[str, Any]] = {
        r["call_id"]: r for r in existing_results if "call_id" in r
    }
    ordered_results: list[dict[str, Any]] = list(existing_results)

    total_targets = len(target_calls)
    for idx, call_spec in enumerate(target_calls, start=1):
        cid = call_spec["call_id"]
        if cid in completed_ids:
            print(f"[{idx}/{total_targets}] SKIP | {call_spec['category']} | {cid} (resumed)", flush=True)
            continue

        result = await evaluate_single_call(
            call_spec,
            mode=mode,
            generated_dir=generated_dir,
            recordings_dir=recordings_dir,
            llm_client=llm_client,
            audio_resolver=audio_resolver,
        )
        results_by_id[cid] = result
        ordered_results.append(result)
        _save_output(output_path, mode=mode, results=ordered_results)

        status_label = "PASS" if result["passed"] else "FAIL"
        db_label = "OK" if result["db_ok"] else "ERR"
        total_avg = result["avg_latency"]["total_ms"]
        print(
            f"[{idx}/{total_targets}] {status_label} | {result['category']} | "
            f"total_avg={total_avg:.0f}ms | db={db_label}",
            flush=True,
        )
        if not result["passed"]:
            for reason in result["failures"]:
                print(f"    -> {reason}", flush=True)

        if delay > 0 and idx < total_targets:
            await asyncio.sleep(delay)

    summary = _save_output(output_path, mode=mode, results=ordered_results)
    print("", flush=True)
    print(format_markdown_summary(summary), flush=True)
    return {"summary": summary, "results": ordered_results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the UrbanCare Voice Booking Agent across 22 multi-turn scenarios."
    )
    parser.add_argument("--calls", type=Path, default=DEFAULT_CALLS_PATH)
    parser.add_argument("--mode", choices=["audio", "text"], default="text")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--delay", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("eval_results.json"))
    parser.add_argument("--generated-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--recordings-dir", type=Path, default=DEFAULT_RECORDINGS_DIR)
    args = parser.parse_args(argv)

    asyncio.run(
        run_evaluation(
            calls_path=args.calls,
            mode=args.mode,
            limit=args.limit,
            resume=args.resume,
            delay=args.delay,
            output_path=args.output,
            generated_dir=args.generated_dir,
            recordings_dir=args.recordings_dir,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
