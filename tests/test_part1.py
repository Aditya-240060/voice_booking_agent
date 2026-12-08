"""Offline unit tests for Part 1 (SQLite DB, BookingToolkit, confirmation guard, handoffs)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
import sqlite3
import tempfile
import unittest

from pydantic import ValidationError

from app.db import BookingDB
from app.models import (
    BookingRecord,
    HandoffRecord,
    ServiceInfo,
    ToolResponse,
    TurnLatency,
)
from app.tools import BookingToolkit


class TestPart1Models(unittest.TestCase):
    def test_pydantic_models_and_defaults(self) -> None:
        service = ServiceInfo(name="Haircut", duration_minutes=30, price_inr=300)
        self.assertEqual(service.name, "Haircut")
        self.assertEqual(service.duration_minutes, 30)
        self.assertEqual(service.price_inr, 300)

        booking = BookingRecord(
            booking_id="BK-1001",
            customer_name="Aarav Sharma",
            phone="9876543210",
            service_name="Haircut",
            date_str="2026-12-10",
            time_str="10:30",
            status="confirmed",
            created_at="2026-12-09T10:00:00+05:30",
        )
        self.assertEqual(booking.status, "confirmed")

        resp = ToolResponse(ok=True, status="SUCCESS", message="Done", data=None)
        self.assertEqual(resp.data, {})

        with self.assertRaises(ValidationError):
            ToolResponse(ok=False, status="UNKNOWN_STATUS", message="Bad")  # type: ignore[arg-type]

        handoff = HandoffRecord(
            handoff_id="HO-ABC123",
            reason="Billing dispute",
            customer_name="Priya",
            phone="9820112233",
            summary="Asked for supervisor",
            created_at="2026-12-09T10:00:00+05:30",
        )
        self.assertEqual(handoff.handoff_id, "HO-ABC123")

        latency = TurnLatency(stt_ms=110.5, llm_ms=340, tts_first_audio_ms=160, total_ms=610.5)
        self.assertAlmostEqual(latency.total_ms, 610.5)


class TestPart1BookingToolkit(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp_dir.name) / "test_bookings.db"
        self.db = BookingDB(db_path=self.db_path)
        self.toolkit = BookingToolkit(self.db)
        self.today = date.today()
        self.tomorrow = self.today + timedelta(days=1)
        self.future_date = self.today + timedelta(days=7)

    def tearDown(self) -> None:
        self.db.close()
        self._tmp_dir.cleanup()

    def _raw_table_rows(self, table: str) -> list[tuple]:
        conn = sqlite3.connect(self.db_path)
        try:
            return conn.execute(f"SELECT * FROM {table} ORDER BY rowid ASC").fetchall()
        finally:
            conn.close()

    def test_seeded_services_and_memory_isolation(self) -> None:
        resp = self.toolkit.list_services()
        self.assertTrue(resp.ok)
        self.assertEqual(resp.status, "SUCCESS")
        services = resp.data["services"]
        names = {s["name"]: (s["duration_minutes"], s["price_inr"]) for s in services}
        self.assertEqual(
            names,
            {
                "Haircut": (30, 300),
                "Beard Trim": (30, 200),
                "Facial": (60, 800),
                "Dental Checkup": (30, 500),
                "Skin Consultation": (30, 600),
            },
        )
        self.assertEqual(len(self._raw_table_rows("bookings")), 4)

        # Verify :memory: DB works across calls without touching disk.
        mem_db = BookingDB(":memory:")
        try:
            mem_kit = BookingToolkit(mem_db)
            self.assertEqual(len(mem_kit.list_services().data["services"]), 5)
            self.assertEqual(len(mem_db.list_bookings()), 4)
        finally:
            mem_db.close()

    def test_reopen_does_not_reseed_after_cancellation(self) -> None:
        cancel = self.toolkit.cancel_booking("BK-1001", confirmed=True)
        self.assertTrue(cancel.ok)

        reopened = BookingDB(self.db_path)
        booking = reopened.get_booking("BK-1001")
        self.assertIsNotNone(booking)
        assert booking is not None
        self.assertEqual(booking.status, "cancelled")
        self.assertEqual(len(reopened.list_bookings()), 4)

    def test_check_availability_skips_busy_slots_and_accounts_for_duration(self) -> None:
        today_str = self.today.isoformat()

        # Today has seeded BK-1001 (Haircut 10:30, 30m) and BK-1002 (Facial 14:00, 60m).
        haircut_avail = self.toolkit.check_availability(today_str, "Haircut")
        self.assertTrue(haircut_avail.ok)
        self.assertEqual(haircut_avail.status, "SUCCESS")
        slots = haircut_avail.data["available_slots"]
        self.assertIn("10:00", slots)
        self.assertNotIn("10:30", slots)
        self.assertIn("13:30", slots)
        self.assertNotIn("14:00", slots)
        self.assertNotIn("14:30", slots)
        self.assertIn("15:00", slots)
        self.assertIn("18:30", slots)
        self.assertNotIn("19:00", slots)

        # Facial is 60 mins: 10:00 conflicts with 10:30; 13:30 conflicts with 14:00; 18:30 exceeds 19:00.
        facial_avail = self.toolkit.check_availability(today_str, "facial")
        self.assertTrue(facial_avail.ok)
        facial_slots = facial_avail.data["available_slots"]
        self.assertNotIn("10:00", facial_slots)
        self.assertNotIn("10:30", facial_slots)
        self.assertIn("11:00", facial_slots)
        self.assertNotIn("13:30", facial_slots)
        self.assertNotIn("14:00", facial_slots)
        self.assertNotIn("14:30", facial_slots)
        self.assertIn("18:00", facial_slots)
        self.assertNotIn("18:30", facial_slots)

        # Unbooked future date has all 18 30-minute slots (10:00..18:30).
        future_avail = self.toolkit.check_availability(self.future_date.isoformat())
        self.assertTrue(future_avail.ok)
        self.assertEqual(len(future_avail.data["available_slots"]), 18)
        self.assertEqual(future_avail.data["available_slots"][0], "10:00")
        self.assertEqual(future_avail.data["available_slots"][-1], "18:30")

    def test_check_availability_rejects_past_and_invalid_dates(self) -> None:
        yesterday = (self.today - timedelta(days=1)).isoformat()
        past_resp = self.toolkit.check_availability(yesterday)
        self.assertFalse(past_resp.ok)
        self.assertEqual(past_resp.status, "INVALID_INPUT")

        for bad_date in ("2026-1-5", "09-12-2026", "2026-02-30", "tomorrow"):
            bad_resp = self.toolkit.check_availability(bad_date)
            self.assertFalse(bad_resp.ok)
            self.assertEqual(bad_resp.status, "INVALID_INPUT")

        unknown_svc = self.toolkit.check_availability(self.today.isoformat(), "Massage")
        self.assertFalse(unknown_svc.ok)
        self.assertEqual(unknown_svc.status, "NOT_FOUND")

    def test_confirmation_guard_does_not_mutate_sqlite(self) -> None:
        initial_rows = self._raw_table_rows("bookings")

        # 1. create_booking with confirmed=False
        create_resp = self.toolkit.create_booking(
            customer_name="Kavya Nair",
            phone="9845012345",
            service_name="Haircut",
            date_str=self.future_date.isoformat(),
            time_str="12:00",
            confirmed=False,
        )
        self.assertFalse(create_resp.ok)
        self.assertEqual(create_resp.status, "NEEDS_CONFIRMATION")
        self.assertIn("Kavya Nair", create_resp.message)
        self.assertEqual(self._raw_table_rows("bookings"), initial_rows)

        # 2. reschedule_booking with confirmed=False
        resched_resp = self.toolkit.reschedule_booking(
            booking_id="BK-1001",
            new_date_str=self.future_date.isoformat(),
            new_time_str="15:00",
            confirmed=False,
        )
        self.assertFalse(resched_resp.ok)
        self.assertEqual(resched_resp.status, "NEEDS_CONFIRMATION")
        self.assertEqual(self._raw_table_rows("bookings"), initial_rows)

        # 3. cancel_booking with confirmed=False
        cancel_resp = self.toolkit.cancel_booking(
            booking_id="BK-1001",
            confirmed=False,
        )
        self.assertFalse(cancel_resp.ok)
        self.assertEqual(cancel_resp.status, "NEEDS_CONFIRMATION")
        self.assertEqual(self._raw_table_rows("bookings"), initial_rows)

    def test_confirmed_create_and_conflict_prevention(self) -> None:
        target_date = self.future_date.isoformat()

        created = self.toolkit.create_booking(
            customer_name="Vikram Mehta",
            phone="+91 98765 00011",
            service_name="facial",
            date_str=target_date,
            time_str="12:00",
            confirmed=True,
        )
        self.assertTrue(created.ok)
        self.assertEqual(created.status, "SUCCESS")
        booking = created.data["booking"]
        self.assertEqual(booking["service_name"], "Facial")
        self.assertEqual(booking["phone"], "+919876500011")
        self.assertIsNotNone(self.db.get_booking(booking["booking_id"]))

        # Same exact slot conflicts.
        dup = self.toolkit.create_booking(
            customer_name="Neha Joshi",
            phone="9876500022",
            service_name="Haircut",
            date_str=target_date,
            time_str="12:00",
            confirmed=True,
        )
        self.assertFalse(dup.ok)
        self.assertEqual(dup.status, "CONFLICT")

        # Second half of the 60-minute Facial (12:30) also conflicts.
        overlap_second_half = self.toolkit.create_booking(
            customer_name="Neha Joshi",
            phone="9876500022",
            service_name="Beard Trim",
            date_str=target_date,
            time_str="12:30",
            confirmed=True,
        )
        self.assertFalse(overlap_second_half.ok)
        self.assertEqual(overlap_second_half.status, "CONFLICT")

        # 60-minute Facial starting at 11:30 overlaps 12:00 and conflicts even when confirmed=False.
        overlap_leading = self.toolkit.create_booking(
            customer_name="Neha Joshi",
            phone="9876500022",
            service_name="Facial",
            date_str=target_date,
            time_str="11:30",
            confirmed=False,
        )
        self.assertFalse(overlap_leading.ok)
        self.assertEqual(overlap_leading.status, "CONFLICT")

        # Outside hours & invalid slot inputs
        self.assertEqual(
            self.toolkit.create_booking(
                "Neha", "9876500022", "Facial", target_date, "18:30", confirmed=True
            ).status,
            "INVALID_INPUT",
        )
        self.assertEqual(
            self.toolkit.create_booking(
                "Neha", "9876500022", "Haircut", target_date, "10:15", confirmed=True
            ).status,
            "INVALID_INPUT",
        )
        self.assertEqual(
            self.toolkit.create_booking(
                "Neha", "12345", "Haircut", target_date, "10:00", confirmed=True
            ).status,
            "INVALID_INPUT",
        )

    def test_confirmed_reschedule_handles_self_shift_and_conflicts(self) -> None:
        today_str = self.today.isoformat()
        tomorrow_str = self.tomorrow.isoformat()

        # BK-1002 is a 60m Facial today at 14:00. Shifting it to 14:30 overlaps itself,
        # which must succeed and free 14:00.
        resched = self.toolkit.reschedule_booking(
            booking_id="bk-1002",
            new_date_str=today_str,
            new_time_str="14:30",
            confirmed=True,
        )
        self.assertTrue(resched.ok)
        self.assertEqual(resched.status, "SUCCESS")
        self.assertEqual(resched.data["booking"]["time_str"], "14:30")

        # 14:00 is now free for a 30-min Haircut!
        avail = self.toolkit.check_availability(today_str, "Haircut").data["available_slots"]
        self.assertIn("14:00", avail)
        self.assertNotIn("14:30", avail)
        self.assertNotIn("15:00", avail)

        # Rescheduling BK-1001 onto tomorrow 11:00 conflicts with BK-1003.
        conflict = self.toolkit.reschedule_booking(
            booking_id="BK-1001",
            new_date_str=tomorrow_str,
            new_time_str="11:00",
            confirmed=True,
        )
        self.assertFalse(conflict.ok)
        self.assertEqual(conflict.status, "CONFLICT")

        missing = self.toolkit.reschedule_booking("BK-9999", tomorrow_str, "12:00", confirmed=True)
        self.assertFalse(missing.ok)
        self.assertEqual(missing.status, "NOT_FOUND")

    def test_confirmed_cancel_frees_slot_and_excludes_from_lookup(self) -> None:
        today_str = self.today.isoformat()

        cancel = self.toolkit.cancel_booking("BK-1001", confirmed=True)
        self.assertTrue(cancel.ok)
        self.assertEqual(cancel.status, "SUCCESS")
        self.assertEqual(cancel.data["booking"]["status"], "cancelled")

        # Active lookup should no longer return BK-1001.
        lookup = self.toolkit.lookup_bookings("Aarav")
        self.assertFalse(lookup.ok)
        self.assertEqual(lookup.status, "NOT_FOUND")

        # 10:30 today is now available and bookable.
        avail = self.toolkit.check_availability(today_str, "Haircut").data["available_slots"]
        self.assertIn("10:30", avail)

        rebook = self.toolkit.create_booking(
            customer_name="Siddharth Rao",
            phone="9876500099",
            service_name="Haircut",
            date_str=today_str,
            time_str="10:30",
            confirmed=True,
        )
        self.assertTrue(rebook.ok)
        self.assertEqual(rebook.status, "SUCCESS")

        # Re-cancelling fails cleanly.
        again = self.toolkit.cancel_booking("BK-1001", confirmed=True)
        self.assertFalse(again.ok)
        self.assertEqual(again.status, "INVALID_INPUT")

    def test_lookup_bookings_by_partial_name_phone_and_id(self) -> None:
        by_name = self.toolkit.lookup_bookings("aarav")
        self.assertTrue(by_name.ok)
        self.assertEqual(by_name.status, "SUCCESS")
        self.assertEqual(by_name.data["bookings"][0]["booking_id"], "BK-1001")

        by_last_name = self.toolkit.lookup_bookings("VERMA")
        self.assertTrue(by_last_name.ok)
        self.assertEqual(by_last_name.data["bookings"][0]["booking_id"], "BK-1003")

        by_phone = self.toolkit.lookup_bookings("9820112233")
        self.assertTrue(by_phone.ok)
        self.assertEqual(by_phone.data["bookings"][0]["booking_id"], "BK-1002")

        by_formatted_phone = self.toolkit.lookup_bookings("+91 98112-23344")
        self.assertTrue(by_formatted_phone.ok)
        self.assertEqual(by_formatted_phone.data["bookings"][0]["booking_id"], "BK-1003")

        by_partial_phone = self.toolkit.lookup_bookings("112233")
        self.assertTrue(by_partial_phone.ok)
        found_ids = {b["booking_id"] for b in by_partial_phone.data["bookings"]}
        self.assertEqual(found_ids, {"BK-1002", "BK-1003", "BK-1004"})

        by_id = self.toolkit.lookup_bookings("bk-1004")
        self.assertTrue(by_id.ok)
        self.assertEqual(by_id.data["bookings"][0]["customer_name"], "Ananya Iyer")

        self.assertEqual(self.toolkit.lookup_bookings("   ").status, "INVALID_INPUT")
        self.assertEqual(self.toolkit.lookup_bookings("Nobody Here").status, "NOT_FOUND")

    def test_handoff_to_human_persists_record(self) -> None:
        resp = self.toolkit.handoff_to_human(
            reason="Customer requested bridal package pricing",
            customer_name="Meera Kapoor",
            phone="9876511122",
            summary="Caller wants a custom 3-hour bridal group booking on Sunday.",
        )
        self.assertTrue(resp.ok)
        self.assertEqual(resp.status, "HANDOFF_CREATED")
        handoff_id = resp.data["handoff_id"]
        self.assertTrue(handoff_id.startswith("HO-"))

        rows = self._raw_table_rows("handoffs")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][0], handoff_id)
        self.assertEqual(rows[0][1], "Customer requested bridal package pricing")
        self.assertEqual(rows[0][2], "Meera Kapoor")

        stored = self.db.get_handoff(handoff_id)
        self.assertIsNotNone(stored)
        assert stored is not None
        self.assertEqual(stored.phone, "9876511122")

        empty_reason = self.toolkit.handoff_to_human(reason="   ")
        self.assertFalse(empty_reason.ok)
        self.assertEqual(empty_reason.status, "INVALID_INPUT")


if __name__ == "__main__":
    unittest.main()
