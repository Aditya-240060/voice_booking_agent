"""Deterministic booking, availability, confirmation-guard, and handoff tools."""

from __future__ import annotations

from datetime import date
import re

from app.db import (
    STATUS_CANCELLED,
    WORK_END_MINUTES,
    WORK_START_MINUTES,
    BookingDB,
    time_to_minutes,
)
from app.models import BookingRecord, ServiceInfo, ToolResponse, ToolStatus

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def _error(
    status: ToolStatus,
    message: str,
    data: dict | None = None,
) -> ToolResponse:
    return ToolResponse(ok=False, status=status, message=message, data=data or {})


class BookingToolkit:
    """Deterministic tool layer wrapping BookingDB with strict confirmation guards."""

    def __init__(self, db: BookingDB | None = None) -> None:
        self.db = db if db is not None else BookingDB()

    def _validate_date(self, date_str: str) -> tuple[str | None, ToolResponse | None]:
        cleaned = date_str.strip() if isinstance(date_str, str) else ""
        if not _DATE_RE.fullmatch(cleaned):
            return None, _error(
                "INVALID_INPUT",
                f"Invalid date '{date_str}'. Please use YYYY-MM-DD format.",
            )
        try:
            parsed = date.fromisoformat(cleaned)
        except ValueError:
            return None, _error(
                "INVALID_INPUT",
                f"Invalid calendar date '{date_str}'. Please use a valid YYYY-MM-DD date.",
            )
        if parsed < date.today():
            return None, _error(
                "INVALID_INPUT",
                f"Date '{cleaned}' is in the past. Please choose today or a future date.",
            )
        return cleaned, None

    def _validate_time_slot(
        self, time_str: str, duration_minutes: int
    ) -> tuple[str | None, ToolResponse | None]:
        cleaned = time_str.strip() if isinstance(time_str, str) else ""
        match = _TIME_RE.fullmatch(cleaned)
        if not match:
            return None, _error(
                "INVALID_INPUT",
                f"Invalid time '{time_str}'. Please use 24-hour HH:MM format (e.g., 10:00, 14:30).",
            )
        hour = int(match.group(1))
        minute = int(match.group(2))
        if hour > 23 or minute > 59:
            return None, _error(
                "INVALID_INPUT",
                f"Invalid time '{time_str}'. Hour must be 00-23 and minute 00-59.",
            )

        normalized = f"{hour:02d}:{minute:02d}"
        if minute not in (0, 30):
            return None, _error(
                "INVALID_INPUT",
                f"Time '{normalized}' must start on a 30-minute boundary (e.g., 10:00 or 10:30).",
            )

        start_minutes = time_to_minutes(normalized)
        if (
            start_minutes < WORK_START_MINUTES
            or start_minutes >= WORK_END_MINUTES
            or start_minutes + duration_minutes > WORK_END_MINUTES
        ):
            return None, _error(
                "INVALID_INPUT",
                (
                    f"Time '{normalized}' for a {duration_minutes}-minute appointment "
                    "is outside working hours (10:00 to 19:00)."
                ),
            )
        return normalized, None

    def _validate_phone(self, phone: str) -> tuple[str | None, ToolResponse | None]:
        cleaned = phone.strip() if isinstance(phone, str) else ""
        if not cleaned or any(ch.isalpha() for ch in cleaned):
            return None, _error(
                "INVALID_INPUT",
                "Invalid phone number. Please provide a valid 10-digit phone number.",
            )
        digits = re.sub(r"\D", "", cleaned)
        if len(digits) < 10 or len(digits) > 15:
            return None, _error(
                "INVALID_INPUT",
                "Phone number must contain between 10 and 15 digits.",
            )
        normalized = re.sub(r"[\s\-().]", "", cleaned)
        return normalized, None

    def _resolve_service(self, service_name: str) -> tuple[ServiceInfo | None, ToolResponse | None]:
        cleaned = service_name.strip() if isinstance(service_name, str) else ""
        if not cleaned:
            return None, _error("INVALID_INPUT", "Service name is required.")
        service = self.db.get_service(cleaned)
        if service is None:
            available = ", ".join(s.name for s in self.db.list_services())
            return None, _error(
                "NOT_FOUND",
                f"Service '{cleaned}' not found. Available services: {available}.",
            )
        return service, None

    def _load_active_booking(
        self, booking_id: str
    ) -> tuple[BookingRecord | None, ToolResponse | None]:
        cleaned = booking_id.strip() if isinstance(booking_id, str) else ""
        if not cleaned:
            return None, _error("INVALID_INPUT", "Booking ID is required.")
        booking = self.db.get_booking(cleaned)
        if booking is None:
            return None, _error("NOT_FOUND", f"Booking '{cleaned}' was not found.")
        if booking.status == STATUS_CANCELLED:
            return None, _error(
                "INVALID_INPUT",
                f"Booking {booking.booking_id} is already cancelled.",
            )
        return booking, None

    def _conflict_response(
        self,
        date_str: str,
        time_str: str,
        duration_minutes: int,
        conflict: BookingRecord,
        exclude_booking_id: str | None = None,
    ) -> ToolResponse:
        available_slots, _ = self.db.get_available_slots(
            date_str=date_str,
            duration_minutes=duration_minutes,
            exclude_booking_id=exclude_booking_id,
        )
        return _error(
            "CONFLICT",
            (
                f"Slot {date_str} at {time_str} ({duration_minutes} mins) conflicts with "
                f"an existing booking at {conflict.time_str} ({conflict.service_name})."
            ),
            data={
                "date_str": date_str,
                "time_str": time_str,
                "conflicting_booking_id": conflict.booking_id,
                "available_slots": available_slots,
            },
        )

    def list_services(self) -> ToolResponse:
        """Return all available clinic and salon services with durations and prices."""
        services = self.db.list_services()
        lines = [
            f"{s.name} ({s.duration_minutes} mins, ₹{s.price_inr})"
            for s in services
        ]
        return ToolResponse(
            ok=True,
            status="SUCCESS",
            message=f"Available services: {'; '.join(lines)}.",
            data={"services": [s.model_dump() for s in services]},
        )

    def check_availability(
        self, date_str: str, service_name: str | None = None
    ) -> ToolResponse:
        """Check open 30-minute slots for a date (and optional service duration)."""
        norm_date, err = self._validate_date(date_str)
        if err is not None:
            return err
        assert norm_date is not None

        duration_minutes = 30
        canonical_service: str | None = None
        if service_name is not None and service_name.strip():
            service, svc_err = self._resolve_service(service_name)
            if svc_err is not None:
                return svc_err
            assert service is not None
            duration_minutes = service.duration_minutes
            canonical_service = service.name

        available_slots, booked_slots = self.db.get_available_slots(
            date_str=norm_date,
            duration_minutes=duration_minutes,
        )

        label = f" for {canonical_service} ({duration_minutes} mins)" if canonical_service else ""
        if available_slots:
            message = (
                f"Found {len(available_slots)} open slot(s) on {norm_date}{label}: "
                f"{', '.join(available_slots)}."
            )
        else:
            message = f"No open slots available on {norm_date}{label}."

        return ToolResponse(
            ok=True,
            status="SUCCESS",
            message=message,
            data={
                "date_str": norm_date,
                "service_name": canonical_service,
                "duration_minutes": duration_minutes,
                "available_slots": available_slots,
                "booked_slots": booked_slots,
            },
        )

    def lookup_bookings(self, query: str) -> ToolResponse:
        """Find active bookings by phone number, partial name (case-insensitive), or booking ID."""
        cleaned = query.strip() if isinstance(query, str) else ""
        if not cleaned:
            return _error(
                "INVALID_INPUT",
                "Please provide a customer name, phone number, or booking ID to search.",
            )

        matches = self.db.lookup_bookings(cleaned, include_cancelled=False)
        if not matches:
            return _error(
                "NOT_FOUND",
                f"No active bookings found matching '{cleaned}'.",
                data={"bookings": [], "count": 0},
            )

        summary_items = [
            f"{b.booking_id}: {b.customer_name} - {b.service_name} on {b.date_str} at {b.time_str}"
            for b in matches
        ]
        return ToolResponse(
            ok=True,
            status="SUCCESS",
            message=f"Found {len(matches)} active booking(s): {'; '.join(summary_items)}.",
            data={
                "bookings": [b.model_dump() for b in matches],
                "count": len(matches),
            },
        )

    def create_booking(
        self,
        customer_name: str,
        phone: str,
        service_name: str,
        date_str: str,
        time_str: str,
        confirmed: bool = False,
    ) -> ToolResponse:
        """Validate and create a booking, requiring confirmed=True before DB insertion."""
        clean_name = customer_name.strip() if isinstance(customer_name, str) else ""
        if not clean_name:
            return _error("INVALID_INPUT", "Customer name is required.")

        norm_phone, phone_err = self._validate_phone(phone)
        if phone_err is not None:
            return phone_err
        assert norm_phone is not None

        service, svc_err = self._resolve_service(service_name)
        if svc_err is not None:
            return svc_err
        assert service is not None

        norm_date, date_err = self._validate_date(date_str)
        if date_err is not None:
            return date_err
        assert norm_date is not None

        norm_time, time_err = self._validate_time_slot(time_str, service.duration_minutes)
        if time_err is not None:
            return time_err
        assert norm_time is not None

        conflict = self.db.has_conflict(
            date_str=norm_date,
            time_str=norm_time,
            duration_minutes=service.duration_minutes,
        )
        if conflict is not None:
            return self._conflict_response(
                date_str=norm_date,
                time_str=norm_time,
                duration_minutes=service.duration_minutes,
                conflict=conflict,
            )

        summary = (
            f"{service.name} ({service.duration_minutes} mins, ₹{service.price_inr}) "
            f"for {clean_name} ({norm_phone}) on {norm_date} at {norm_time}"
        )

        if not confirmed:
            return ToolResponse(
                ok=False,
                status="NEEDS_CONFIRMATION",
                message=f"Please read back and confirm with the caller before booking: {summary}.",
                data={
                    "pending_action": "create_booking",
                    "summary": summary,
                    "booking_preview": {
                        "customer_name": clean_name,
                        "phone": norm_phone,
                        "service_name": service.name,
                        "duration_minutes": service.duration_minutes,
                        "price_inr": service.price_inr,
                        "date_str": norm_date,
                        "time_str": norm_time,
                    },
                },
            )

        record, atomic_conflict = self.db.create_booking(
            customer_name=clean_name,
            phone=norm_phone,
            service_name=service.name,
            date_str=norm_date,
            time_str=norm_time,
            duration_minutes=service.duration_minutes,
        )
        if atomic_conflict is not None:
            return self._conflict_response(
                date_str=norm_date,
                time_str=norm_time,
                duration_minutes=service.duration_minutes,
                conflict=atomic_conflict,
            )
        assert record is not None

        return ToolResponse(
            ok=True,
            status="SUCCESS",
            message=f"Booking confirmed! Reference ID is {record.booking_id} ({summary}).",
            data={"booking": record.model_dump()},
        )

    def reschedule_booking(
        self,
        booking_id: str,
        new_date_str: str,
        new_time_str: str,
        confirmed: bool = False,
    ) -> ToolResponse:
        """Reschedule an active booking, requiring confirmed=True before DB update."""
        booking, load_err = self._load_active_booking(booking_id)
        if load_err is not None:
            return load_err
        assert booking is not None

        service = self.db.get_service(booking.service_name)
        duration_minutes = service.duration_minutes if service is not None else 30

        norm_date, date_err = self._validate_date(new_date_str)
        if date_err is not None:
            return date_err
        assert norm_date is not None

        norm_time, time_err = self._validate_time_slot(new_time_str, duration_minutes)
        if time_err is not None:
            return time_err
        assert norm_time is not None

        conflict = self.db.has_conflict(
            date_str=norm_date,
            time_str=norm_time,
            duration_minutes=duration_minutes,
            exclude_booking_id=booking.booking_id,
        )
        if conflict is not None:
            return self._conflict_response(
                date_str=norm_date,
                time_str=norm_time,
                duration_minutes=duration_minutes,
                conflict=conflict,
                exclude_booking_id=booking.booking_id,
            )

        summary = (
            f"Reschedule {booking.booking_id} ({booking.service_name} for {booking.customer_name}) "
            f"from {booking.date_str} at {booking.time_str} to {norm_date} at {norm_time}"
        )

        if not confirmed:
            return ToolResponse(
                ok=False,
                status="NEEDS_CONFIRMATION",
                message=f"Please read back and confirm with the caller before rescheduling: {summary}.",
                data={
                    "pending_action": "reschedule_booking",
                    "booking_id": booking.booking_id,
                    "old_date_str": booking.date_str,
                    "old_time_str": booking.time_str,
                    "new_date_str": norm_date,
                    "new_time_str": norm_time,
                    "summary": summary,
                },
            )

        updated, atomic_conflict, err_code = self.db.reschedule_booking(
            booking_id=booking.booking_id,
            new_date_str=norm_date,
            new_time_str=norm_time,
            duration_minutes=duration_minutes,
        )
        if err_code == "NOT_FOUND":
            return _error("NOT_FOUND", f"Booking '{booking.booking_id}' was not found.")
        if err_code == "ALREADY_CANCELLED":
            return _error("INVALID_INPUT", f"Booking {booking.booking_id} is already cancelled.")
        if err_code == "CONFLICT" and atomic_conflict is not None:
            return self._conflict_response(
                date_str=norm_date,
                time_str=norm_time,
                duration_minutes=duration_minutes,
                conflict=atomic_conflict,
                exclude_booking_id=booking.booking_id,
            )
        assert updated is not None

        return ToolResponse(
            ok=True,
            status="SUCCESS",
            message=(
                f"Booking {updated.booking_id} rescheduled to {updated.date_str} "
                f"at {updated.time_str}."
            ),
            data={"booking": updated.model_dump()},
        )

    def cancel_booking(
        self, booking_id: str, confirmed: bool = False
    ) -> ToolResponse:
        """Cancel an active booking, requiring confirmed=True before DB update."""
        booking, load_err = self._load_active_booking(booking_id)
        if load_err is not None:
            return load_err
        assert booking is not None

        summary = (
            f"Cancel booking {booking.booking_id} ({booking.service_name} for "
            f"{booking.customer_name} on {booking.date_str} at {booking.time_str})"
        )

        if not confirmed:
            return ToolResponse(
                ok=False,
                status="NEEDS_CONFIRMATION",
                message=f"Please read back and confirm with the caller before cancelling: {summary}.",
                data={
                    "pending_action": "cancel_booking",
                    "booking": booking.model_dump(),
                    "summary": summary,
                },
            )

        cancelled, err_code = self.db.cancel_booking(booking.booking_id)
        if err_code == "NOT_FOUND":
            return _error("NOT_FOUND", f"Booking '{booking.booking_id}' was not found.")
        if err_code == "ALREADY_CANCELLED":
            return _error("INVALID_INPUT", f"Booking {booking.booking_id} is already cancelled.")
        assert cancelled is not None

        return ToolResponse(
            ok=True,
            status="SUCCESS",
            message=f"Booking {cancelled.booking_id} has been cancelled.",
            data={"booking": cancelled.model_dump()},
        )

    def handoff_to_human(
        self,
        reason: str,
        customer_name: str = "",
        phone: str = "",
        summary: str = "",
    ) -> ToolResponse:
        """Create a human handoff ticket in SQLite and return the ticket ID."""
        clean_reason = reason.strip() if isinstance(reason, str) else ""
        if not clean_reason:
            return _error("INVALID_INPUT", "Handoff reason is required.")

        record = self.db.create_handoff(
            reason=clean_reason,
            customer_name=customer_name.strip() if isinstance(customer_name, str) else "",
            phone=phone.strip() if isinstance(phone, str) else "",
            summary=summary.strip() if isinstance(summary, str) else "",
        )
        return ToolResponse(
            ok=True,
            status="HANDOFF_CREATED",
            message=(
                f"Human handoff ticket {record.handoff_id} created. "
                f"Reason: {record.reason}."
            ),
            data={
                "handoff_id": record.handoff_id,
                "handoff": record.model_dump(),
            },
        )
