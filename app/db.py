"""SQLite persistence layer and seeding logic for the voice booking agent."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
import re
import sqlite3
import threading
from typing import Iterator
import uuid

from app.models import BookingRecord, HandoffRecord, ServiceInfo

WORK_START_MINUTES = 10 * 60  # 10:00
WORK_END_MINUTES = 19 * 60    # 19:00
SLOT_INTERVAL_MINUTES = 30

STATUS_CONFIRMED = "confirmed"
STATUS_CANCELLED = "cancelled"

DEFAULT_SERVICES: tuple[ServiceInfo, ...] = (
    ServiceInfo(name="Haircut", duration_minutes=30, price_inr=300),
    ServiceInfo(name="Beard Trim", duration_minutes=30, price_inr=200),
    ServiceInfo(name="Facial", duration_minutes=60, price_inr=800),
    ServiceInfo(name="Dental Checkup", duration_minutes=30, price_inr=500),
    ServiceInfo(name="Skin Consultation", duration_minutes=30, price_inr=600),
)


def time_to_minutes(time_str: str) -> int:
    """Convert an HH:MM 24-hour time string into minutes since midnight."""
    hour_str, minute_str = time_str.split(":", maxsplit=1)
    return int(hour_str) * 60 + int(minute_str)


def minutes_to_time(minutes: int) -> str:
    """Convert minutes since midnight into an HH:MM 24-hour string."""
    hours, mins = divmod(minutes, 60)
    return f"{hours:02d}:{mins:02d}"


def intervals_overlap(start_a: int, end_a: int, start_b: int, end_b: int) -> bool:
    """Return True if half-open intervals [start_a, end_a) and [start_b, end_b) intersect."""
    return start_a < end_b and end_a > start_b


def now_iso() -> str:
    """Return the current local timestamp formatted in ISO-8601."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _escape_like(value: str) -> str:
    """Escape SQLite LIKE special characters using backslash."""
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _digits_only(value: str) -> str:
    """Strip all non-digit characters from a phone string."""
    return re.sub(r"\D", "", value)


def _strip_indian_prefix(digits: str) -> str:
    """Normalize 12-digit 91-prefixed or 11-digit 0-prefixed phone digits to 10 digits."""
    if len(digits) == 12 and digits.startswith("91"):
        return digits[2:]
    if len(digits) == 11 and digits.startswith("0"):
        return digits[1:]
    return digits


def _row_to_service(row: sqlite3.Row) -> ServiceInfo:
    return ServiceInfo(
        name=row["name"],
        duration_minutes=row["duration_minutes"],
        price_inr=row["price_inr"],
    )


def _row_to_booking(row: sqlite3.Row) -> BookingRecord:
    return BookingRecord(
        booking_id=row["booking_id"],
        customer_name=row["customer_name"],
        phone=row["phone"],
        service_name=row["service_name"],
        date_str=row["date_str"],
        time_str=row["time_str"],
        status=row["status"],
        created_at=row["created_at"],
    )


def _row_to_handoff(row: sqlite3.Row) -> HandoffRecord:
    return HandoffRecord(
        handoff_id=row["handoff_id"],
        reason=row["reason"],
        customer_name=row["customer_name"],
        phone=row["phone"],
        summary=row["summary"],
        created_at=row["created_at"],
    )


class BookingDB:
    """SQLite database helper managing services, bookings, and human handoffs."""

    def __init__(self, db_path: str | Path = "data/bookings.db", seed: bool = True) -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:" or self.db_path.startswith("file::memory:")
        self._lock = threading.RLock()
        self._memory_conn: sqlite3.Connection | None = None

        if not self._is_memory:
            parent = Path(self.db_path).parent
            if str(parent) not in ("", "."):
                parent.mkdir(parents=True, exist_ok=True)
        else:
            self._memory_conn = self._open_connection()

        self._init_schema()
        if seed:
            self._seed_if_fresh()

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.db_path,
            timeout=10.0,
            check_same_thread=False,
            isolation_level=None,
            uri=self.db_path.startswith("file:"),
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            if self._is_memory:
                if self._memory_conn is None:
                    self._memory_conn = self._open_connection()
                yield self._memory_conn
            else:
                conn = self._open_connection()
                try:
                    yield conn
                finally:
                    conn.close()

    @contextmanager
    def _transaction(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        with self._connection() as conn:
            conn.execute("BEGIN IMMEDIATE" if immediate else "BEGIN")
            try:
                yield conn
            except Exception:
                conn.execute("ROLLBACK")
                raise
            else:
                conn.execute("COMMIT")

    def close(self) -> None:
        """Close persistent in-memory SQLite connection if open."""
        with self._lock:
            if self._memory_conn is not None:
                self._memory_conn.close()
                self._memory_conn = None

    def _init_schema(self) -> None:
        with self._transaction(immediate=True) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS services (
                    name TEXT PRIMARY KEY,
                    duration_minutes INTEGER NOT NULL,
                    price_inr INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS bookings (
                    booking_id TEXT PRIMARY KEY,
                    customer_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    service_name TEXT NOT NULL,
                    date_str TEXT NOT NULL,
                    time_str TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'confirmed',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_bookings_date_status
                ON bookings (date_str, status)
                """
            )
            conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_bookings_phone
                ON bookings (phone)
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS handoffs (
                    handoff_id TEXT PRIMARY KEY,
                    reason TEXT NOT NULL,
                    customer_name TEXT NOT NULL DEFAULT '',
                    phone TEXT NOT NULL DEFAULT '',
                    summary TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )

    def _seed_if_fresh(self) -> None:
        with self._transaction(immediate=True) as conn:
            service_count = conn.execute("SELECT COUNT(*) FROM services").fetchone()[0]
            if service_count > 0:
                return

            conn.executemany(
                """
                INSERT INTO services (name, duration_minutes, price_inr)
                VALUES (?, ?, ?)
                """,
                [(s.name, s.duration_minutes, s.price_inr) for s in DEFAULT_SERVICES],
            )

            today = date.today()
            tomorrow = today + timedelta(days=1)
            created = now_iso()

            sample_bookings = [
                ("BK-1001", "Aarav Sharma", "9876543210", "Haircut", today.isoformat(), "10:30", STATUS_CONFIRMED, created),
                ("BK-1002", "Priya Patel", "9820112233", "Facial", today.isoformat(), "14:00", STATUS_CONFIRMED, created),
                ("BK-1003", "Rohan Verma", "9811223344", "Dental Checkup", tomorrow.isoformat(), "11:00", STATUS_CONFIRMED, created),
                ("BK-1004", "Ananya Iyer", "9900112233", "Skin Consultation", tomorrow.isoformat(), "16:00", STATUS_CONFIRMED, created),
            ]
            conn.executemany(
                """
                INSERT INTO bookings (
                    booking_id, customer_name, phone, service_name,
                    date_str, time_str, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                sample_bookings,
            )

    def _generate_id(self, conn: sqlite3.Connection, prefix: str, table: str, id_column: str) -> str:
        while True:
            candidate = f"{prefix}-{uuid.uuid4().hex[:6].upper()}"
            exists = conn.execute(
                f"SELECT 1 FROM {table} WHERE {id_column} = ?",
                (candidate,),
            ).fetchone()
            if exists is None:
                return candidate

    def list_services(self) -> list[ServiceInfo]:
        """Return all configured services."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT name, duration_minutes, price_inr FROM services ORDER BY rowid"
            ).fetchall()
            return [_row_to_service(r) for r in rows]

    def get_service(self, service_name: str) -> ServiceInfo | None:
        """Return a ServiceInfo matched case-insensitively by name, or None."""
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT name, duration_minutes, price_inr
                FROM services
                WHERE LOWER(name) = LOWER(?)
                """,
                (service_name.strip(),),
            ).fetchone()
            return _row_to_service(row) if row is not None else None

    def _active_bookings_with_durations(
        self,
        conn: sqlite3.Connection,
        date_str: str,
        exclude_booking_id: str | None = None,
    ) -> list[tuple[BookingRecord, int]]:
        query = """
            SELECT
                b.booking_id,
                b.customer_name,
                b.phone,
                b.service_name,
                b.date_str,
                b.time_str,
                b.status,
                b.created_at,
                COALESCE(s.duration_minutes, 30) AS duration_minutes
            FROM bookings AS b
            LEFT JOIN services AS s ON LOWER(b.service_name) = LOWER(s.name)
            WHERE b.date_str = ? AND b.status = ?
        """
        params: list[str] = [date_str, STATUS_CONFIRMED]
        if exclude_booking_id is not None:
            query += " AND LOWER(b.booking_id) != LOWER(?)"
            params.append(exclude_booking_id)
        query += " ORDER BY b.time_str ASC, b.created_at ASC"

        rows = conn.execute(query, params).fetchall()
        return [(_row_to_booking(r), int(r["duration_minutes"])) for r in rows]

    def _find_conflict(
        self,
        conn: sqlite3.Connection,
        date_str: str,
        time_str: str,
        duration_minutes: int,
        exclude_booking_id: str | None = None,
    ) -> BookingRecord | None:
        req_start = time_to_minutes(time_str)
        req_end = req_start + duration_minutes
        for existing, existing_duration in self._active_bookings_with_durations(
            conn, date_str, exclude_booking_id=exclude_booking_id
        ):
            existing_start = time_to_minutes(existing.time_str)
            existing_end = existing_start + existing_duration
            if intervals_overlap(req_start, req_end, existing_start, existing_end):
                return existing
        return None

    def _compute_available_slots(
        self,
        conn: sqlite3.Connection,
        date_str: str,
        duration_minutes: int,
        exclude_booking_id: str | None = None,
    ) -> tuple[list[str], list[dict[str, str]]]:
        active = self._active_bookings_with_durations(
            conn, date_str, exclude_booking_id=exclude_booking_id
        )
        occupied: list[tuple[int, int, BookingRecord]] = []
        booked_slots: list[dict[str, str]] = []
        for booking, b_dur in active:
            b_start = time_to_minutes(booking.time_str)
            b_end = b_start + b_dur
            occupied.append((b_start, b_end, booking))
            booked_slots.append(
                {
                    "start": booking.time_str,
                    "end": minutes_to_time(b_end),
                    "service_name": booking.service_name,
                }
            )

        available: list[str] = []
        slot_start = WORK_START_MINUTES
        while slot_start + duration_minutes <= WORK_END_MINUTES:
            slot_end = slot_start + duration_minutes
            if not any(
                intervals_overlap(slot_start, slot_end, b_start, b_end)
                for b_start, b_end, _ in occupied
            ):
                available.append(minutes_to_time(slot_start))
            slot_start += SLOT_INTERVAL_MINUTES

        return available, booked_slots

    def get_available_slots(
        self,
        date_str: str,
        duration_minutes: int = 30,
        exclude_booking_id: str | None = None,
    ) -> tuple[list[str], list[dict[str, str]]]:
        """Return (available_slots, booked_slot_ranges) for a date and duration."""
        with self._connection() as conn:
            return self._compute_available_slots(
                conn,
                date_str=date_str,
                duration_minutes=duration_minutes,
                exclude_booking_id=exclude_booking_id,
            )

    def has_conflict(
        self,
        date_str: str,
        time_str: str,
        duration_minutes: int,
        exclude_booking_id: str | None = None,
    ) -> BookingRecord | None:
        """Return the first active conflicting BookingRecord, or None if the slot is open."""
        with self._connection() as conn:
            return self._find_conflict(
                conn,
                date_str=date_str,
                time_str=time_str,
                duration_minutes=duration_minutes,
                exclude_booking_id=exclude_booking_id,
            )

    def get_booking(self, booking_id: str) -> BookingRecord | None:
        """Fetch a single booking by ID (case-insensitive)."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM bookings WHERE LOWER(booking_id) = LOWER(?)",
                (booking_id.strip(),),
            ).fetchone()
            return _row_to_booking(row) if row is not None else None

    def list_bookings(self, include_cancelled: bool = True) -> list[BookingRecord]:
        """Return all bookings ordered by date and time."""
        with self._connection() as conn:
            if include_cancelled:
                rows = conn.execute(
                    "SELECT * FROM bookings ORDER BY date_str ASC, time_str ASC, created_at ASC"
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM bookings
                    WHERE status = ?
                    ORDER BY date_str ASC, time_str ASC, created_at ASC
                    """,
                    (STATUS_CONFIRMED,),
                ).fetchall()
            return [_row_to_booking(r) for r in rows]

    def lookup_bookings(self, query: str, include_cancelled: bool = False) -> list[BookingRecord]:
        """Search bookings by booking_id, partial customer name, or phone digits."""
        cleaned = query.strip()
        if not cleaned:
            return []

        escaped = _escape_like(cleaned)
        has_letters = any(ch.isalpha() for ch in cleaned)
        query_digits = _digits_only(cleaned)
        normalized_query_digits = _strip_indian_prefix(query_digits)

        with self._connection() as conn:
            status_clause = "" if include_cancelled else "AND status = ?"
            params: list[str] = [cleaned, f"%{escaped}%"]
            if not include_cancelled:
                params.append(STATUS_CONFIRMED)

            sql = f"""
                SELECT * FROM bookings
                WHERE (
                    LOWER(booking_id) = LOWER(?)
                    OR LOWER(customer_name) LIKE LOWER(?) ESCAPE '\\'
                )
                {status_clause}
                ORDER BY date_str ASC, time_str ASC, created_at ASC
            """
            rows = conn.execute(sql, params).fetchall()
            results = {_row_to_booking(r).booking_id: _row_to_booking(r) for r in rows}

            if not has_letters and len(query_digits) >= 4:
                phone_sql = "SELECT * FROM bookings"
                phone_params: list[str] = []
                if not include_cancelled:
                    phone_sql += " WHERE status = ?"
                    phone_params.append(STATUS_CONFIRMED)
                phone_sql += " ORDER BY date_str ASC, time_str ASC, created_at ASC"

                for row in conn.execute(phone_sql, phone_params).fetchall():
                    stored_digits = _digits_only(row["phone"])
                    stored_trimmed = _strip_indian_prefix(stored_digits)
                    if (
                        query_digits in stored_digits
                        or normalized_query_digits in stored_trimmed
                    ):
                        rec = _row_to_booking(row)
                        results[rec.booking_id] = rec

            return sorted(
                results.values(),
                key=lambda b: (b.date_str, b.time_str, b.created_at),
            )

    def create_booking(
        self,
        customer_name: str,
        phone: str,
        service_name: str,
        date_str: str,
        time_str: str,
        duration_minutes: int,
    ) -> tuple[BookingRecord | None, BookingRecord | None]:
        """Atomically verify availability and persist a new confirmed booking."""
        with self._transaction(immediate=True) as conn:
            conflict = self._find_conflict(
                conn,
                date_str=date_str,
                time_str=time_str,
                duration_minutes=duration_minutes,
            )
            if conflict is not None:
                return None, conflict

            booking_id = self._generate_id(conn, "BK", "bookings", "booking_id")
            created_at = now_iso()
            conn.execute(
                """
                INSERT INTO bookings (
                    booking_id, customer_name, phone, service_name,
                    date_str, time_str, status, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    booking_id,
                    customer_name,
                    phone,
                    service_name,
                    date_str,
                    time_str,
                    STATUS_CONFIRMED,
                    created_at,
                ),
            )
            record = BookingRecord(
                booking_id=booking_id,
                customer_name=customer_name,
                phone=phone,
                service_name=service_name,
                date_str=date_str,
                time_str=time_str,
                status=STATUS_CONFIRMED,
                created_at=created_at,
            )
            return record, None

    def reschedule_booking(
        self,
        booking_id: str,
        new_date_str: str,
        new_time_str: str,
        duration_minutes: int,
    ) -> tuple[BookingRecord | None, BookingRecord | None, str | None]:
        """Atomically reschedule an active booking if the target slot is free."""
        with self._transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM bookings WHERE LOWER(booking_id) = LOWER(?)",
                (booking_id.strip(),),
            ).fetchone()
            if row is None:
                return None, None, "NOT_FOUND"

            existing = _row_to_booking(row)
            if existing.status == STATUS_CANCELLED:
                return None, None, "ALREADY_CANCELLED"

            conflict = self._find_conflict(
                conn,
                date_str=new_date_str,
                time_str=new_time_str,
                duration_minutes=duration_minutes,
                exclude_booking_id=existing.booking_id,
            )
            if conflict is not None:
                return None, conflict, "CONFLICT"

            conn.execute(
                """
                UPDATE bookings
                SET date_str = ?, time_str = ?
                WHERE booking_id = ?
                """,
                (new_date_str, new_time_str, existing.booking_id),
            )
            updated = existing.model_copy(
                update={"date_str": new_date_str, "time_str": new_time_str}
            )
            return updated, None, None

    def cancel_booking(self, booking_id: str) -> tuple[BookingRecord | None, str | None]:
        """Atomically cancel an active booking."""
        with self._transaction(immediate=True) as conn:
            row = conn.execute(
                "SELECT * FROM bookings WHERE LOWER(booking_id) = LOWER(?)",
                (booking_id.strip(),),
            ).fetchone()
            if row is None:
                return None, "NOT_FOUND"

            existing = _row_to_booking(row)
            if existing.status == STATUS_CANCELLED:
                return None, "ALREADY_CANCELLED"

            conn.execute(
                "UPDATE bookings SET status = ? WHERE booking_id = ?",
                (STATUS_CANCELLED, existing.booking_id),
            )
            return existing.model_copy(update={"status": STATUS_CANCELLED}), None

    def create_handoff(
        self,
        reason: str,
        customer_name: str = "",
        phone: str = "",
        summary: str = "",
    ) -> HandoffRecord:
        """Insert a human handoff escalation record."""
        with self._transaction(immediate=True) as conn:
            handoff_id = self._generate_id(conn, "HO", "handoffs", "handoff_id")
            created_at = now_iso()
            conn.execute(
                """
                INSERT INTO handoffs (
                    handoff_id, reason, customer_name, phone, summary, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (handoff_id, reason, customer_name, phone, summary, created_at),
            )
            return HandoffRecord(
                handoff_id=handoff_id,
                reason=reason,
                customer_name=customer_name,
                phone=phone,
                summary=summary,
                created_at=created_at,
            )

    def get_handoff(self, handoff_id: str) -> HandoffRecord | None:
        """Fetch a handoff record by ID."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM handoffs WHERE LOWER(handoff_id) = LOWER(?)",
                (handoff_id.strip(),),
            ).fetchone()
            return _row_to_handoff(row) if row is not None else None

    def list_handoffs(self) -> list[HandoffRecord]:
        """List all handoff records in creation order."""
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM handoffs ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
            return [_row_to_handoff(r) for r in rows]
