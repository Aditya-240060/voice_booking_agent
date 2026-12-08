"""Pydantic data models for services, bookings, tool responses, handoffs, and latency."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

ToolStatus = Literal[
    "SUCCESS",
    "NEEDS_CONFIRMATION",
    "CONFLICT",
    "NOT_FOUND",
    "INVALID_INPUT",
    "HANDOFF_CREATED",
]


class ServiceInfo(BaseModel):
    """Represents a bookable clinic or salon service."""

    name: str
    duration_minutes: int = Field(gt=0)
    price_inr: int = Field(ge=0)


class BookingRecord(BaseModel):
    """Represents a persisted appointment booking."""

    booking_id: str
    customer_name: str
    phone: str
    service_name: str
    date_str: str
    time_str: str
    status: str = "confirmed"
    created_at: str


class ToolResponse(BaseModel):
    """Structured deterministic response returned by BookingToolkit tools."""

    ok: bool
    status: ToolStatus
    message: str
    data: dict[str, Any] = Field(default_factory=dict)

    @field_validator("data", mode="before")
    @classmethod
    def _coerce_none_data(cls, value: Any) -> Any:
        if value is None:
            return {}
        return value


class HandoffRecord(BaseModel):
    """Represents a human handoff escalation ticket."""

    handoff_id: str
    reason: str
    customer_name: str = ""
    phone: str = ""
    summary: str = ""
    created_at: str


class TurnLatency(BaseModel):
    """Latency breakdown for a single conversational voice turn."""

    stt_ms: float = 0.0
    llm_ms: float = 0.0
    tts_first_audio_ms: float = 0.0
    total_ms: float = 0.0
