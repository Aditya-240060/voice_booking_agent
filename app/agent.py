"""Stateful Hinglish/English conversational voice booking agent with tool calling."""

from __future__ import annotations

from datetime import date, timedelta
import re
import time
from typing import Any, Callable

from google.genai import types

from app.llm import GeminiClient, get_default_llm_client, is_thinking_config_rejected
from app.models import AgentTurnResult, LanguageCode, ToolResponse
from app.tools import BookingToolkit

MAX_TOOL_ROUNDS = 6
MAX_VOICE_OUTPUT_TOKENS = 160

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_HINGLISH_RE = re.compile(
    r"\b(?:"
    r"haan|hanji|nahi|nai|karo|kardo|kar\s+do|karna|chahiye|chaahiye|"
    r"baje|kal|aaj|parso|mera|meri|mujhe|aap|kya|hai|hain|kitne|"
    r"batao|bataiye|theek|thik|shukriya|dhanyawad|namaste|ji|"
    r"subah|shaam|dopahar|ke\s+liye|zaroor|kripya|maaf|samjha|bata"
    r")\b",
    flags=re.IGNORECASE,
)


def infer_language(text: str, hint: LanguageCode = "unknown") -> LanguageCode:
    """Infer caller language from STT hint or lexical cues."""
    if hint in ("en", "hi", "hinglish"):
        return hint
    if _DEVANAGARI_RE.search(text):
        return "hi"
    if _HINGLISH_RE.search(text):
        return "hinglish"
    return "en"


def strip_markdown(text: str) -> str:
    """Strip accidental markdown formatting so output is clean spoken plain text."""
    if not text:
        return ""
    cleaned = text.replace("\r\n", "\n")
    cleaned = re.sub(r"```[a-zA-Z0-9_-]*\n?", "", cleaned)
    cleaned = cleaned.replace("```", "")
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)

    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^(?:[-*+•]|\d+[.)])\s+", "", line)
        lines.append(line)

    joined = " ".join(lines)
    joined = re.sub(r"\*\*([^*]+)\*\*", r"\1", joined)
    joined = re.sub(r"__([^_]+)__", r"\1", joined)
    joined = re.sub(r"\*([^*]+)\*", r"\1", joined)
    joined = re.sub(r"`([^`]+)`", r"\1", joined)
    joined = joined.replace("*", "")
    joined = re.sub(r"\s+", " ", joined).strip()
    return joined


def _build_tool_declarations() -> list[types.FunctionDeclaration]:
    return [
        types.FunctionDeclaration(
            name="list_services",
            description="List all available clinic and salon services, durations, and prices in INR.",
            parameters_json_schema={
                "type": "object",
                "properties": {},
            },
        ),
        types.FunctionDeclaration(
            name="check_availability",
            description=(
                "Check open 30-minute appointment slots on a YYYY-MM-DD date, "
                "optionally tailored to a specific service duration."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "date_str": {
                        "type": "string",
                        "description": "Target date in YYYY-MM-DD format.",
                    },
                    "service_name": {
                        "type": "string",
                        "description": "Optional service name such as Haircut or Facial.",
                    },
                },
                "required": ["date_str"],
            },
        ),
        types.FunctionDeclaration(
            name="lookup_bookings",
            description="Find active bookings by phone number, partial customer name, or booking ID.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Customer phone number, partial/full name, or booking ID (e.g. BK-1001).",
                    }
                },
                "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="create_booking",
            description=(
                "Create a new appointment booking. Always call first with confirmed=false "
                "to validate and obtain the confirmation summary; only pass confirmed=true "
                "after the caller explicitly confirms."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "customer_name": {"type": "string", "description": "Caller full name."},
                    "phone": {"type": "string", "description": "Caller 10-digit phone number."},
                    "service_name": {"type": "string", "description": "Exact service name."},
                    "date_str": {"type": "string", "description": "Appointment date (YYYY-MM-DD)."},
                    "time_str": {"type": "string", "description": "Slot start time in 24-hour HH:MM format."},
                    "confirmed": {
                        "type": "boolean",
                        "description": "Set true ONLY after the caller explicitly confirms the summary.",
                    },
                },
                "required": ["customer_name", "phone", "service_name", "date_str", "time_str"],
            },
        ),
        types.FunctionDeclaration(
            name="reschedule_booking",
            description=(
                "Reschedule an existing active booking to a new date and time. "
                "Always call first with confirmed=false; pass confirmed=true only after caller confirmation."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string", "description": "Existing booking ID (e.g. BK-1001)."},
                    "new_date_str": {"type": "string", "description": "New date in YYYY-MM-DD format."},
                    "new_time_str": {"type": "string", "description": "New start time in 24-hour HH:MM format."},
                    "confirmed": {
                        "type": "boolean",
                        "description": "Set true ONLY after the caller explicitly confirms.",
                    },
                },
                "required": ["booking_id", "new_date_str", "new_time_str"],
            },
        ),
        types.FunctionDeclaration(
            name="cancel_booking",
            description=(
                "Cancel an active booking. Always call first with confirmed=false; "
                "pass confirmed=true only after caller confirmation."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "booking_id": {"type": "string", "description": "Booking ID to cancel."},
                    "confirmed": {
                        "type": "boolean",
                        "description": "Set true ONLY after the caller explicitly confirms.",
                    },
                },
                "required": ["booking_id"],
            },
        ),
        types.FunctionDeclaration(
            name="handoff_to_human",
            description=(
                "Escalate the call to a human receptionist when the caller asks for a human, "
                "after repeated unclear turns, or for unsupported/complex requests."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "reason": {"type": "string", "description": "Short reason for human escalation."},
                    "customer_name": {"type": "string", "description": "Caller name if known."},
                    "phone": {"type": "string", "description": "Caller phone if known."},
                    "summary": {"type": "string", "description": "Brief call context summary."},
                },
                "required": ["reason"],
            },
        ),
    ]


class VoiceBookingAgent:
    """Stateful conversational receptionist backed by Gemini function calling and BookingToolkit."""

    def __init__(
        self,
        toolkit: BookingToolkit,
        llm_client: GeminiClient | None = None,
    ) -> None:
        self.toolkit = toolkit
        self.llm = llm_client or get_default_llm_client()
        self.history: list[types.Content] = []
        self.unclear_count: int = 0
        self.pending_confirmation: dict[str, Any] | None = None
        self.last_language: LanguageCode = "en"
        self.active_handoff_id: str | None = None
        self._supports_thinking_config: bool = True
        self._tools = [types.Tool(function_declarations=_build_tool_declarations())]
        self._tool_dispatch: dict[str, Callable[..., ToolResponse]] = {
            "list_services": self.toolkit.list_services,
            "check_availability": self.toolkit.check_availability,
            "lookup_bookings": self.toolkit.lookup_bookings,
            "create_booking": self.toolkit.create_booking,
            "reschedule_booking": self.toolkit.reschedule_booking,
            "cancel_booking": self.toolkit.cancel_booking,
            "handoff_to_human": self.toolkit.handoff_to_human,
        }

    def reset(self) -> None:
        """Reset conversation history and per-call state."""
        self.history.clear()
        self.unclear_count = 0
        self.pending_confirmation = None
        self.last_language = "en"
        self.active_handoff_id = None

    def _build_system_instruction(self, active_language: LanguageCode) -> str:
        today = date.today()
        tomorrow = today + timedelta(days=1)
        pending_note = ""
        if self.pending_confirmation:
            pending_note = (
                f"\nPending confirmation awaiting caller approval: "
                f"{self.pending_confirmation.get('summary', self.pending_confirmation)}"
            )

        return (
            "You are Maya, a warm, polite Indian receptionist at UrbanCare Clinic & Salon.\n"
            f"Today is {today.isoformat()} ({today.strftime('%A')}); tomorrow is {tomorrow.isoformat()}. "
            "Clinic and salon working hours are 10:00 to 19:00.\n"
            "Guidelines:\n"
            "- Speak naturally in 1 to 2 concise sentences suitable for a live phone call.\n"
            "- Return plain spoken text ONLY: never use markdown, asterisks, bullet points, numbered lists, or emojis.\n"
            f"- Mirror the caller's language (detected: {active_language}). Use clear English for English callers, "
            "or warm polite Hinglish (Romanized Hindi + English) when the caller speaks Hindi or Hinglish.\n"
            "- Handle pauses, hesitations, and clarifications politely.\n"
            "- Always check availability or lookup bookings before assuming slots or IDs.\n"
            "- Before calling create_booking, reschedule_booking, or cancel_booking with confirmed=true, "
            "first call it with confirmed=false, read back all details clearly, and ONLY pass confirmed=true "
            "after the caller explicitly confirms.\n"
            "- Trigger handoff_to_human immediately if the caller asks to speak to a human/manager, "
            "if a request is unsupported (medical emergencies, custom bridal packages, billing disputes), "
            "or after repeated unintelligible turns."
            f"{pending_note}"
        )

    def _unclear_prompt_reply(self, language: LanguageCode) -> str:
        if language in ("hi", "hinglish"):
            return "Maaf kijiye, mujhe aapki aawaz saaf sunai nahi di. Kya aap dubara bol sakte hain?"
        return "Sorry, I didn't catch that clearly. Could you please repeat what you'd like to do?"

    def _handoff_reply(self, language: LanguageCode, handoff_id: str) -> str:
        if language in ("hi", "hinglish"):
            return (
                f"Maaf kijiye, main aapki aawaz theek se samajh nahi paayi. "
                f"Main aapko hamare human receptionist se connect kar rahi hoon, ticket number {handoff_id} hai."
            )
        return (
            f"I'm sorry I'm having trouble hearing you clearly. "
            f"I've created ticket {handoff_id} and am connecting you to a human receptionist now."
        )

    def _already_handed_off_reply(self, language: LanguageCode, handoff_id: str) -> str:
        if language in ("hi", "hinglish"):
            return (
                f"Aapki call pehle hi human receptionist ko transfer ki ja chuki hai, "
                f"ticket number {handoff_id} hai."
            )
        return (
            f"Your call has already been escalated to a human receptionist under ticket {handoff_id}."
        )

    def _extract_known_caller(self) -> tuple[str, str]:
        if isinstance(self.pending_confirmation, dict):
            preview = self.pending_confirmation.get("booking_preview") or self.pending_confirmation.get("booking")
            if isinstance(preview, dict):
                return (
                    str(preview.get("customer_name", "") or ""),
                    str(preview.get("phone", "") or ""),
                )
        return "", ""

    def _build_generate_config(
        self, active_language: LanguageCode, *, include_thinking: bool
    ) -> types.GenerateContentConfig:
        kwargs: dict[str, Any] = {
            "system_instruction": self._build_system_instruction(active_language),
            "tools": self._tools,
            "temperature": 0.3,
            "max_output_tokens": MAX_VOICE_OUTPUT_TOKENS,
        }
        if include_thinking:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        return types.GenerateContentConfig(**kwargs)

    def _generate_with_low_latency(
        self, contents: list[types.Content], active_language: LanguageCode
    ) -> Any:
        if self._supports_thinking_config:
            config = self._build_generate_config(active_language, include_thinking=True)
            try:
                return self.llm.generate_content(contents=contents, config=config)
            except Exception as exc:
                if not is_thinking_config_rejected(exc):
                    raise
                self._supports_thinking_config = False

        fallback_config = self._build_generate_config(active_language, include_thinking=False)
        return self.llm.generate_content(contents=contents, config=fallback_config)

    def _execute_tool_call(self, name: str, args: dict[str, Any]) -> ToolResponse:
        if name == "handoff_to_human" and self.active_handoff_id is not None:
            return ToolResponse(
                ok=True,
                status="HANDOFF_CREATED",
                message=(
                    f"Human handoff ticket {self.active_handoff_id} is already active "
                    "for this call."
                ),
                data={"handoff_id": self.active_handoff_id},
            )
        fn = self._tool_dispatch.get(name)
        if fn is None:
            return ToolResponse(
                ok=False,
                status="NOT_FOUND",
                message=f"Unknown tool '{name}'.",
            )
        try:
            return fn(**args)
        except TypeError as exc:
            return ToolResponse(
                ok=False,
                status="INVALID_INPUT",
                message=f"Invalid arguments for '{name}': {exc}",
            )

    def handle_turn(
        self,
        user_text: str,
        *,
        is_unclear: bool = False,
        language: LanguageCode = "unknown",
    ) -> AgentTurnResult:
        """Process one caller turn and return the agent's spoken reply and tool state."""
        t_start = time.perf_counter()
        cleaned_input = (user_text or "").strip()

        if is_unclear or not cleaned_input:
            self.unclear_count += 1
            active_lang = language if language in ("en", "hi", "hinglish") else self.last_language
            if self.active_handoff_id is not None:
                llm_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return AgentTurnResult(
                    reply_text=self._already_handed_off_reply(active_lang, self.active_handoff_id),
                    language=active_lang,
                    tool_calls=[],
                    needs_confirmation=False,
                    handoff_triggered=True,
                    handoff_id=self.active_handoff_id,
                    llm_ms=llm_ms,
                )
            if self.unclear_count >= 2:
                customer_name, phone = self._extract_known_caller()
                handoff_resp = self.toolkit.handoff_to_human(
                    reason="Two consecutive unclear audio turns",
                    customer_name=customer_name,
                    phone=phone,
                    summary="Caller audio was silent or unintelligible for two consecutive turns.",
                )
                handoff_id = handoff_resp.data.get("handoff_id")
                self.active_handoff_id = str(handoff_id) if handoff_id else None
                tool_entry = {
                    "name": "handoff_to_human",
                    "args": {
                        "reason": "Two consecutive unclear audio turns",
                        "customer_name": customer_name,
                        "phone": phone,
                    },
                    "ok": handoff_resp.ok,
                    "status": handoff_resp.status,
                    "message": handoff_resp.message,
                    "data": handoff_resp.data,
                }
                self.pending_confirmation = None
                llm_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
                return AgentTurnResult(
                    reply_text=self._handoff_reply(active_lang, str(handoff_id or "")),
                    language=active_lang,
                    tool_calls=[tool_entry],
                    needs_confirmation=False,
                    handoff_triggered=True,
                    handoff_id=handoff_id,
                    llm_ms=llm_ms,
                )

            llm_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            return AgentTurnResult(
                reply_text=self._unclear_prompt_reply(active_lang),
                language=active_lang,
                tool_calls=[],
                needs_confirmation=self.pending_confirmation is not None,
                handoff_triggered=False,
                handoff_id=None,
                llm_ms=llm_ms,
            )

        self.unclear_count = 0
        active_lang = infer_language(cleaned_input, hint=language)
        self.last_language = active_lang

        working_history = list(self.history)
        working_history.append(
            types.Content(role="user", parts=[types.Part.from_text(text=cleaned_input)])
        )

        turn_tool_calls: list[dict[str, Any]] = []
        handoff_triggered = False
        handoff_id: str | None = None
        reply_text = ""

        for _ in range(MAX_TOOL_ROUNDS):
            response = self._generate_with_low_latency(working_history, active_lang)
            function_calls = getattr(response, "function_calls", None)

            if function_calls:
                candidates = getattr(response, "candidates", None)
                if candidates and getattr(candidates[0], "content", None) is not None:
                    working_history.append(candidates[0].content)
                else:
                    working_history.append(
                        types.Content(
                            role="model",
                            parts=[types.Part(function_call=fc) for fc in function_calls],
                        )
                    )

                fn_response_parts: list[types.Part] = []
                for fc in function_calls:
                    fn_name = fc.name or ""
                    fn_args = dict(fc.args or {})
                    tool_resp = self._execute_tool_call(fn_name, fn_args)

                    turn_tool_calls.append(
                        {
                            "name": fn_name,
                            "args": fn_args,
                            "ok": tool_resp.ok,
                            "status": tool_resp.status,
                            "message": tool_resp.message,
                            "data": tool_resp.data,
                        }
                    )

                    if tool_resp.status == "NEEDS_CONFIRMATION":
                        self.pending_confirmation = tool_resp.data
                    elif tool_resp.status == "SUCCESS" and fn_name in (
                        "create_booking",
                        "reschedule_booking",
                        "cancel_booking",
                    ):
                        self.pending_confirmation = None
                    elif tool_resp.status == "HANDOFF_CREATED":
                        handoff_triggered = True
                        handoff_id = tool_resp.data.get("handoff_id")
                        if handoff_id:
                            self.active_handoff_id = str(handoff_id)
                        self.pending_confirmation = None

                    fn_response_parts.append(
                        types.Part.from_function_response(
                            name=fn_name,
                            response=tool_resp.model_dump(),
                            id=getattr(fc, "id", None),
                        )
                    )

                working_history.append(
                    types.Content(role="user", parts=fn_response_parts)
                )
                continue

            raw_reply = getattr(response, "text", None) or ""
            reply_text = strip_markdown(raw_reply)
            if not reply_text and turn_tool_calls:
                reply_text = strip_markdown(str(turn_tool_calls[-1].get("message", "")))

            candidates = getattr(response, "candidates", None)
            if candidates and getattr(candidates[0], "content", None) is not None:
                working_history.append(candidates[0].content)
            elif reply_text:
                working_history.append(
                    types.Content(role="model", parts=[types.Part.from_text(text=reply_text)])
                )
            break

        if not reply_text:
            if turn_tool_calls:
                reply_text = strip_markdown(str(turn_tool_calls[-1].get("message", "")))
            if not reply_text:
                reply_text = (
                    "Maaf kijiye, kya aap apna sawaal dobara bata sakte hain?"
                    if active_lang in ("hi", "hinglish")
                    else "Could you please repeat your request so I can help you?"
                )

        self.history = working_history
        reply_lang = infer_language(reply_text, hint=active_lang)
        llm_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return AgentTurnResult(
            reply_text=reply_text,
            language=reply_lang,
            tool_calls=turn_tool_calls,
            needs_confirmation=self.pending_confirmation is not None,
            handoff_triggered=handoff_triggered,
            handoff_id=handoff_id,
            llm_ms=llm_ms,
        )
