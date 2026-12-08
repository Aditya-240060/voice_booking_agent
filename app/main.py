"""FastAPI and WebSocket server for the UrbanCare Voice Booking Agent."""

from __future__ import annotations

import asyncio
import base64
import binascii
from contextlib import asynccontextmanager, suppress
import json
import logging
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.db import BookingDB
from app.llm import GeminiClient, get_default_llm_client
from app.voice_pipeline import VoiceCallSession

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def _configure_app_logging() -> None:
    app_logger = logging.getLogger("app")
    if not logging.getLogger().handlers and not app_logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
        )
        app_logger.addHandler(handler)
    app_logger.setLevel(logging.INFO)


_configure_app_logging()


def create_app(
    *,
    db_path: str | Path = "data/bookings.db",
    db: BookingDB | None = None,
    llm_client: GeminiClient | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    owns_db = db is None
    shared_db = db if db is not None else BookingDB(db_path=db_path)
    shared_llm = llm_client if llm_client is not None else get_default_llm_client()
    sessions: dict[str, VoiceCallSession] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if owns_db:
                shared_db.close()

    fastapi_app = FastAPI(
        title="UrbanCare Clinic & Salon Voice Booking Agent",
        lifespan=lifespan,
    )
    fastapi_app.state.db = shared_db
    fastapi_app.state.llm_client = shared_llm
    fastapi_app.state.sessions = sessions

    STATIC_DIR.mkdir(parents=True, exist_ok=True)
    fastapi_app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    def get_or_create_session(session_id: str) -> VoiceCallSession:
        session = sessions.get(session_id)
        if session is None:
            session = VoiceCallSession(db=shared_db, llm_client=shared_llm)
            sessions[session_id] = session
        return session

    @fastapi_app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @fastapi_app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @fastapi_app.get("/api/state")
    async def get_state() -> dict[str, Any]:
        return {
            "services": [s.model_dump() for s in shared_db.list_services()],
            "bookings": [b.model_dump() for b in shared_db.list_bookings(include_cancelled=True)],
            "handoffs": [h.model_dump() for h in shared_db.list_handoffs()],
        }

    @fastapi_app.post("/api/reset")
    async def reset_session(request: Request, session_id: str | None = None) -> dict[str, Any]:
        target_id = session_id
        if target_id is None:
            raw_body = await request.body()
            if raw_body:
                try:
                    parsed = json.loads(raw_body)
                    if isinstance(parsed, dict):
                        target_id = parsed.get("session_id")
                except json.JSONDecodeError:
                    target_id = None

        if target_id:
            if target_id in sessions:
                sessions[target_id].reset()
            return {"status": "ok", "reset": True, "session_id": target_id}

        for sess in sessions.values():
            sess.reset()
        return {"status": "ok", "reset": True, "session_id": None}

    @fastapi_app.websocket("/ws/call/{session_id}")
    async def call_websocket(websocket: WebSocket, session_id: str) -> None:
        await websocket.accept()
        session = get_or_create_session(session_id)
        send_lock = asyncio.Lock()
        active_task: asyncio.Task[None] | None = None
        active_cancel_event: asyncio.Event | None = None

        async def send_json_safe(payload: dict[str, Any]) -> None:
            async with send_lock:
                await websocket.send_json(payload)

        async def interrupt_active_turn(*, emit_listening: bool = True) -> None:
            nonlocal active_task, active_cancel_event
            had_active = active_task is not None and not active_task.done()
            if active_cancel_event is not None:
                active_cancel_event.set()
            if active_task is not None and not active_task.done():
                active_task.cancel()
                with suppress(asyncio.CancelledError):
                    await active_task
            active_task = None
            active_cancel_event = None
            if had_active or emit_listening:
                await send_json_safe({"type": "interrupted"})
                if emit_listening:
                    idle_state = "handoff" if session.agent.active_handoff_id else "listening"
                    await send_json_safe({"type": "status", "state": idle_state})

        async def run_turn(
            *,
            cancel_event: asyncio.Event,
            audio_bytes: bytes | None = None,
            mime_type: str = "audio/wav",
            text: str | None = None,
            generate_audio: bool = True,
        ) -> None:
            try:
                async for event in session.process_turn_streaming(
                    audio_bytes=audio_bytes,
                    mime_type=mime_type,
                    text=text,
                    generate_audio=generate_audio,
                    cancel_event=cancel_event,
                ):
                    if cancel_event.is_set():
                        break
                    if event["type"] == "audio_chunk":
                        outbound: dict[str, Any] = {
                            "type": "audio_chunk",
                            "data_b64": base64.b64encode(event["audio_bytes"]).decode("ascii"),
                            "mime_type": event["mime_type"],
                            "seq": event["seq"],
                        }
                    else:
                        outbound = event
                    await send_json_safe(outbound)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not cancel_event.is_set():
                    await send_json_safe({"type": "error", "message": str(exc)})
                    idle_state = "handoff" if session.agent.active_handoff_id else "listening"
                    await send_json_safe({"type": "status", "state": idle_state})

        await send_json_safe({"type": "status", "state": "listening"})

        try:
            while True:
                msg = await websocket.receive_json()
                msg_type = str(msg.get("type", "")).strip().lower()

                if msg_type == "barge_in":
                    await interrupt_active_turn(emit_listening=True)
                    continue

                if msg_type == "audio":
                    raw_b64 = msg.get("data_b64", "")
                    mime_type = str(msg.get("mime_type") or "audio/wav")
                    generate_audio = bool(msg.get("generate_audio", True))
                    try:
                        audio_bytes = base64.b64decode(raw_b64, validate=True)
                    except (binascii.Error, ValueError, TypeError):
                        await send_json_safe(
                            {"type": "error", "message": "Invalid base64 audio payload."}
                        )
                        continue

                    if active_task is not None and not active_task.done():
                        await interrupt_active_turn(emit_listening=False)

                    cancel_event = asyncio.Event()
                    active_cancel_event = cancel_event
                    active_task = asyncio.create_task(
                        run_turn(
                            cancel_event=cancel_event,
                            audio_bytes=audio_bytes,
                            mime_type=mime_type,
                            generate_audio=generate_audio,
                        )
                    )
                    continue

                if msg_type == "text":
                    text_val = str(msg.get("text", ""))
                    generate_audio = bool(msg.get("generate_audio", True))
                    if not text_val.strip():
                        await send_json_safe(
                            {"type": "error", "message": "Text message cannot be empty."}
                        )
                        continue

                    if active_task is not None and not active_task.done():
                        await interrupt_active_turn(emit_listening=False)

                    cancel_event = asyncio.Event()
                    active_cancel_event = cancel_event
                    active_task = asyncio.create_task(
                        run_turn(
                            cancel_event=cancel_event,
                            text=text_val,
                            generate_audio=generate_audio,
                        )
                    )
                    continue

                await send_json_safe(
                    {"type": "error", "message": f"Unsupported message type '{msg_type}'."}
                )
        except WebSocketDisconnect:
            pass
        finally:
            if active_cancel_event is not None:
                active_cancel_event.set()
            if active_task is not None and not active_task.done():
                active_task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await active_task

    return fastapi_app


app = create_app()
