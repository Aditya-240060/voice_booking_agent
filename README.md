# UrbanCare Clinic & Salon — Hinglish Voice Booking Agent

An end-to-end, low-latency **English & Hinglish AI voice receptionist** for **UrbanCare Clinic & Salon** (`10:00–19:00 IST`), built with FastAPI WebSockets, Web Audio API (Hands-Free VAD + Push-to-Talk), Google Gemini multimodal STT & function calling, streaming Indian neural TTS (`edge-tts`), deterministic SQLite appointment tools, and a 22-call automated benchmark suite.

![Voice Booking Agent UI](docs/ui_demo.png)

---

## Key Capabilities

- **Bilingual Hinglish & Indian English Receptionist**: Mirrors caller language naturally across English, Hindi, and Romanized Hinglish in 1–2 concise spoken sentences stripped of markdown.
- **Full-Duplex WebSocket Voice Console**:
  - **Hands-Free VAD Mode**: Captures native sample-rate mono 16-bit PCM WAV via Web Audio API (`echoCancellation`, `noiseSuppression`, `autoGainControl`), calibrates ambient room noise for `500 ms` (`threshold = max(0.035, ambientRms * 2.5)`), respects natural pauses (`1200 ms` silence hangover), and enforces a `10 s` utterance cap.
  - **Push-to-Talk (`Hold to Speak`)**: Maintains a `~200 ms` rolling pre-buffer and `~300 ms` post-release tail so opening syllables and trailing words are never clipped (`pointerdown`/`pointerup`, click toggle, or `Space`).
  - **Barge-In Interruption**: Detects caller speech during playback (`>= 350 ms` continuous speech after a `400 ms` startup cooldown) or manual `Interrupt Now`, immediately stopping browser playback, sending `{"type": "barge_in"}`, setting `cancel_event`, cancelling the active `asyncio.Task`, and emitting `{"type": "interrupted"}`.
- **Hard Confirmation Guard & Deterministic SQLite Tools**: Mutating operations (`create_booking`, `reschedule_booking`, `cancel_booking`) never write to SQLite when `confirmed=False`; they validate inputs/slot overlaps and return `NEEDS_CONFIRMATION` for caller read-back first, committing atomically (`BEGIN IMMEDIATE`) only after explicit confirmation.
- **Human Handoff Escalation**: Persists tickets in SQLite `handoffs` on explicit requests, unsupported workflows, or 2 consecutive unclear turns, deduplicates subsequent unclear turns via `active_handoff_id`, highlights the session-only `HUMAN HANDOFF ACTIVE` banner, and pauses VAD listening cleanly after the closing audio finishes.

---

## End-to-End Architecture

```mermaid
flowchart LR
    Mic["Browser Mic (Web Audio PCM WAV)\n500ms Ambient VAD / PTT + 200ms Pre-Roll"] -->|"WS JSON: audio / text / barge_in"| WS["FastAPI WS /ws/call/{session_id}\nasyncio.Task + cancel_event"]
    WS --> STT["app/stt.py\nLocal RMS Gate + Silence Trim (±150ms)\nPeak Norm (0.85) + Gemini STT"]
    STT -->|"STTResult + context_hint"| Agent["app/agent.py\nVoiceBookingAgent (thinking_budget=0,\nmax_output_tokens=160)"]
    Agent <-->|"7 Tools + confirmed Guard"| Tools["app/tools.py & app/db.py\nBookingToolkit + SQLite"]
    Agent -->|"reply + language"| TTS["app/tts.py\nSentence Splitter + edge-tts\n(NeerjaNeural / SwaraNeural)"]
    TTS -->|"audio_chunk (MP3, cancel_event)"| WS
    WS -->|"reply + audio_chunk + turn_complete"| Player["Browser Audio (MSE / Blob)\nLive Transcript, Latency & DB Sidebar"]
```

### Pipeline Modules

| Component | File | Responsibility |
| --- | --- | --- |
| **Data Models** | [`app/models.py`](app/models.py) | Pydantic models: `ServiceInfo`, `BookingRecord`, `ToolResponse`, `HandoffRecord`, `TurnLatency`, `STTResult`, `AgentTurnResult`, `VoiceTurnOutput` |
| **SQLite Layer** | [`app/db.py`](app/db.py) | `BookingDB` managing `services`, `bookings`, and `handoffs`, seeded Indian clinic/salon menu, `10:00–19:00` 30-min slots, overlap detection, and isolated `:memory:`/temp DB support |
| **Booking Tools** | [`app/tools.py`](app/tools.py) | `BookingToolkit` exposing `list_services`, `check_availability`, `lookup_bookings`, `create_booking`, `reschedule_booking`, `cancel_booking`, `handoff_to_human` |
| **Gemini Client** | [`app/llm.py`](app/llm.py) | Reuses a shared `genai.Client` (`25 s` `HttpOptions` timeout), defaults to `gemini-3.5-flash-lite` -> `gemini-3.5-flash` with `429 RESOURCE_EXHAUSTED` fast-fail and `503` retries |
| **Speech-to-Text** | [`app/stt.py`](app/stt.py) | Local WAV RMS silence rejection, leading/trailing silence trimming (`150 ms` pad), `0.85` peak normalization, `data/last_input.wav` capture, `STT_MODEL` (`gemini-3.5-flash` default) with `context_hint` |
| **Voice Agent** | [`app/agent.py`](app/agent.py) | Stateful `VoiceBookingAgent` managing call history, 2-unclear-turn escalation, duplicate handoff guard (`active_handoff_id`), `ThinkingConfig(thinking_budget=0)` fallback guard, and `max_output_tokens=160` |
| **Streaming TTS** | [`app/tts.py`](app/tts.py) | `edge-tts` streaming (`en-IN-NeerjaNeural` / `hi-IN-SwaraNeural`) with sentence chunking and immediate `asyncio.Event` barge-in abort |
| **Call Session** | [`app/voice_pipeline.py`](app/voice_pipeline.py) | `VoiceCallSession` orchestrating `process_audio_turn`, `process_text_turn`, `process_turn_streaming`, exact `time.perf_counter()` latency tracking, and CLI smoke test |
| **FastAPI Server** | [`app/main.py`](app/main.py) | Serves `/`, `/health`, `/api/state`, `/api/reset`, `/static/*`, and full-duplex `WS /ws/call/{session_id}` |
| **Phone Console** | [`static/index.html`](static/index.html), [`static/app.js`](static/app.js), [`static/style.css`](static/style.css) | Dark-mode UI with live RMS meter + threshold marker, ambient VAD / PTT controls, instant Maya greeting, rolling latency breakdown, and auto-refreshing bookings/handoffs sidebar |

### Seeded Services & Sample Schedule

| Service | Duration | Price (INR) |
| --- | ---: | ---: |
| Haircut | 30 min | ₹300 |
| Beard Trim | 30 min | ₹200 |
| Facial | 60 min | ₹800 |
| Dental Checkup | 30 min | ₹500 |
| Skin Consultation | 30 min | ₹600 |

Fresh databases seed 4 sample appointments (`BK-1001`..`BK-1004`) across today and tomorrow within `10:00–19:00` working hours.

---

## Setup & Usage

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` file in the project root:

```env
GEMINI_API_KEY=your_gemini_api_key_here
# Optional STT model override (defaults to gemini-3.5-flash with fallback to gemini-3.5-flash-lite)
# STT_MODEL=gemini-3.5-flash
```

### 2. Run the Live Voice Web Console

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000) in Chrome/Edge/Firefox, click **Start Call**, and speak naturally (or toggle **Push-to-Talk Mode** / use the text input fallback).

### 3. CLI Voice Pipeline Smoke Test

```bash
python -m app.voice_pipeline --text "Kal shaam 5 baje Haircut book karna hai"
python -m app.voice_pipeline --text "List your services" --no-audio
```

### 4. Run Offline Unit Tests (37 Tests)

```bash
python -m unittest discover -s tests -v
```

All 37 tests across `tests/test_part1.py`–`tests/test_part4.py` run completely offline using isolated temporary SQLite databases and mocked Gemini / `edge-tts` clients.

### 5. Generate Test Audio & Run the 22-Call Benchmark

Generate caller audio clips (using `edge-tts`, `numpy` Gaussian noise for `light`/`heavy` noise levels, pure silence/noise WAVs for unclear turns, and optional human recordings in `data/recordings/`):

```bash
python scripts/generate_test_audio.py
```

Run the benchmark evaluation against isolated temporary SQLite databases per call:

```bash
# Fast LLM + streaming TTS evaluation (text mode)
python evaluate.py --mode text --output eval_results.json

# Full end-to-end audio evaluation (STT + LLM + TTS)
python evaluate.py --mode audio --output eval_results_audio.json

# Partial / rate-limited runs with resume support
python evaluate.py --mode text --limit 10 --delay 1.0 --output eval_results.json
python evaluate.py --mode text --resume --delay 1.0 --output eval_results.json
```

---

## Benchmark Results (`eval_results.json`)

Measured across all **22 multi-turn scenarios** in [`data/test_calls.json`](data/test_calls.json) (`--mode text`, isolated SQLite DB per call, live Gemini API + streaming `edge-tts`):

| Metric | Result |
| --- | ---: |
| **Total Calls Evaluated** | 22 |
| **Passed Calls** | 19 |
| **Overall Task Success Rate** | **86.36%** |
| **Confirmation Compliance Rate** | **100.0%** |
| **Handoff Accuracy** | **95.45%** |
| **Barge-in Cancellation Accuracy** | **100.0%** |
| **Avg STT Latency** *(text mode)* | 0.0 ms |
| **Avg LLM Latency** | 8209.07 ms |
| **Avg TTS First-Audio Latency** | 1782.59 ms |
| **Avg Total Turn Latency** | 9991.66 ms |

### Category-Wise Pass Rate

| Category | Passed | Total | Pass Rate |
| --- | ---: | ---: | ---: |
| `booking_english` | 3 | 3 | 100.0% |
| `booking_hinglish` | 3 | 3 | 100.0% |
| `reschedule` | 3 | 3 | 100.0% |
| `cancel` | 3 | 3 | 100.0% |
| `conflict_availability` | 1 | 3 | 33.33% |
| `barge_in` | 3 | 3 | 100.0% |
| `handoff_unclear` | 3 | 4 | 75.0% |

> **Observed Benchmark Failure Breakdown:**
> - `call_14_conflict_facial_overlap_hi`: Agent proactively called `check_availability`, caught the busy `14:30` Facial slot, offered alternatives, and booked `16:30` after confirmation; failed the strict test assertion expecting a direct `CONFLICT` tool status.
> - `call_15_past_date_rejection`: Agent refused yesterday's booking in spoken dialogue without invoking `create_booking`, so the `INVALID_INPUT` tool status assertion did not fire.
> - `call_22_explicit_handoff_hinglish`: Agent verbally agreed to transfer to a human receptionist without executing the `handoff_to_human` tool call (`handoffs=0`).
