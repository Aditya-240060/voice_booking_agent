(() => {
  "use strict";

  const TARGET_SAMPLE_RATE = 16000;
  const AMBIENT_CALIBRATION_MS = 500;
  const DEFAULT_SPEECH_THRESHOLD = 0.035;
  const SILENCE_THRESHOLD_RATIO = 0.7;
  const BARGE_IN_RMS_THRESHOLD = 0.065;
  const BARGE_IN_HOLD_MS = 350;
  const PLAYBACK_STARTUP_COOLDOWN_MS = 400;
  const PLAYBACK_TAIL_COOLDOWN_MS = 300;
  const SILENCE_HANGOVER_MS = 1200;
  const MAX_UTTERANCE_MS = 10000;
  const MIN_SPEECH_DURATION_MS = 450;
  const MIN_ACTIVE_SPAN_MS = 200;
  const MIN_AUDIO_RMS = 0.008;
  const PRE_ROLL_SECONDS = 0.2;
  const TAIL_PADDING_SECONDS = 0.15;
  const MIN_PTT_AUDIO_RMS = 0.004;
  const PTT_HOLD_THRESHOLD_MS = 250;
  const PTT_RELEASE_TAIL_MS = 300;
  const LIVE_CALL_GREETING =
    "Namaste! UrbanCare Clinic & Salon mein aapka swagat hai, main Maya hoon. Aaj main aapki kaise madad kar sakti hoon?";

  const el = {
    callToggleBtn: document.getElementById("callToggleBtn"),
    pttToggle: document.getElementById("pttToggle"),
    pttHoldBtn: document.getElementById("pttHoldBtn"),
    interruptBtn: document.getElementById("interruptBtn"),
    resetSessionBtn: document.getElementById("resetSessionBtn"),
    refreshStateBtn: document.getElementById("refreshStateBtn"),
    agentStatePill: document.getElementById("agentStatePill"),
    agentStateText: document.getElementById("agentStateText"),
    sessionLabel: document.getElementById("sessionLabel"),
    micBadge: document.getElementById("micBadge"),
    vadMeterFill: document.getElementById("vadMeterFill"),
    vadThresholdMarker: document.getElementById("vadThresholdMarker"),
    rmsReadout: document.getElementById("rmsReadout"),
    transcriptLog: document.getElementById("transcriptLog"),
    textForm: document.getElementById("textForm"),
    textInput: document.getElementById("textInput"),
    textAudioCheckbox: document.getElementById("textAudioCheckbox"),
    lastLatencyRow: document.getElementById("lastLatencyRow"),
    avgLatencyRow: document.getElementById("avgLatencyRow"),
    turnCount: document.getElementById("turnCount"),
    bookingsList: document.getElementById("bookingsList"),
    handoffsList: document.getElementById("handoffsList"),
    handoffCountBadge: document.getElementById("handoffCountBadge"),
    handoffBanner: document.getElementById("handoffBanner"),
    handoffBannerText: document.getElementById("handoffBannerText"),
    servicesList: document.getElementById("servicesList"),
  };

  let sessionId = createSessionId();
  let ws = null;
  let callActive = false;
  let turnInFlight = false;
  let agentSpeaking = false;
  let handoffActive = false;
  let handoffPendingPause = false;
  let vadPaused = false;

  // Web Audio capture state
  let micStream = null;
  let audioCtx = null;
  let sourceNode = null;
  let processorNode = null;
  let capturedSampleRate = TARGET_SAMPLE_RATE;
  let preRollChunks = [];
  let preRollSampleCount = 0;
  let recordedChunks = [];
  let recordedSampleCount = 0;
  let activeSpeechStartSample = 0;
  let lastVoicedSampleEnd = 0;
  let isCapturingSpeech = false;
  let lastSpeechTs = 0;
  let speechStartTs = 0;
  let bargeSpeechStartTs = 0;
  let isCalibratingAmbient = false;
  let ambientCalibrationStartTs = 0;
  let ambientRmsSum = 0;
  let ambientFrameCount = 0;
  let ambientRms = 0.01;
  let speechThreshold = DEFAULT_SPEECH_THRESHOLD;
  let silenceThreshold = DEFAULT_SPEECH_THRESHOLD * SILENCE_THRESHOLD_RATIO;
  let pttHoldStartedAt = 0;
  let pttPointerActive = false;
  let pttStopOnRelease = false;
  let pttReleaseTimer = null;

  // Streaming MP3 playback state
  let activeAudioEl = null;
  let activeMediaSource = null;
  let activeSourceBuffer = null;
  let activeObjectUrl = null;
  let msePendingChunks = [];
  let mseEnded = false;
  let fallbackAudioChunks = [];
  let usingMsePlayback = false;
  let playbackStopped = false;
  let isPlaybackActive = false;
  let playbackStartedAt = 0;
  let playbackEndedAt = 0;

  const latencyHistory = [];

  function createSessionId() {
    return "call-" + Math.random().toString(36).slice(2, 10);
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function setAgentState(state) {
    const valid = ["idle", "listening", "thinking", "speaking", "handoff"];
    const clean = valid.includes(state) ? state : "idle";
    el.agentStatePill.className = "status-pill state-" + clean;
    const labelMap = {
      idle: "Idle",
      listening: "Listening",
      thinking: "Thinking...",
      speaking: "Speaking",
      handoff: "Human Handoff",
    };
    el.agentStateText.textContent = labelMap[clean];
    turnInFlight = clean === "thinking" || clean === "speaking";
    agentSpeaking = clean === "speaking";
    el.interruptBtn.disabled = handoffActive || (!callActive && !turnInFlight && !agentSpeaking);
  }

  function setMicBadge(mode, text) {
    el.micBadge.className = "mic-badge " + mode;
    el.micBadge.textContent = text;
  }

  function clearEmptyState() {
    const empty = el.transcriptLog.querySelector(".empty-state");
    if (empty) empty.remove();
  }

  function appendCallerBubble(text, language, isUnclear) {
    clearEmptyState();
    const div = document.createElement("div");
    div.className = "bubble bubble-caller";
    const badges = [];
    if (language && language !== "unknown") {
      badges.push(`<span class="tag">${escapeHtml(language.toUpperCase())}</span>`);
    }
    if (isUnclear) {
      badges.push(`<span class="tag tag-warn">UNCLEAR</span>`);
    }
    div.innerHTML = `
      <div class="bubble-meta"><span>Caller</span>${badges.join("")}</div>
      <div>${escapeHtml(text || "(unclear / silent audio)")}</div>
    `;
    el.transcriptLog.appendChild(div);
    el.transcriptLog.scrollTop = el.transcriptLog.scrollHeight;
  }

  function appendAgentBubble(replyEvent) {
    clearEmptyState();
    const div = document.createElement("div");
    div.className = "bubble bubble-agent";
    const langTag = replyEvent.language
      ? `<span class="tag">${escapeHtml(String(replyEvent.language).toUpperCase())}</span>`
      : "";
    const confirmTag = replyEvent.needs_confirmation
      ? `<span class="tag tag-warn">AWAITING CONFIRMATION</span>`
      : "";
    const handoffTag = replyEvent.handoff_triggered
      ? `<span class="tag tag-danger">HANDOFF</span>`
      : "";

    const toolBadges = (replyEvent.tool_calls || [])
      .map((tc) => {
        const cls =
          tc.status === "SUCCESS"
            ? "tag-ok"
            : tc.status === "HANDOFF_CREATED"
            ? "tag-danger"
            : tc.status === "NEEDS_CONFIRMATION"
            ? "tag-warn"
            : "";
        return `<span class="tag ${cls}">${escapeHtml(tc.name)} &rarr; ${escapeHtml(tc.status)}</span>`;
      })
      .join("");

    div.innerHTML = `
      <div class="bubble-meta"><span>Maya (UrbanCare)</span>${langTag}${confirmTag}${handoffTag}</div>
      <div>${escapeHtml(replyEvent.text)}</div>
      ${toolBadges ? `<div class="tool-badges">${toolBadges}</div>` : ""}
    `;
    el.transcriptLog.appendChild(div);
    el.transcriptLog.scrollTop = el.transcriptLog.scrollHeight;
  }

  function appendSystemNote(text) {
    clearEmptyState();
    const div = document.createElement("div");
    div.className = "bubble bubble-system";
    div.textContent = text;
    el.transcriptLog.appendChild(div);
    el.transcriptLog.scrollTop = el.transcriptLog.scrollHeight;
  }

  function renderLatencyRow(container, lat) {
    if (!lat) return;
    container.innerHTML = `
      <span>STT: <strong>${Number(lat.stt_ms).toFixed(0)} ms</strong></span>
      <span>LLM: <strong>${Number(lat.llm_ms).toFixed(0)} ms</strong></span>
      <span>TTS First: <strong>${Number(lat.tts_first_audio_ms).toFixed(0)} ms</strong></span>
      <span>Total: <strong>${Number(lat.total_ms).toFixed(0)} ms</strong></span>
    `;
  }

  function recordLatency(lat) {
    if (!lat) return;
    latencyHistory.push(lat);
    renderLatencyRow(el.lastLatencyRow, lat);
    const n = latencyHistory.length;
    el.turnCount.textContent = String(n);
    const sum = latencyHistory.reduce(
      (acc, item) => ({
        stt_ms: acc.stt_ms + Number(item.stt_ms || 0),
        llm_ms: acc.llm_ms + Number(item.llm_ms || 0),
        tts_first_audio_ms: acc.tts_first_audio_ms + Number(item.tts_first_audio_ms || 0),
        total_ms: acc.total_ms + Number(item.total_ms || 0),
      }),
      { stt_ms: 0, llm_ms: 0, tts_first_audio_ms: 0, total_ms: 0 }
    );
    renderLatencyRow(el.avgLatencyRow, {
      stt_ms: sum.stt_ms / n,
      llm_ms: sum.llm_ms / n,
      tts_first_audio_ms: sum.tts_first_audio_ms / n,
      total_ms: sum.total_ms / n,
    });
  }

  // --- Audio Playback & Immediate Stop ---

  function base64ToUint8Array(b64) {
    const binary = atob(b64);
    const len = binary.length;
    const bytes = new Uint8Array(len);
    for (let i = 0; i < len; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  }

  function uint8ArrayToBase64(bytes) {
    const chunkSize = 0x8000;
    let result = "";
    for (let i = 0; i < bytes.length; i += chunkSize) {
      result += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }
    return btoa(result);
  }

  function finalizeHandoffPause() {
    handoffPendingPause = false;
    handoffActive = true;
    vadPaused = true;
    callActive = false;
    stopMicrophone();
    setMicBadge("mic-off", "VAD Paused (Handoff)");
    el.callToggleBtn.textContent = "Start Call";
    el.callToggleBtn.classList.remove("btn-danger");
    el.callToggleBtn.classList.add("btn-primary");
    el.pttHoldBtn.classList.remove("recording-active");
    el.pttHoldBtn.textContent = "Hold to Speak";
    el.pttHoldBtn.disabled = true;
    el.interruptBtn.disabled = true;
    setAgentState("handoff");
    appendSystemNote(
      "Hands-free listening paused after human handoff. Click Reset Call or Start Call for a new call."
    );
  }

  function onPlaybackFinished() {
    isPlaybackActive = false;
    agentSpeaking = false;
    playbackEndedAt = performance.now();
    if (handoffPendingPause) {
      finalizeHandoffPause();
    }
  }

  function stopPlayback() {
    playbackStopped = true;
    isPlaybackActive = false;
    agentSpeaking = false;
    playbackEndedAt = performance.now();
    msePendingChunks = [];
    fallbackAudioChunks = [];
    mseEnded = true;

    if (activeAudioEl) {
      try {
        activeAudioEl.onended = null;
        activeAudioEl.onerror = null;
        activeAudioEl.pause();
        activeAudioEl.removeAttribute("src");
        activeAudioEl.load();
      } catch (_) {}
      activeAudioEl = null;
    }
    if (activeMediaSource && activeMediaSource.readyState === "open") {
      try {
        if (activeSourceBuffer && activeSourceBuffer.updating) {
          activeSourceBuffer.abort();
        }
        activeMediaSource.endOfStream();
      } catch (_) {}
    }
    activeMediaSource = null;
    activeSourceBuffer = null;
    usingMsePlayback = false;

    if (activeObjectUrl) {
      URL.revokeObjectURL(activeObjectUrl);
      activeObjectUrl = null;
    }
  }

  function flushMseQueue() {
    if (!activeSourceBuffer || activeSourceBuffer.updating || playbackStopped) {
      return;
    }
    if (msePendingChunks.length > 0) {
      const next = msePendingChunks.shift();
      try {
        activeSourceBuffer.appendBuffer(next);
      } catch (_) {
        usingMsePlayback = false;
      }
    } else if (mseEnded && activeMediaSource && activeMediaSource.readyState === "open") {
      try {
        activeMediaSource.endOfStream();
      } catch (_) {}
    }
  }

  function beginAudioStream() {
    stopPlayback();
    playbackStopped = false;
    mseEnded = false;
    fallbackAudioChunks = [];
    msePendingChunks = [];
    isPlaybackActive = true;
    playbackStartedAt = performance.now();

    if ("MediaSource" in window && MediaSource.isTypeSupported("audio/mpeg")) {
      try {
        usingMsePlayback = true;
        const ms = new MediaSource();
        const audio = new Audio();
        activeMediaSource = ms;
        activeAudioEl = audio;
        activeObjectUrl = URL.createObjectURL(ms);
        audio.src = activeObjectUrl;

        audio.onended = onPlaybackFinished;
        audio.onerror = onPlaybackFinished;

        ms.addEventListener("sourceopen", () => {
          if (playbackStopped || activeMediaSource !== ms) return;
          try {
            const sb = ms.addSourceBuffer("audio/mpeg");
            activeSourceBuffer = sb;
            sb.addEventListener("updateend", flushMseQueue);
            flushMseQueue();
          } catch (_) {
            usingMsePlayback = false;
          }
        });

        audio.play().catch(() => {});
        return;
      } catch (_) {
        usingMsePlayback = false;
      }
    }
    usingMsePlayback = false;
  }

  function handleIncomingAudioChunk(b64) {
    if (playbackStopped) return;
    if (!activeAudioEl && !fallbackAudioChunks.length && !usingMsePlayback) {
      beginAudioStream();
    }
    const bytes = base64ToUint8Array(b64);
    fallbackAudioChunks.push(bytes);

    if (usingMsePlayback) {
      msePendingChunks.push(bytes);
      flushMseQueue();
      if (activeAudioEl && activeAudioEl.paused) {
        activeAudioEl.play().catch(() => {});
      }
    }
  }

  function finishAudioStream() {
    mseEnded = true;
    if (playbackStopped) {
      if (handoffPendingPause) {
        finalizeHandoffPause();
      }
      return;
    }

    if (fallbackAudioChunks.length === 0) {
      onPlaybackFinished();
      return;
    }

    if (usingMsePlayback) {
      flushMseQueue();
      if (usingMsePlayback) {
        if (activeAudioEl && activeAudioEl.paused) {
          activeAudioEl.play().catch(() => {
            onPlaybackFinished();
          });
        }
        return;
      }
    }

    const blob = new Blob(fallbackAudioChunks, { type: "audio/mpeg" });
    const url = URL.createObjectURL(blob);
    const audio = new Audio(url);
    activeObjectUrl = url;
    activeAudioEl = audio;
    playbackStartedAt = performance.now();
    isPlaybackActive = true;
    audio.onended = onPlaybackFinished;
    audio.onerror = onPlaybackFinished;
    audio.play().catch(() => {
      onPlaybackFinished();
    });
  }

  // --- Native-Rate Mono PCM WAV Encoding & VAD ---

  function encodeWav(chunks, totalSamples, sampleRate) {
    const rate = Math.max(8000, Math.round(sampleRate || TARGET_SAMPLE_RATE));
    const buffer = new ArrayBuffer(44 + totalSamples * 2);
    const view = new DataView(buffer);

    function writeString(offset, str) {
      for (let i = 0; i < str.length; i += 1) {
        view.setUint8(offset + i, str.charCodeAt(i));
      }
    }

    writeString(0, "RIFF");
    view.setUint32(4, 36 + totalSamples * 2, true);
    writeString(8, "WAVE");
    writeString(12, "fmt ");
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true); // PCM
    view.setUint16(22, 1, true); // Mono
    view.setUint32(24, rate, true);
    view.setUint32(28, rate * 2, true);
    view.setUint16(32, 2, true);
    view.setUint16(34, 16, true);
    writeString(36, "data");
    view.setUint32(40, totalSamples * 2, true);

    let offset = 44;
    for (const chunk of chunks) {
      for (let i = 0; i < chunk.length; i += 1) {
        const clamped = Math.max(-1, Math.min(1, chunk[i]));
        view.setInt16(offset, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
        offset += 2;
      }
    }
    return new Uint8Array(buffer);
  }

  function pushPreRoll(chunk) {
    const maxSamples = Math.round(PRE_ROLL_SECONDS * capturedSampleRate);
    preRollChunks.push(chunk);
    preRollSampleCount += chunk.length;
    while (preRollSampleCount > maxSamples && preRollChunks.length > 1) {
      const removed = preRollChunks.shift();
      preRollSampleCount -= removed.length;
    }
  }

  function startSpeechCapture() {
    if (isCapturingSpeech) return;
    isCapturingSpeech = true;
    speechStartTs = performance.now();
    lastSpeechTs = speechStartTs;
    recordedChunks = preRollChunks.slice();
    recordedSampleCount = preRollSampleCount;
    activeSpeechStartSample = preRollSampleCount;
    lastVoicedSampleEnd = preRollSampleCount;
    setMicBadge("mic-recording", "Capturing Speech...");
  }

  function flattenAndTrimChunks(chunks, totalSamples, limitSamples) {
    const targetLen = Math.min(totalSamples, Math.max(0, limitSamples));
    const merged = new Float32Array(targetLen);
    let writeOffset = 0;
    for (const chunk of chunks) {
      if (writeOffset >= targetLen) break;
      const remaining = targetLen - writeOffset;
      if (chunk.length <= remaining) {
        merged.set(chunk, writeOffset);
        writeOffset += chunk.length;
      } else {
        merged.set(chunk.subarray(0, remaining), writeOffset);
        writeOffset += remaining;
      }
    }
    return merged;
  }

  function computeRms(samples) {
    if (!samples.length) return 0;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i += 1) {
      sumSq += samples[i] * samples[i];
    }
    return Math.sqrt(sumSq / samples.length);
  }

  function flushCapturedSpeech() {
    if (!isCapturingSpeech) return;
    isCapturingSpeech = false;
    const chunks = recordedChunks;
    const totalSamples = recordedSampleCount;
    const speechStartSample = activeSpeechStartSample;
    const voicedEndSample = lastVoicedSampleEnd;
    recordedChunks = [];
    recordedSampleCount = 0;
    activeSpeechStartSample = 0;
    lastVoicedSampleEnd = 0;

    if (callActive && !vadPaused) {
      setMicBadge("mic-live", el.pttToggle.checked ? "Mic Ready (PTT)" : "VAD Listening");
    }

    const isPtt = el.pttToggle.checked;
    const tailSamples = Math.round(TAIL_PADDING_SECONDS * capturedSampleRate);
    const trimLimit = isPtt ? totalSamples : Math.min(totalSamples, voicedEndSample + tailSamples);
    const trimmedSamples = flattenAndTrimChunks(chunks, totalSamples, trimLimit);
    const trimmedDurationMs = (trimmedSamples.length / capturedSampleRate) * 1000;
    const activeSpanMs = ((voicedEndSample - speechStartSample) / capturedSampleRate) * 1000;
    const audioRms = computeRms(trimmedSamples);
    const minRms = isPtt ? MIN_PTT_AUDIO_RMS : MIN_AUDIO_RMS;

    // Drop ultra-short (<450ms) or near-silent audio blobs locally without hitting STT/WS.
    if (
      trimmedDurationMs < MIN_SPEECH_DURATION_MS ||
      (!isPtt && activeSpanMs < MIN_ACTIVE_SPAN_MS) ||
      audioRms < minRms ||
      !ws ||
      ws.readyState !== WebSocket.OPEN
    ) {
      return;
    }

    const wavBytes = encodeWav([trimmedSamples], trimmedSamples.length, capturedSampleRate);
    const dataB64 = uint8ArrayToBase64(wavBytes);
    ws.send(JSON.stringify({ type: "audio", data_b64: dataB64, mime_type: "audio/wav" }));
  }

  function sendBargeIn() {
    if (handoffActive) return;
    stopPlayback();
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "barge_in" }));
    }
  }

  function updateThresholdMarker() {
    if (!el.vadThresholdMarker) return;
    const pct = Math.min(95, Math.max(5, Math.round((speechThreshold / 0.12) * 100)));
    el.vadThresholdMarker.style.left = pct + "%";
    el.vadThresholdMarker.title = `Speech threshold: ${speechThreshold.toFixed(3)} (silence: ${silenceThreshold.toFixed(3)})`;
  }

  function startAmbientCalibration() {
    isCalibratingAmbient = true;
    ambientCalibrationStartTs = performance.now();
    ambientRmsSum = 0;
    ambientFrameCount = 0;
    speechThreshold = DEFAULT_SPEECH_THRESHOLD;
    silenceThreshold = speechThreshold * SILENCE_THRESHOLD_RATIO;
    updateThresholdMarker();
    if (callActive && !el.pttToggle.checked && !vadPaused) {
      setMicBadge("mic-live", "Calibrating Mic...");
    }
  }

  function onAudioFrame(inputFloat32, sampleRate) {
    if (handoffActive || vadPaused) {
      el.vadMeterFill.style.width = "0%";
      if (el.rmsReadout) el.rmsReadout.textContent = "RMS 0.000";
      return;
    }

    capturedSampleRate = sampleRate || capturedSampleRate || TARGET_SAMPLE_RATE;
    const rms = computeRms(inputFloat32);
    const pct = Math.min(100, Math.round((rms / 0.12) * 100));
    el.vadMeterFill.style.width = pct + "%";
    if (el.rmsReadout) {
      el.rmsReadout.textContent = `RMS ${rms.toFixed(3)}`;
    }

    pushPreRoll(inputFloat32);

    const now = performance.now();
    if (el.pttToggle.checked) {
      isCalibratingAmbient = false;
      if (isCapturingSpeech) {
        recordedChunks.push(inputFloat32);
        recordedSampleCount += inputFloat32.length;
        if (rms >= silenceThreshold) {
          lastVoicedSampleEnd = recordedSampleCount;
        }
        if (now - speechStartTs >= MAX_UTTERANCE_MS) {
          endPttSpeak(true);
        }
      }
      return;
    }

    if (isCalibratingAmbient) {
      ambientRmsSum += rms;
      ambientFrameCount += 1;
      if (now - ambientCalibrationStartTs >= AMBIENT_CALIBRATION_MS) {
        isCalibratingAmbient = false;
        ambientRms = ambientFrameCount > 0 ? ambientRmsSum / ambientFrameCount : 0.01;
        speechThreshold = Math.max(DEFAULT_SPEECH_THRESHOLD, ambientRms * 2.5);
        silenceThreshold = speechThreshold * SILENCE_THRESHOLD_RATIO;
        updateThresholdMarker();
        if (callActive && !vadPaused) {
          setMicBadge("mic-live", el.pttToggle.checked ? "Mic Ready (PTT)" : "VAD Listening");
        }
      }
      return;
    }

    // Hands-free VAD mode with strict barge-in (400ms startup cooldown + 350ms continuous speech)
    const isBusy = isPlaybackActive || agentSpeaking || turnInFlight;
    const activeBargeThreshold = Math.max(BARGE_IN_RMS_THRESHOLD, speechThreshold * 1.35);

    if (isBusy) {
      if (now - playbackStartedAt < PLAYBACK_STARTUP_COOLDOWN_MS) {
        bargeSpeechStartTs = 0;
        return;
      }
      if (rms >= activeBargeThreshold) {
        if (bargeSpeechStartTs === 0) {
          bargeSpeechStartTs = now;
        } else if (now - bargeSpeechStartTs >= BARGE_IN_HOLD_MS) {
          bargeSpeechStartTs = 0;
          sendBargeIn();
          startSpeechCapture();
          recordedChunks.push(inputFloat32);
          recordedSampleCount += inputFloat32.length;
          lastVoicedSampleEnd = recordedSampleCount;
        }
      } else {
        bargeSpeechStartTs = 0;
      }
      return;
    }

    bargeSpeechStartTs = 0;
    if (now - playbackEndedAt < PLAYBACK_TAIL_COOLDOWN_MS) {
      return;
    }

    if (isCapturingSpeech) {
      recordedChunks.push(inputFloat32);
      recordedSampleCount += inputFloat32.length;
      if (rms >= silenceThreshold) {
        lastVoicedSampleEnd = recordedSampleCount;
        lastSpeechTs = now;
      }
      if (now - speechStartTs >= MAX_UTTERANCE_MS) {
        flushCapturedSpeech();
        return;
      }
      if (now - lastSpeechTs >= SILENCE_HANGOVER_MS) {
        flushCapturedSpeech();
      }
      return;
    }

    if (rms >= speechThreshold) {
      startSpeechCapture();
      recordedChunks.push(inputFloat32);
      recordedSampleCount += inputFloat32.length;
      lastVoicedSampleEnd = recordedSampleCount;
      lastSpeechTs = now;
    }
  }

  async function startMicrophone() {
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      appendSystemNote("Microphone API unavailable in this browser; text fallback remains active.");
      return;
    }
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx();
    if (audioCtx.state === "suspended") {
      await audioCtx.resume();
    }
    capturedSampleRate = audioCtx.sampleRate || TARGET_SAMPLE_RATE;
    sourceNode = audioCtx.createMediaStreamSource(micStream);
    processorNode = audioCtx.createScriptProcessor(2048, 1, 1);
    startAmbientCalibration();
    processorNode.onaudioprocess = (event) => {
      if (event.outputBuffer && event.outputBuffer.numberOfChannels > 0) {
        event.outputBuffer.getChannelData(0).fill(0);
      }
      if (!callActive) return;
      const channelData = event.inputBuffer.getChannelData(0);
      onAudioFrame(new Float32Array(channelData), audioCtx.sampleRate);
    };
    sourceNode.connect(processorNode);
    processorNode.connect(audioCtx.destination);
    if (el.pttToggle.checked) {
      setMicBadge("mic-live", "Mic Ready (PTT)");
    }
  }

  function stopMicrophone() {
    clearPttReleaseTimer();
    isCapturingSpeech = false;
    isCalibratingAmbient = false;
    recordedChunks = [];
    recordedSampleCount = 0;
    preRollChunks = [];
    preRollSampleCount = 0;
    el.vadMeterFill.style.width = "0%";
    if (el.rmsReadout) el.rmsReadout.textContent = "RMS 0.000";

    if (processorNode) {
      processorNode.disconnect();
      processorNode.onaudioprocess = null;
      processorNode = null;
    }
    if (sourceNode) {
      sourceNode.disconnect();
      sourceNode = null;
    }
    if (audioCtx) {
      audioCtx.close().catch(() => {});
      audioCtx = null;
    }
    if (micStream) {
      micStream.getTracks().forEach((t) => t.stop());
      micStream = null;
    }
    setMicBadge("mic-off", "Mic Off");
  }

  // --- WebSocket & Sidebar State ---

  function connectWebSocket() {
    return new Promise((resolve, reject) => {
      if (ws && ws.readyState === WebSocket.OPEN) {
        resolve();
        return;
      }
      const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
      const url = `${proto}//${window.location.host}/ws/call/${encodeURIComponent(sessionId)}`;
      ws = new WebSocket(url);

      ws.onopen = () => {
        el.sessionLabel.textContent = `Session: ${sessionId}`;
        resolve();
      };

      ws.onerror = (err) => {
        reject(err);
      };

      ws.onclose = () => {
        if (callActive) {
          endCall();
        }
      };

      ws.onmessage = (event) => {
        const msg = JSON.parse(event.data);
        switch (msg.type) {
          case "status":
            if (msg.state === "handoff") {
              handoffActive = true;
            }
            setAgentState(msg.state);
            if (msg.state === "speaking") {
              beginAudioStream();
            }
            break;
          case "transcript":
            appendCallerBubble(msg.text, msg.language, msg.is_unclear);
            break;
          case "reply":
            appendAgentBubble(msg);
            if (msg.handoff_triggered) {
              handoffActive = true;
              el.interruptBtn.disabled = true;
              showHandoffBanner(msg.handoff_id, msg.text);
            }
            break;
          case "audio_chunk":
            handleIncomingAudioChunk(msg.data_b64);
            break;
          case "turn_complete":
            if (msg.handoff_triggered) {
              handoffActive = true;
              handoffPendingPause = true;
              el.interruptBtn.disabled = true;
            }
            finishAudioStream();
            recordLatency(msg.latency);
            refreshState();
            break;
          case "interrupted":
            stopPlayback();
            appendSystemNote("Playback interrupted (barge-in).");
            refreshState();
            break;
          case "error":
            appendSystemNote(`Error: ${msg.message}`);
            break;
          default:
            break;
        }
      };
    });
  }

  function showHandoffBanner(handoffId, reasonText) {
    el.handoffBanner.classList.remove("hidden");
    const idLabel = handoffId ? `[${handoffId}] ` : "";
    el.handoffBannerText.textContent = `${idLabel}${reasonText || "Escalated to human receptionist."}`;
  }

  async function refreshState() {
    try {
      const resp = await fetch("/api/state");
      if (!resp.ok) return;
      const state = await resp.json();
      renderBookings(state.bookings || []);
      renderHandoffs(state.handoffs || []);
      renderServices(state.services || []);
    } catch (_) {}
  }

  function renderBookings(bookings) {
    if (!bookings.length) {
      el.bookingsList.innerHTML = `<div class="muted-meta">No bookings yet.</div>`;
      return;
    }
    el.bookingsList.innerHTML = bookings
      .map((b) => {
        const statusCls = b.status === "cancelled" ? "status-cancelled" : "";
        const tagCls = b.status === "cancelled" ? "tag-danger" : "tag-ok";
        return `
          <div class="item-card ${statusCls}">
            <div class="item-row">
              <strong>${escapeHtml(b.booking_id)} &middot; ${escapeHtml(b.customer_name)}</strong>
              <span class="tag ${tagCls}">${escapeHtml(b.status)}</span>
            </div>
            <div class="muted-meta">
              ${escapeHtml(b.service_name)} &middot; ${escapeHtml(b.date_str)} at ${escapeHtml(b.time_str)} &middot; ${escapeHtml(b.phone)}
            </div>
          </div>
        `;
      })
      .join("");
  }

  function renderHandoffs(handoffs) {
    el.handoffCountBadge.textContent = String(handoffs.length);
    if (!handoffs.length) {
      el.handoffsList.innerHTML = `<div class="muted-meta">No handoff tickets created.</div>`;
      return;
    }
    el.handoffsList.innerHTML = handoffs
      .slice()
      .reverse()
      .map(
        (h) => `
          <div class="item-card handoff-card">
            <div class="item-row">
              <strong>${escapeHtml(h.handoff_id)}</strong>
              <span class="tag tag-danger">ESCALATED</span>
            </div>
            <div>${escapeHtml(h.reason)}</div>
            <div class="muted-meta">${escapeHtml(h.customer_name || "Unknown caller")} ${escapeHtml(h.phone || "")}</div>
          </div>
        `
      )
      .join("");
  }

  function renderServices(services) {
    el.servicesList.innerHTML = services
      .map(
        (s) => `
          <div class="service-row">
            <span>${escapeHtml(s.name)} (${s.duration_minutes}m)</span>
            <strong>&#8377;${s.price_inr}</strong>
          </div>
        `
      )
      .join("");
  }

  async function startCall() {
    const wasHandedOff = handoffActive || vadPaused;
    handoffActive = false;
    handoffPendingPause = false;
    vadPaused = false;
    bargeSpeechStartTs = 0;
    el.handoffBanner.classList.add("hidden");

    if (wasHandedOff) {
      try {
        await fetch(`/api/reset?session_id=${encodeURIComponent(sessionId)}`, { method: "POST" });
      } catch (_) {}
    }

    callActive = true;
    el.callToggleBtn.textContent = "End Call";
    el.callToggleBtn.classList.remove("btn-primary");
    el.callToggleBtn.classList.add("btn-danger");
    el.pttHoldBtn.disabled = false;
    el.interruptBtn.disabled = false;

    try {
      await connectWebSocket();
      appendAgentBubble({
        text: LIVE_CALL_GREETING,
        language: "hinglish",
        tool_calls: [],
        needs_confirmation: false,
        handoff_triggered: false,
      });
      await startMicrophone();
      setAgentState("listening");
    } catch (err) {
      appendSystemNote("Could not start mic/socket: " + (err.message || err));
    }
  }

  function endCall() {
    callActive = false;
    stopMicrophone();
    stopPlayback();
    if (ws) {
      try {
        ws.close();
      } catch (_) {}
      ws = null;
    }
    el.callToggleBtn.textContent = "Start Call";
    el.callToggleBtn.classList.remove("btn-danger");
    el.callToggleBtn.classList.add("btn-primary");
    el.pttHoldBtn.classList.remove("recording-active");
    el.pttHoldBtn.textContent = "Hold to Speak";
    el.pttHoldBtn.disabled = true;
    el.interruptBtn.disabled = true;
    setAgentState("idle");
  }

  el.callToggleBtn.addEventListener("click", () => {
    if (callActive) {
      endCall();
    } else {
      startCall();
    }
  });

  function clearPttReleaseTimer() {
    if (pttReleaseTimer !== null) {
      clearTimeout(pttReleaseTimer);
      pttReleaseTimer = null;
    }
  }

  function syncPttUi() {
    const isPtt = el.pttToggle.checked;
    el.pttHoldBtn.classList.toggle("hidden", !isPtt);
    if (!isPtt && isCapturingSpeech) {
      clearPttReleaseTimer();
      flushCapturedSpeech();
    }
    if (callActive && micStream && !isCalibratingAmbient && !vadPaused) {
      setMicBadge("mic-live", isPtt ? "Mic Ready (PTT)" : "VAD Listening");
    }
  }

  el.pttToggle.addEventListener("change", syncPttUi);
  syncPttUi();

  function beginPttSpeak() {
    if (!callActive || !el.pttToggle.checked || isCapturingSpeech) return;
    clearPttReleaseTimer();
    if (agentSpeaking || turnInFlight) {
      sendBargeIn();
    }
    el.pttHoldBtn.classList.add("recording-active");
    el.pttHoldBtn.textContent = "Recording... Release or Click to Send";
    startSpeechCapture();
  }

  function endPttSpeak(immediate = false) {
    if (!isCapturingSpeech || !el.pttToggle.checked) return;
    el.pttHoldBtn.classList.remove("recording-active");
    el.pttHoldBtn.textContent = "Hold to Speak";
    if (immediate) {
      clearPttReleaseTimer();
      flushCapturedSpeech();
      return;
    }
    if (pttReleaseTimer !== null) return;
    setMicBadge("mic-recording", "Finishing Speech...");
    pttReleaseTimer = setTimeout(() => {
      pttReleaseTimer = null;
      if (isCapturingSpeech) {
        flushCapturedSpeech();
      }
    }, PTT_RELEASE_TAIL_MS);
  }

  function startPttPress() {
    if (!callActive || !el.pttToggle.checked) return;
    if (pttReleaseTimer !== null) {
      clearPttReleaseTimer();
      flushCapturedSpeech();
    }
    pttPointerActive = true;
    pttHoldStartedAt = performance.now();
    if (!isCapturingSpeech) {
      pttStopOnRelease = false;
      beginPttSpeak();
    } else {
      pttStopOnRelease = true;
    }
  }

  function handlePttPointerEnd() {
    if (!pttPointerActive) return;
    pttPointerActive = false;
    if (pttStopOnRelease) {
      pttStopOnRelease = false;
      endPttSpeak();
      return;
    }
    if (performance.now() - pttHoldStartedAt >= PTT_HOLD_THRESHOLD_MS) {
      endPttSpeak();
    }
  }

  if ("PointerEvent" in window) {
    el.pttHoldBtn.addEventListener("pointerdown", (e) => {
      e.preventDefault();
      startPttPress();
    });
    el.pttHoldBtn.addEventListener("pointerup", handlePttPointerEnd);
    el.pttHoldBtn.addEventListener("pointercancel", handlePttPointerEnd);
  } else {
    el.pttHoldBtn.addEventListener("mousedown", (e) => {
      e.preventDefault();
      startPttPress();
    });
    el.pttHoldBtn.addEventListener("mouseup", handlePttPointerEnd);
  }
  el.pttHoldBtn.addEventListener("mouseleave", () => {
    if (pttPointerActive && performance.now() - pttHoldStartedAt >= PTT_HOLD_THRESHOLD_MS) {
      handlePttPointerEnd();
    } else {
      pttPointerActive = false;
    }
  });

  window.addEventListener("keydown", (e) => {
    if (
      e.code === "Space" &&
      !e.repeat &&
      callActive &&
      el.pttToggle.checked &&
      document.activeElement !== el.textInput
    ) {
      e.preventDefault();
      startPttPress();
    }
  });

  window.addEventListener("keyup", (e) => {
    if (
      e.code === "Space" &&
      callActive &&
      el.pttToggle.checked &&
      document.activeElement !== el.textInput
    ) {
      e.preventDefault();
      handlePttPointerEnd();
    }
  });

  el.interruptBtn.addEventListener("click", () => {
    sendBargeIn();
  });

  el.textForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const text = el.textInput.value.trim();
    if (!text) return;
    el.textInput.value = "";
    try {
      await connectWebSocket();
      el.interruptBtn.disabled = false;
      ws.send(
        JSON.stringify({
          type: "text",
          text,
          generate_audio: el.textAudioCheckbox.checked,
        })
      );
    } catch (err) {
      appendSystemNote("Failed to send text turn: " + (err.message || err));
    }
  });

  el.resetSessionBtn.addEventListener("click", async () => {
    clearPttReleaseTimer();
    stopPlayback();
    handoffActive = false;
    handoffPendingPause = false;
    vadPaused = false;
    bargeSpeechStartTs = 0;
    try {
      await fetch(`/api/reset?session_id=${encodeURIComponent(sessionId)}`, { method: "POST" });
    } catch (_) {}
    el.transcriptLog.innerHTML = `<div class="empty-state">Call session reset. Ready for a new conversation.</div>`;
    el.handoffBanner.classList.add("hidden");
    latencyHistory.length = 0;
    el.turnCount.textContent = "0";
    renderLatencyRow(el.lastLatencyRow, { stt_ms: 0, llm_ms: 0, tts_first_audio_ms: 0, total_ms: 0 });
    renderLatencyRow(el.avgLatencyRow, { stt_ms: 0, llm_ms: 0, tts_first_audio_ms: 0, total_ms: 0 });
    if (callActive) {
      isCapturingSpeech = false;
      recordedChunks = [];
      recordedSampleCount = 0;
      if (!micStream) {
        try {
          await startMicrophone();
        } catch (_) {}
      } else {
        startAmbientCalibration();
      }
      setAgentState("listening");
    } else {
      setAgentState("idle");
    }
    await refreshState();
  });

  el.refreshStateBtn.addEventListener("click", refreshState);
  refreshState();
})();
