/**
 * Vihara Voice Frontend Controller (Full-Duplex WebSocket + Shared Session)
 *
 * Modes sharing 1 persistent session:
 *  - Live Voice Mode: WebSocket `/ws/live` full-duplex mic streaming with
 *    energy-based auto VAD & instant auto barge-in (no manual Stop/Upload flow).
 *  - Quick Audio Record: One-tap clip record & send straight into the same session.
 *  - Text Input & Clickable Availability Cards: Same session, live voice OR click
 *    selection with explicit confirmation before external redirect.
 */

// Tuned from conversational turn-taking research (human turn gap: ~200-500ms;
// >1000ms feels sluggish; <450ms cuts mid-sentence breaths).
const BASE_SPEECH_RMS = 0.018;        // minimum speech energy floor
const SPEECH_SNR_RATIO = 3.0;         // speech must exceed adaptive noise floor * ratio
const BARGE_IN_SNR_RATIO = 4.2;       // higher ratio while AI speaks to resist speaker echo
const BARGE_IN_MIN_RMS = 0.036;       // minimum RMS to trigger barge-in over TTS
const BARGE_IN_HOLD_MS = 350;         // sustained user voice before cutting AI audio
const PLAYBACK_ECHO_GUARD_MS = 320;   // ignore speaker attack transient at playback start
const SILENCE_COMMIT_MS = 680;        // natural human pause to auto-send (NO Send button!)
const MAX_UTTERANCE_MS = 20000;       // safety cap per spoken utterance
const MIN_UTTERANCE_SAMPLES = 3600;   // ~0.22s at 16kHz (ignore mic clicks)
const PRE_ROLL_CHUNKS = 8;            // ~130-250ms pre-roll so first syllable isn't clipped
const TARGET_SAMPLE_RATE = 16000;

function downsampleToInt16Wav(floatChunks, inputRate, targetRate = TARGET_SAMPLE_RATE) {
  let totalLen = 0;
  for (const c of floatChunks) totalLen += c.length;
  const merged = new Float32Array(totalLen);
  let offset = 0;
  for (const c of floatChunks) {
    merged.set(c, offset);
    offset += c.length;
  }

  let resampled = merged;
  if (inputRate !== targetRate && inputRate > 0) {
    const ratio = inputRate / targetRate;
    const newLen = Math.max(1, Math.round(merged.length / ratio));
    resampled = new Float32Array(newLen);
    for (let i = 0; i < newLen; i += 1) {
      const idx = Math.min(merged.length - 1, Math.floor(i * ratio));
      resampled[i] = merged[idx];
    }
  }

  // Encode mono PCM16 WAV
  const numSamples = resampled.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (pos, str) => {
    for (let i = 0; i < str.length; i += 1) view.setUint8(pos + i, str.charCodeAt(i));
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, targetRate, true);
  view.setUint32(28, targetRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let dataPos = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.max(-1, Math.min(1, resampled[i]));
    view.setInt16(dataPos, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    dataPos += 2;
  }
  return { blob: new Blob([buffer], { type: "audio/wav" }), samples: numSamples };
}

function sourceLabel(source) {
  if (source === "google_places_new") return "Google Maps";
  if (source === "google_routes_api") return "Routes API";
  if (source === "web_fallback") return "Web result";
  if (source === "maps_redirect" || source === "redirect_only") return "Maps link";
  return source || "";
}

export function createViharaController({
  messagesEl,
  statusEl,
  statusDotEl,
  orbEl,
  langEl,
  consentEl,
  wakeToggleEl,
  textEl,
  sendBtn,
  liveBtn,
  recordBtn,
  audioEl,
  livePreviewEl,
  micMeterWrapEl,
  micMeterFillEl,
  wsDotEl,
  wsTextEl,
}) {
  let sessionId = sessionStorage.getItem("vihara_session");
  if (!sessionId) {
    sessionId = `vihara-${Math.random().toString(36).slice(2, 10)}`;
    sessionStorage.setItem("vihara_session", sessionId);
  }

  // Shared session state
  let ws = null;
  let wsReady = false;
  let liveMode = false;
  let isSpeaking = false;
  let isBusy = false;
  let activeAudioTurnId = null;
  let incomingAudioChunks = [];
  let incomingAudioMeta = null;
  let lastAudioUrl = null;
  let audioUnlocked = false;
  let userLocation = null;

  // Unlock browser audio playback on first user gesture so WS-streamed TTS plays cleanly.
  function unlockAudio() {
    if (audioUnlocked || !audioEl) return;
    try {
      const silentWav = "data:audio/wav;base64,UklGRigAAABXQVZFZm10IBIAAAABAAEARKwAAIhYAQACABAAAABkYXRhAgAAAAEA";
      audioEl.src = silentWav;
      audioEl.play().then(() => {
        audioEl.pause();
        audioEl.currentTime = 0;
        audioUnlocked = true;
      }).catch(() => {});
    } catch {}
  }
  const cardElements = new Map();

  // Live full-duplex Web Audio pipeline
  let audioCtx = null;
  let mediaStream = null;
  let sourceNode = null;
  let processorNode = null;
  let isCapturingUtterance = false;
  let utteranceChunks = [];
  let preRollChunks = [];
  let rmsHistory = [];
  let loudRun = 0;
  let voicedMs = 0;
  let noiseFloorRms = 0.004;
  let playbackStartedAt = 0;
  let needsGreeting = false;
  let utteranceStartedAt = 0;
  let lastSpeechAt = 0;
  let bargeInCandidateAt = 0;

  // Quick audio record pipeline
  let quickRecorder = null;
  let quickChunks = [];
  let quickStream = null;
  let isQuickRecording = false;

  function setStatus(label, state = "ready") {
    if (statusEl) statusEl.textContent = label;
    if (statusDotEl) statusDotEl.dataset.state = state;
    if (orbEl) orbEl.dataset.state = state;
  }

  function setWsBadge(connected, label) {
    if (wsDotEl) wsDotEl.classList.toggle("is-open", connected);
    if (wsTextEl) wsTextEl.textContent = label;
  }

  function removeEmptyState() {
    const empty = messagesEl && messagesEl.querySelector(".empty-state");
    if (empty) empty.remove();
  }

  function getConsent() {
    const consented = Boolean(consentEl && consentEl.checked);
    return {
      location_consent: consented,
      lat: consented && userLocation ? userLocation.lat : null,
      lng: consented && userLocation ? userLocation.lng : null,
    };
  }

  let audioQueue = [];

  function playNextChunk() {
    const url = audioQueue.shift();
    if (!url) {
      isSpeaking = false;
      playbackStartedAt = 0;
      setStatus(liveMode ? "Listening (hands-free)" : "Ready", liveMode ? "listening" : "ready");
      return;
    }
    isSpeaking = true;
    playbackStartedAt = performance.now();
    setStatus("Speaking (interrupt anytime)", "speaking");
    audioEl.src = url;
    audioEl.onended = audioEl.onerror = () => { URL.revokeObjectURL(url); playNextChunk(); };
    audioEl.play().catch(() => { audioQueue = []; playNextChunk(); });
  }

  function resumePlayback() {
    if (isSpeaking && audioEl && audioEl.paused) audioEl.play().catch(() => {});
  }

  function stopAudioPlayback() {
    audioQueue = [];
    if (audioEl) {
      try {
        audioEl.pause();
        audioEl.currentTime = 0;
        audioEl.removeAttribute("src");
        audioEl.load();
      } catch {}
    }
    incomingAudioChunks = [];
    incomingAudioMeta = null;
    activeAudioTurnId = null;
    isSpeaking = false;
  }

  function highlightCard(itemId) {
    for (const [id, el] of cardElements.entries()) {
      el.classList.toggle("is-selected", id === itemId);
    }
    const target = cardElements.get(itemId);
    if (target) {
      target.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  function appendConfirmBanner(container, actionData) {
    if (!container || !actionData || !actionData.redirect_url) return;
    const item = actionData.item || {};
    const existing = container.querySelector(".confirm-box");
    if (existing) existing.remove();

    const box = document.createElement("div");
    box.className = "confirm-box";

    const msg = document.createElement("span");
    msg.textContent = `Open "${item.name || actionData.item_id}" externally? No auto-booking will occur.`;
    box.appendChild(msg);

    const actions = document.createElement("div");
    actions.className = "confirm-actions";

    const confirmBtn = document.createElement("button");
    confirmBtn.type = "button";
    confirmBtn.className = "btn-confirm";
    confirmBtn.textContent = "Confirm & Open";
    confirmBtn.addEventListener("click", () => {
      sendCardAction(item.item_id || actionData.item_id, true);
      window.open(actionData.redirect_url, "_blank", "noopener,noreferrer");
      box.remove();
    });

    const cancelBtn = document.createElement("button");
    cancelBtn.type = "button";
    cancelBtn.className = "btn-cancel";
    cancelBtn.textContent = "Cancel";
    cancelBtn.addEventListener("click", () => box.remove());

    actions.appendChild(confirmBtn);
    actions.appendChild(cancelBtn);
    box.appendChild(actions);
    container.appendChild(box);
  }

  function renderCards(bubble, cards, route) {
    const items = [...(Array.isArray(cards) ? cards : [])];
    if (route && route.item_id) items.push(route);
    if (!items.length) return;

    const grid = document.createElement("div");
    grid.className = "cards-grid";

    for (const item of items) {
      const card = document.createElement("div");
      card.className = "avail-card";
      if (item.item_id) cardElements.set(item.item_id, card);

      const top = document.createElement("div");
      top.className = "avail-card-top";
      const idx = document.createElement("span");
      idx.className = "avail-index";
      idx.textContent = item.category === "route" ? "Route" : `#${item.index || 1} ${item.category || ""}`;
      const src = document.createElement("span");
      src.className = "avail-source";
      src.textContent = sourceLabel(item.source);
      top.appendChild(idx);
      top.appendChild(src);
      card.appendChild(top);

      const title = document.createElement("div");
      title.className = "avail-title";
      title.textContent = item.name || item.title || "Option";
      card.appendChild(title);

      const subParts = [];
      if (item.category === "route") {
        if (item.distance_text) subParts.push(item.distance_text);
        if (item.eta_text) subParts.push(`ETA: ${item.eta_text}`);
        if (item.summary) subParts.push(item.summary);
      } else if (item.address) {
        subParts.push(item.address);
      }
      if (subParts.length) {
        const sub = document.createElement("div");
        sub.className = "avail-sub";
        sub.textContent = subParts.join(" · ");
        card.appendChild(sub);
      }

      const stats = [];
      if (item.rating != null) stats.push(`★ ${item.rating}${item.review_count ? ` (${item.review_count})` : ""}`);
      if (item.price_label) stats.push(item.price_label);
      if (item.open_now === true) stats.push("Open now");
      if (item.open_now === false) stats.push("Closed");
      if (stats.length) {
        const statsEl = document.createElement("div");
        statsEl.className = "avail-stats";
        statsEl.textContent = stats.join(" · ");
        card.appendChild(statsEl);
      }

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "avail-btn";
      btn.textContent = item.action_label || (item.category === "route" ? "Open Directions" : "Check Availability");
      btn.addEventListener("click", () => {
        highlightCard(item.item_id);
        sendCardAction(item.item_id, false);
      });
      card.appendChild(btn);

      grid.appendChild(card);
    }

    bubble.appendChild(grid);
  }

  function appendBubble(role, text, metaItems = [], options = {}) {
    if (!messagesEl) return null;
    removeEmptyState();

    const row = document.createElement("div");
    row.className = `msg-row ${role === "user" ? "msg-row--user" : "msg-row--agent"}`;

    const bubble = document.createElement("div");
    bubble.className = `bubble ${role === "user" ? "bubble--user" : "bubble--agent"}`;

    const label = document.createElement("div");
    label.className = "bubble-label";
    label.textContent = role === "user" ? "You" : "Vihara Voice";
    bubble.appendChild(label);

    const body = document.createElement("div");
    body.className = "bubble-text";
    body.textContent = text;
    bubble.appendChild(body);

    if (options.cards || options.route) {
      renderCards(bubble, options.cards, options.route);
    }

    if (options.action && options.action.requires_confirmation) {
      if (options.action.item && options.action.item.item_id) {
        highlightCard(options.action.item.item_id);
      }
      appendConfirmBanner(bubble, options.action);
    }

    if (role === "agent" && options.ttsText && options.ttsText !== text) {
      const details = document.createElement("details");
      details.className = "tts-details";
      const sum = document.createElement("summary");
      sum.textContent = `Spoken script (${options.ttsScript || options.language || "TTS"})`;
      const scriptBox = document.createElement("div");
      scriptBox.className = "tts-script-box";
      scriptBox.textContent = options.ttsText;
      details.appendChild(sum);
      details.appendChild(scriptBox);
      bubble.appendChild(details);
    }

    if (metaItems.length > 0) {
      const meta = document.createElement("div");
      meta.className = "bubble-meta";
      for (const item of metaItems) {
        const chip = document.createElement("span");
        chip.className = `chip ${item.variant || ""}`.trim();
        chip.textContent = item.label;
        meta.appendChild(chip);
      }
      bubble.appendChild(meta);
    }

    row.appendChild(bubble);
    messagesEl.appendChild(row);
    messagesEl.scrollTop = messagesEl.scrollHeight;
    return bubble;
  }

  function addChipToLastAgentBubble(label, variant = "") {
    if (!messagesEl) return;
    const bubbles = messagesEl.querySelectorAll(".bubble--agent");
    if (!bubbles.length) return;
    const last = bubbles[bubbles.length - 1];
    let meta = last.querySelector(".bubble-meta");
    if (!meta) {
      meta = document.createElement("div");
      meta.className = "bubble-meta";
      last.appendChild(meta);
    }
    const chip = document.createElement("span");
    chip.className = `chip ${variant}`.trim();
    chip.textContent = label;
    meta.appendChild(chip);
  }

  function pushWsConfig() {
    if (!ws || ws.readyState !== WebSocket.OPEN) return;
    const consent = getConsent();
    ws.send(
      JSON.stringify({
        type: "config",
        session_id: sessionId,
        language_hint: langEl ? langEl.value : "Auto",
        require_wake_word: Boolean(wakeToggleEl && wakeToggleEl.checked),
        location_consent: consent.location_consent,
        lat: consent.lat,
        lng: consent.lng,
        confirm_external_action: false,
        audio_mime_type: "audio/wav",
      })
    );
  }

  function ensureWebSocket() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      return ws;
    }
    const proto = location.protocol === "https:" ? "wss:" : "ws:";
    const url = `${proto}//${location.host}/ws/live`;
    ws = new WebSocket(url);
    ws.binaryType = "arraybuffer";
    setWsBadge(false, "WS connecting...");

    ws.onopen = () => {
      wsReady = true;
      setWsBadge(true, "WS live");
      pushWsConfig();
      if (needsGreeting && liveMode) {
        needsGreeting = false;
        ws.send(JSON.stringify({ type: "greeting" }));
      }
    };

    ws.onclose = () => {
      wsReady = false;
      setWsBadge(false, "WS idle");
      ws = null;
      if (liveMode) {
        // Auto-reconnect in Live Voice Mode
        setTimeout(() => {
          if (liveMode) ensureWebSocket();
        }, 1000);
      }
    };

    ws.onerror = () => {
      setWsBadge(false, "WS error");
    };

    ws.onmessage = async (event) => {
      if (event.data instanceof ArrayBuffer) {
        if (incomingAudioMeta) {
          incomingAudioChunks.push(event.data);
        }
        return;
      }

      let msg;
      try {
        msg = JSON.parse(event.data);
      } catch {
        return;
      }

      if (msg.type === "ready" || msg.type === "configured" || msg.type === "pong") {
        return;
      }

      if (msg.type === "state") {
        const st = msg.state;
        if (st === "thinking") {
          isBusy = true;
          setStatus("Thinking...", "thinking");
        } else if (st === "speaking") {
          isBusy = false;
          setStatus("Speaking...", "speaking");
        } else {
          isBusy = false;
          if (!isSpeaking) {
            setStatus(liveMode ? "Listening (auto barge-in)" : "Ready", liveMode ? "listening" : "ready");
          }
        }
        return;
      }

      if (msg.type === "barge_in_ack") {
        stopAudioPlayback();
        isBusy = false;
        if (livePreviewEl) livePreviewEl.textContent = "Interrupted — listening...";
        setStatus(liveMode ? "Listening..." : "Ready", liveMode ? "listening" : "ready");
        return;
      }

      if (msg.type === "transcript") {
        stopAudioPlayback();
        if (livePreviewEl) livePreviewEl.textContent = "";
        appendBubble("user", msg.text || "", [{ label: "Live voice" }]);
        return;
      }

      if (msg.type === "control") {
        const ctrl = msg.control || {};
        stopAudioPlayback();
        isBusy = false;
        if (ctrl.action === "wake") {
          appendBubble("agent", "Cheppu buddy, I'm listening! Where in Andhra Pradesh are we heading?", [
            { label: "Wake detected", variant: "chip--native" },
          ]);
        } else {
          appendBubble("agent", "Okay, paused! Speak or type whenever you're ready.", [
            { label: `Voice: ${ctrl.action}`, variant: "chip--stop" },
          ]);
          if (ctrl.action === "stop" && liveMode) toggleLiveVoice(false);
        }
        return;
      }

      if (msg.type === "reply") {
        isBusy = false;
        const agent = msg.agent || {};
        const displayText = agent.display_text || agent.reply || "";
        const ttsText = agent.tts_text || "";
        const chips = [];
        if (agent.language) {
          chips.push({ label: `${agent.language} · ${agent.tts_script || "TTS"}`, variant: "chip--native" });
        }
        if (Array.isArray(agent.tools_used) && agent.tools_used.length > 0) {
          chips.push({ label: `Tools: ${[...new Set(agent.tools_used)].join(", ")}` });
        }
        if (agent.requires_confirmation) {
          chips.push({ label: "Confirmation required", variant: "chip--warn" });
        }
        appendBubble("agent", displayText, chips, {
          cards: agent.cards,
          route: agent.route,
          action: agent.action,
          ttsText,
          ttsScript: agent.tts_script,
          language: agent.language,
        });
        return;
      }

      if (msg.type === "action_result") {
        const action = msg.action || {};
        const displayText = msg.display_text || action.message || "";
        const chips = [{ label: action.auto_booked ? "Booked" : "No auto-book", variant: "chip--native" }];
        if (action.requires_confirmation) chips.push({ label: "Confirm to open", variant: "chip--warn" });
        appendBubble("agent", displayText, chips, {
          action,
          ttsText: msg.tts_text,
          language: msg.language,
        });
        return;
      }

      if (msg.type === "audio_start") {
        incomingAudioChunks = [];
        incomingAudioMeta = msg;
        activeAudioTurnId = msg.turn_id;
        return;
      }

      if (msg.type === "audio_end") {
        if (!incomingAudioMeta || !incomingAudioChunks.length) return;
        if (activeAudioTurnId !== msg.turn_id) return;

        const meta = incomingAudioMeta;
        const blob = new Blob(incomingAudioChunks, { type: meta.media_type || "audio/mpeg" });
        incomingAudioChunks = [];
        incomingAudioMeta = null;

        const ttsTag = meta.provider === "elevenlabs"
          ? "ElevenLabs"
          : `TTS: ${meta.voice_id || "Edge"}`;
        if (!meta.seq) addChipToLastAgentBubble(ttsTag);

        if (audioEl) {
          audioQueue.push(URL.createObjectURL(blob));
          if (!isSpeaking) playNextChunk();
        }
        return;
      }

      if (msg.type === "ignored") {
        isBusy = false;
        resumePlayback();
        return;
      }

      if (msg.type === "error") {
        isBusy = false;
        appendBubble("agent", msg.detail || "Something went wrong.", [
          { label: "Error", variant: "chip--stop" },
        ]);
        setStatus(liveMode ? "Listening..." : "Ready", liveMode ? "listening" : "ready");
      }
    };

    return ws;
  }

  function sendBargeIn(reason = "auto_barge_in") {
    stopAudioPlayback();
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "barge_in", reason }));
    }
  }

  async function sendTextQuery(rawText, inputMode = "text") {
    const text = (rawText || "").trim();
    if (!text) return;

    unlockAudio();
    stopAudioPlayback();
    appendBubble("user", text, [{ label: inputMode === "live_speech" ? "Live voice" : "Text" }]);
    setStatus("Thinking...", "thinking");

    const sock = ensureWebSocket();
    const waitAndSend = () => {
      pushWsConfig();
      sock.send(JSON.stringify({ type: "utterance", text, input_mode: inputMode }));
    };

    if (sock.readyState === WebSocket.OPEN) {
      waitAndSend();
      return;
    }

    // Wait briefly for WS open; fallback to REST if unavailable.
    let opened = false;
    await new Promise((resolve) => {
      const timer = setTimeout(resolve, 1200);
      sock.addEventListener(
        "open",
        () => {
          opened = true;
          clearTimeout(timer);
          resolve();
        },
        { once: true }
      );
    });

    if (opened && sock.readyState === WebSocket.OPEN) {
      waitAndSend();
      return;
    }

    try {
      const res = await fetch("/api/agent", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          input_mode: inputMode,
          language_hint: langEl ? langEl.value : "Auto",
          text,
          require_wake_word: Boolean(wakeToggleEl && wakeToggleEl.checked),
          confirm_external_action: false,
          consent: getConsent(),
        }),
      });
      const data = await res.json().catch(() => ({}));
      if (!res.ok) {
        appendBubble("agent", data.detail || "Request failed.", [
          { label: `HTTP ${res.status}`, variant: "chip--stop" },
        ]);
        setStatus("Ready", "ready");
        return;
      }
      const agent = data.agent || {};
      appendBubble("agent", agent.display_text || agent.reply || "", [], {
        cards: agent.cards,
        route: agent.route,
        action: agent.action,
        ttsText: agent.tts_text,
        ttsScript: agent.tts_script,
        language: agent.language,
      });
      setStatus("Ready", "ready");
    } catch {
      appendBubble("agent", "Network error contacting Vihara Voice.", [
        { label: "Error", variant: "chip--stop" },
      ]);
      setStatus("Ready", "ready");
    }
  }

  function sendCardAction(itemId, confirmed = false) {
    if (!itemId) return;
    if (ws && ws.readyState === WebSocket.OPEN) {
      pushWsConfig();
      ws.send(JSON.stringify({ type: "card_action", item_id: itemId, confirmed }));
      return;
    }
    fetch("/api/items/open", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        session_id: sessionId,
        item_id: itemId,
        confirmed,
        language_hint: langEl ? langEl.value : "Auto",
      }),
    })
      .then((r) => r.json())
      .then((data) => {
        appendBubble("agent", data.display_text || "", [], {
          action: data.action,
          ttsText: data.tts_text,
          language: data.language,
        });
      })
      .catch(() => {});
  }

  // ==========================================================================
  // Full-Duplex Live Voice Streaming (Web Audio API VAD + Auto Barge-In)
  // ==========================================================================
  function commitLiveUtterance() {
    if (!isCapturingUtterance) return;
    isCapturingUtterance = false;
    const chunks = utteranceChunks;
    utteranceChunks = [];
    if (!chunks.length || !audioCtx) return;

    const { blob, samples } = downsampleToInt16Wav(chunks, audioCtx.sampleRate, TARGET_SAMPLE_RATE);
    if (samples < MIN_UTTERANCE_SAMPLES || voicedMs < 300) { resumePlayback(); return; }

    if (ws && ws.readyState === WebSocket.OPEN) {
      pushWsConfig();
      if (livePreviewEl) livePreviewEl.textContent = "Transcribing...";
      blob.arrayBuffer().then((buf) => {
        if (ws && ws.readyState === WebSocket.OPEN) {
          ws.send(buf);
        }
      });
    }
  }

  async function startLiveAudioPipeline() {
    if (mediaStream) return true;
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });
    } catch {
      appendBubble(
        "agent",
        "Microphone permission was denied. Allow mic access to use Live Voice Mode.",
        [{ label: "Mic blocked", variant: "chip--stop" }]
      );
      return false;
    }

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    audioCtx = new AudioCtx();
    if (audioCtx.state === "suspended") {
      try { await audioCtx.resume(); } catch {}
    }
    sourceNode = audioCtx.createMediaStreamSource(mediaStream);
    processorNode = audioCtx.createScriptProcessor(2048, 1, 1);

    // Connect through a zero-gain node so audio isn't echoed to speakers.
    const muteGain = audioCtx.createGain();
    muteGain.gain.value = 0;

    processorNode.onaudioprocess = (event) => {
      if (!liveMode) return;
      const input = event.inputBuffer.getChannelData(0);
      const copy = new Float32Array(input);
      let sumSq = 0;
      for (let i = 0; i < copy.length; i += 1) sumSq += copy[i] * copy[i];
      const rms = Math.sqrt(sumSq / copy.length);
      const now = performance.now();

      if (micMeterFillEl) {
        const pct = Math.min(100, Math.round(rms * 700));
        micMeterFillEl.style.width = `${pct}%`;
      }

      // Maintain short pre-roll ring buffer so first syllable is never clipped.
      preRollChunks.push(copy);
      if (preRollChunks.length > PRE_ROLL_CHUNKS) preRollChunks.shift();

      // Adaptive noise-floor calibration while idle/listening (never drift upward during speech).
      // Noise floor = quiet end of the last ~3s, so it also follows loud steady noise (fan, traffic)
      const frameMs = (copy.length / audioCtx.sampleRate) * 1000;
      if (!isSpeaking && !isCapturingUtterance) {
        rmsHistory.push(rms);
        if (rmsHistory.length > 70) rmsHistory.shift();
        const sorted = [...rmsHistory].sort((a, b) => a - b);
        noiseFloorRms = Math.max(0.002, Math.min(0.08, sorted[Math.floor(sorted.length * 0.2)]));
      }

      const boost = (document.getElementById("noisyCheck")?.checked ? 1.6 : 1);
      const speechThreshold = Math.max(BASE_SPEECH_RMS, noiseFloorRms * SPEECH_SNR_RATIO) * boost;
      const bargeThreshold = Math.max(BARGE_IN_MIN_RMS, noiseFloorRms * BARGE_IN_SNR_RATIO) * boost;

      // Auto barge-in: mic stays live even while the agent greets, speaks, or thinks!
      if ((isSpeaking || isBusy) && !isCapturingUtterance) {
        const inEchoGuard = isSpeaking && playbackStartedAt && now - playbackStartedAt < PLAYBACK_ECHO_GUARD_MS;
        if (!inEchoGuard && rms >= bargeThreshold) {
          if (!bargeInCandidateAt) bargeInCandidateAt = now;
          if (now - bargeInCandidateAt >= BARGE_IN_HOLD_MS) {
            bargeInCandidateAt = 0;
            if (isSpeaking) audioEl.pause(); // cancel only once real words arrive
            isCapturingUtterance = true;
            voicedMs = BARGE_IN_HOLD_MS;
            utteranceChunks = preRollChunks.slice();
            utteranceStartedAt = now;
            lastSpeechAt = now;
            setStatus("Listening (interrupted)", "listening");
            if (livePreviewEl) livePreviewEl.textContent = "Listening to you...";
          }
        } else {
          bargeInCandidateAt = 0;
        }
        return;
      }

      bargeInCandidateAt = 0;

      if (!isCapturingUtterance) {
        loudRun = rms >= speechThreshold ? loudRun + 1 : 0;
        if (loudRun >= 3) { // ignore single clicks and bangs
          voicedMs = loudRun * frameMs;
          loudRun = 0;
          isCapturingUtterance = true;
          utteranceChunks = preRollChunks.slice();
          utteranceStartedAt = now;
          lastSpeechAt = now;
          if (livePreviewEl) livePreviewEl.textContent = "Hearing you...";
        }
      } else {
        utteranceChunks.push(copy);
        if (rms >= speechThreshold) voicedMs += frameMs;
        if (rms >= speechThreshold * 0.68) {
          lastSpeechAt = now;
        }
        const silenceMs = now - lastSpeechAt;
        const durationMs = now - utteranceStartedAt;
        if (silenceMs >= SILENCE_COMMIT_MS || durationMs >= MAX_UTTERANCE_MS) {
          commitLiveUtterance();
        }
      }
    };

    const highPass = new BiquadFilterNode(audioCtx, { type: "highpass", frequency: 120 });
    const lowPass = new BiquadFilterNode(audioCtx, { type: "lowpass", frequency: 4000 });
    sourceNode.connect(highPass).connect(lowPass).connect(processorNode);
    processorNode.connect(muteGain);
    muteGain.connect(audioCtx.destination);
    if (micMeterWrapEl) micMeterWrapEl.hidden = false;
    return true;
  }

  function stopLiveAudioPipeline() {
    isCapturingUtterance = false;
    utteranceChunks = [];
    preRollChunks = [];
    rmsHistory = [];
    loudRun = 0;
    voicedMs = 0;
    bargeInCandidateAt = 0;
    if (processorNode) {
      try { processorNode.disconnect(); } catch {}
      processorNode.onaudioprocess = null;
      processorNode = null;
    }
    if (sourceNode) {
      try { sourceNode.disconnect(); } catch {}
      sourceNode = null;
    }
    if (audioCtx) {
      try { audioCtx.close(); } catch {}
      audioCtx = null;
    }
    if (mediaStream) {
      mediaStream.getTracks().forEach((t) => t.stop());
      mediaStream = null;
    }
    if (micMeterWrapEl) micMeterWrapEl.hidden = true;
    if (micMeterFillEl) micMeterFillEl.style.width = "0%";
  }

  async function toggleLiveVoice(forceState) {
    const next = typeof forceState === "boolean" ? forceState : !liveMode;
    if (next === liveMode) return;
    liveMode = next;

    if (liveBtn) {
      liveBtn.classList.toggle("is-active", liveMode);
      liveBtn.setAttribute("aria-pressed", String(liveMode));
      liveBtn.textContent = liveMode ? "End Live Voice" : "Start Live Voice";
    }

    if (liveMode) {
      unlockAudio();
      if (isQuickRecording) stopQuickRecord(false);
      stopAudioPlayback();
      needsGreeting = true;
      const sock = ensureWebSocket();
      const ok = await startLiveAudioPipeline();
      if (!ok) {
        needsGreeting = false;
        liveMode = false;
        if (liveBtn) {
          liveBtn.classList.remove("is-active");
          liveBtn.setAttribute("aria-pressed", "false");
          liveBtn.textContent = "Start Live Voice";
        }
        return;
      }
      setStatus("Greeting...", "speaking");
      if (livePreviewEl) livePreviewEl.textContent = "Hands-free live mode — interrupt anytime";
      // If WS is already open, trigger the spoken greeting immediately.
      if (sock && sock.readyState === WebSocket.OPEN && needsGreeting) {
        needsGreeting = false;
        pushWsConfig();
        sock.send(JSON.stringify({ type: "greeting" }));
      }
    } else {
      needsGreeting = false;
      stopLiveAudioPipeline();
      stopAudioPlayback();
      if (livePreviewEl) livePreviewEl.textContent = "";
      setStatus("Ready", "ready");
    }
  }

  // ==========================================================================
  // Quick Audio Record (same shared session)
  // ==========================================================================
  async function startQuickRecord() {
    unlockAudio();
    if (liveMode) await toggleLiveVoice(false);
    stopAudioPlayback();

    try {
      quickStream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch {
      appendBubble("agent", "Microphone permission denied for Quick Record.", [
        { label: "Mic blocked", variant: "chip--stop" },
      ]);
      return;
    }

    quickChunks = [];
    const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
      ? "audio/webm;codecs=opus"
      : MediaRecorder.isTypeSupported("audio/webm")
      ? "audio/webm"
      : "";
    quickRecorder = mimeType ? new MediaRecorder(quickStream, { mimeType }) : new MediaRecorder(quickStream);

    quickRecorder.ondataavailable = (e) => {
      if (e.data && e.data.size > 0) quickChunks.push(e.data);
    };

    quickRecorder.onstop = async () => {
      const recMime = (quickRecorder && quickRecorder.mimeType) || "audio/webm";
      const blob = new Blob(quickChunks, { type: recMime.split(";")[0] });
      quickChunks = [];
      if (quickStream) {
        quickStream.getTracks().forEach((t) => t.stop());
        quickStream = null;
      }
      if (!blob.size) return;

      setStatus("Thinking...", "thinking");
      const consent = getConsent();
      const form = new FormData();
      form.append("session_id", sessionId);
      form.append("input_mode", "audio_record");
      form.append("language_hint", langEl ? langEl.value : "Auto");
      form.append("location_consent", String(consent.location_consent));
      if (consent.lat !== null && consent.lng !== null) {
        form.append("lat", String(consent.lat));
        form.append("lng", String(consent.lng));
      }
      form.append("require_wake_word", String(Boolean(wakeToggleEl && wakeToggleEl.checked)));
      form.append("confirm_external_action", "false");
      form.append("run_agent", "true");
      form.append("file", blob, "quick_record.webm");

      try {
        const res = await fetch("/api/input/audio", { method: "POST", body: form });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          appendBubble("agent", data.detail || "Quick Record failed.", [
            { label: `HTTP ${res.status}`, variant: "chip--stop" },
          ]);
          setStatus("Ready", "ready");
          return;
        }
        appendBubble("user", data.transcript || "(Voice note)", [{ label: "Quick Record" }]);
        const agent = data.agent || {};
        const displayText = agent.display_text || agent.reply || "";
        const chips = [];
        if (agent.language) chips.push({ label: `${agent.language} · ${agent.tts_script || "TTS"}`, variant: "chip--native" });
        if (Array.isArray(agent.tools_used) && agent.tools_used.length) {
          chips.push({ label: `Tools: ${[...new Set(agent.tools_used)].join(", ")}` });
        }
        appendBubble("agent", displayText, chips, {
          cards: agent.cards,
          route: agent.route,
          action: agent.action,
          ttsText: agent.tts_text,
          ttsScript: agent.tts_script,
          language: agent.language,
        });
        // Speak native-script reply
        if (agent.tts_text) {
          const speakRes = await fetch("/api/speak", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ text: agent.tts_text, language_hint: agent.language || "Auto" }),
          });
          if (speakRes.ok && audioEl) {
            const voiceUsed = speakRes.headers.get("X-TTS-Voice") || "";
            if (voiceUsed) addChipToLastAgentBubble(`TTS: ${voiceUsed}`);
            const audioBlob = await speakRes.blob();
            if (lastAudioUrl) URL.revokeObjectURL(lastAudioUrl);
            lastAudioUrl = URL.createObjectURL(audioBlob);
            audioEl.src = lastAudioUrl;
            isSpeaking = true;
            setStatus("Speaking...", "speaking");
            audioEl.onended = () => {
              isSpeaking = false;
              setStatus("Ready", "ready");
            };
            await audioEl.play().catch(() => {
              isSpeaking = false;
              setStatus("Ready", "ready");
            });
          } else {
            setStatus("Ready", "ready");
          }
        } else {
          setStatus("Ready", "ready");
        }
      } catch {
        appendBubble("agent", "Network error sending Quick Record.", [
          { label: "Error", variant: "chip--stop" },
        ]);
        setStatus("Ready", "ready");
      }
    };

    quickRecorder.start();
    isQuickRecording = true;
    if (recordBtn) {
      recordBtn.classList.add("is-recording");
      recordBtn.setAttribute("aria-pressed", "true");
      recordBtn.textContent = "Send Recording";
    }
    setStatus("Recording...", "listening");
  }

  function stopQuickRecord(send = true) {
    if (!isQuickRecording) return;
    isQuickRecording = false;
    if (recordBtn) {
      recordBtn.classList.remove("is-recording");
      recordBtn.setAttribute("aria-pressed", "false");
      recordBtn.textContent = "Quick Record";
    }
    if (quickRecorder && quickRecorder.state !== "inactive") {
      if (!send) quickRecorder.onstop = null;
      quickRecorder.stop();
    }
    if (!send && quickStream) {
      quickStream.getTracks().forEach((t) => t.stop());
      quickStream = null;
      setStatus("Ready", "ready");
    }
  }

  // Wire UI Events
  if (sendBtn && textEl) {
    sendBtn.addEventListener("click", () => {
      const value = textEl.value;
      textEl.value = "";
      sendTextQuery(value, "text");
    });
    textEl.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        const value = textEl.value;
        textEl.value = "";
        sendTextQuery(value, "text");
      }
    });
  }

  if (liveBtn) liveBtn.addEventListener("click", () => toggleLiveVoice());
  if (orbEl) orbEl.addEventListener("click", () => toggleLiveVoice());
  if (recordBtn) {
    recordBtn.addEventListener("click", () => {
      if (isQuickRecording) stopQuickRecord(true);
      else startQuickRecord();
    });
  }

  document.querySelectorAll(".quick-chip").forEach((chip) => {
    chip.addEventListener("click", () => {
      const prompt = chip.getAttribute("data-prompt");
      if (prompt) sendTextQuery(prompt, "text");
    });
  });

  if (consentEl) {
    consentEl.addEventListener("change", () => {
      if (consentEl.checked && navigator.geolocation) {
        navigator.geolocation.getCurrentPosition(
          (pos) => {
            userLocation = { lat: pos.coords.latitude, lng: pos.coords.longitude };
            pushWsConfig();
          },
          () => {
            userLocation = null;
            pushWsConfig();
          }
        );
      } else {
        userLocation = null;
        pushWsConfig();
      }
    });
  }

  [langEl, wakeToggleEl].forEach((el) => {
    if (el) el.addEventListener("change", pushWsConfig);
  });

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") sendBargeIn("escape_key");
  });

  setStatus("Ready", "ready");
  ensureWebSocket();

  return {
    sendTextQuery,
    sendCardAction,
    toggleLiveVoice,
    startQuickRecord,
    stopQuickRecord,
    sendBargeIn,
    sessionId,
  };
}