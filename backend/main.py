"""Vihara Voice FastAPI Backend — Real-Time Full-Duplex WebSocket + Shared Session API."""

from __future__ import annotations

import os
import time
from fastapi.responses import JSONResponse
from backend.speech_chunks import split_sentences

import asyncio
import json
import mimetypes
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.api_agent import (
    _format_cards_summary_reply,
    run_vihara_agent,
    transcribe_audio_bytes,
)
from backend.config import load_settings
from backend.input_gateway import ConsentInput, RawInputPayload, normalize_input
from backend.pronunciation import detect_language, script_label_for_language, strip_for_speech
from backend.tools import open_availability_action, session_store
from backend.tts_provider import EDGE_VOICES, tts_service
from backend.voice_control import (
    DEFAULT_WAKE_WORDS,
    INTERRUPT_WORDS,
    STOP_WORDS,
    classify_utterance,
    flow_controller,
)

MAX_AUDIO_BYTES = 10 * 1024 * 1024
ALLOWED_AUDIO_MIME_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/m4a",
    "audio/x-m4a",
    "audio/ogg",
    "audio/webm",
    "audio/flac",
    "audio/aac",
}
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"


class AgentRequest(RawInputPayload):
    confirm_external_action: bool = False
    require_wake_word: bool = False


class InterruptRequest(BaseModel):
    session_id: str = Field(min_length=3, max_length=64)
    action: Literal["stop", "interrupt", "barge_in"] = "interrupt"
    reason: str | None = Field(default=None, max_length=200)


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=3000)
    language_hint: str | None = Field(default="Auto")


class OpenItemRequest(BaseModel):
    session_id: str = Field(min_length=3, max_length=64)
    item_id: str = Field(min_length=1, max_length=200)
    confirmed: bool = False
    language_hint: str = Field(default="Auto")

ALLOWED_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "ALLOWED_ORIGINS", "http://localhost:8000,http://127.0.0.1:8000"
    ).split(",")
    if o.strip()
]
_vercel_url = os.getenv("VERCEL_URL", "").strip()
if _vercel_url:
    _vercel_origin = _vercel_url if _vercel_url.startswith("http") else f"https://{_vercel_url}"
    if _vercel_origin not in ALLOWED_ORIGINS:
        ALLOWED_ORIGINS.append(_vercel_origin)
_render_url = os.getenv("RENDER_EXTERNAL_URL", "").strip().rstrip("/")
if _render_url and _render_url not in ALLOWED_ORIGINS:
    ALLOWED_ORIGINS.append(_render_url)
_hits: dict[str, list[float]] = {}


def allow(key: str, limit: int = 30, window: float = 60.0) -> bool:
    now = time.monotonic()
    recent = [t for t in _hits.get(key, []) if now - t < window]
    ok = len(recent) < limit
    _hits[key] = recent + [now] if ok else recent
    return ok


def _resolve_audio_mime_type(upload: UploadFile) -> str:
    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type in ALLOWED_AUDIO_MIME_TYPES:
        return content_type

    guessed, _ = mimetypes.guess_type(upload.filename or "")
    if guessed and guessed.lower() in ALLOWED_AUDIO_MIME_TYPES:
        return guessed.lower()

    ext = Path(upload.filename or "").suffix.lower()
    ext_map = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".webm": "audio/webm",
        ".flac": "audio/flac",
        ".aac": "audio/aac",
    }
    if ext in ext_map:
        return ext_map[ext]

    raise HTTPException(
        status_code=415,
        detail=f"Unsupported audio format '{content_type or ext or 'unknown'}'. Use wav, mp3, m4a, ogg, webm, flac, or aac.",
    )


def _execute_controlled_agent(
    envelope: dict,
    *,
    require_wake_word: bool,
    confirm_external_action: bool,
    stage: str,
) -> dict:
    session_id = envelope["session_id"]
    control = classify_utterance(
        envelope["normalized_text"],
        require_wake_word=require_wake_word,
    )

    if control.action in ("stop", "interrupt"):
        new_turn_id = flow_controller.interrupt(
            session_id,
            action=control.action,
            reason=control.matched_phrase or control.action,
        )
        return {
            "status": "control",
            "stage": stage,
            "turn_id": new_turn_id,
            "control": control.to_dict(),
            "envelope": envelope,
            "agent": None,
        }

    if control.action == "wake":
        return {
            "status": "control",
            "stage": stage,
            "turn_id": flow_controller.get_state(session_id)["turn_id"],
            "control": control.to_dict(),
            "envelope": envelope,
            "agent": None,
        }

    if control.action == "ignore":
        return {
            "status": "ignored",
            "stage": stage,
            "turn_id": flow_controller.get_state(session_id)["turn_id"],
            "control": control.to_dict(),
            "envelope": envelope,
            "agent": None,
        }

    cleaned_envelope = dict(envelope)
    cleaned_envelope["normalized_text"] = control.cleaned_query
    turn_id = flow_controller.start_turn(session_id)

    try:
        agent_result = run_vihara_agent(
            cleaned_envelope,
            confirm_external_action=confirm_external_action,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Agent execution failed: {type(exc).__name__}: {exc}",
        ) from exc

    if not flow_controller.is_current(session_id, turn_id):
        return {
            "status": "interrupted",
            "stage": stage,
            "turn_id": turn_id,
            "control": {
                "action": "interrupt",
                "cleaned_query": "",
                "wake_detected": control.wake_detected,
                "matched_phrase": "in_flight_interrupt",
                "should_stop_audio": True,
                "should_cancel_inflight": True,
            },
            "envelope": cleaned_envelope,
            "agent": None,
        }

    flow_controller.clear_task(session_id, turn_id)
    return {
        "status": "ok",
        "stage": stage,
        "turn_id": turn_id,
        "control": control.to_dict(),
        "envelope": cleaned_envelope,
        "agent": agent_result,
    }


app = FastAPI(
    title="Vihara Voice API — Real-Time Full-Duplex Travel & Culture Guide",
    version="3.0.0",
)


@app.middleware("http")
async def limit_api(request, call_next):
    client_host = request.client.host if request.client else "unknown"
    if request.url.path.startswith("/api/") and not allow(client_host):
        return JSONResponse({"detail": "Too many requests."}, status_code=429)
    return await call_next(request)


app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")
if (FRONTEND_DIR / "assets").exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIR / "assets"), name="assets")


@app.get("/")
def serve_ui():
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/style.css")
def serve_css():
    return FileResponse(FRONTEND_DIR / "style.css", media_type="text/css")


@app.get("/script.js")
def serve_js():
    return FileResponse(FRONTEND_DIR / "script.js", media_type="application/javascript")


@app.get("/assets/{asset_path:path}")
def serve_asset(asset_path: str):
    assets_root = (FRONTEND_DIR / "assets").resolve()
    target = (assets_root / asset_path).resolve()
    if not str(target).startswith(str(assets_root)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Asset not found.")
    return FileResponse(target)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "version": "3.0.0",
        "capabilities": load_settings().public_status(),
        "input_modes": ["live_speech", "audio_record", "text", "audio_upload", "card_action"],
        "full_duplex_ws": "/ws/live",
    }


@app.get("/api/voice/control")
def voice_control_config():
    return {
        "input_modes": ["live_speech", "audio_record", "text", "audio_upload", "card_action"],
        "wake_words": list(DEFAULT_WAKE_WORDS),
        "stop_words": list(STOP_WORDS),
        "interrupt_words": list(INTERRUPT_WORDS),
        "voices": EDGE_VOICES,
        "endpoints": {
            "live_speech_ws": "WS /ws/live",
            "text": "POST /api/agent",
            "audio_record_or_upload": "POST /api/input/audio",
            "open_item": "POST /api/items/open",
            "session_state": "GET /api/session/{session_id}",
            "interrupt": "POST /api/agent/interrupt",
            "tts": "POST /api/speak",
        },
    }


@app.get("/api/session/{session_id}")
def get_session_state(session_id: str):
    if os.getenv("DEBUG_SESSIONS") != "1":
        raise HTTPException(status_code=404, detail="Not found.")
    return {
        "session_id": session_id,
        "flow": flow_controller.get_state(session_id),
        "cards": session_store.get_cards(session_id),
        "route": session_store.get_route(session_id),
        "pending_action": session_store.get_pending_action(session_id),
        "history": session_store.get_history(session_id),
    }


@app.post("/api/input")
def accept_input(payload: RawInputPayload):
    try:
        envelope = normalize_input(payload)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"status": "accepted", "stage": "input_gateway", "envelope": envelope}


@app.post("/api/agent")
def run_agent(payload: AgentRequest):
    try:
        envelope = normalize_input(payload)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return _execute_controlled_agent(
        envelope,
        require_wake_word=payload.require_wake_word,
        confirm_external_action=payload.confirm_external_action,
        stage=f"mode_{payload.input_mode}",
    )


@app.post("/api/items/open")
def open_item_endpoint(payload: OpenItemRequest):
    """Trigger `open_availability_action(item_id)` via click or voice REST call."""
    res = open_availability_action(
        item_id=payload.item_id,
        session_id=payload.session_id,
        confirmed=payload.confirmed,
    )
    lang = detect_language("", payload.language_hint)
    display_text, tts_text = _format_cards_summary_reply(res, lang)
    return {
        "status": res.get("status"),
        "action": res,
        "display_text": display_text,
        "tts_text": tts_text,
        "language": lang,
        "auto_booked": False,
    }


@app.post("/api/agent/interrupt")
def interrupt_agent(payload: InterruptRequest):
    new_turn_id = flow_controller.interrupt(
        payload.session_id,
        action=payload.action,
        reason=payload.reason or payload.action,
    )
    return {
        "status": "control",
        "session_id": payload.session_id,
        "turn_id": new_turn_id,
        "control": {
            "action": payload.action,
            "should_stop_audio": True,
            "should_cancel_inflight": True,
            "reason": payload.reason or payload.action,
        },
    }


@app.post("/api/input/audio")
async def accept_audio(
    session_id: str = Form(..., min_length=3, max_length=64),
    language_hint: str = Form("Auto"),
    input_mode: str = Form("audio_record"),
    location_consent: bool = Form(False),
    lat: float | None = Form(None),
    lng: float | None = Form(None),
    confirm_external_action: bool = Form(False),
    require_wake_word: bool = Form(False),
    run_agent: bool = Form(True),
    file: UploadFile = File(...),
):
    data = await file.read(MAX_AUDIO_BYTES + 1)
    if not data:
        raise HTTPException(status_code=422, detail="Empty audio file.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio exceeds 10 MB limit.")

    mime_type = _resolve_audio_mime_type(file)
    try:
        consent = ConsentInput(location_consent=location_consent, lat=lat, lng=lng)
        if (consent.lat is not None or consent.lng is not None) and not consent.location_consent:
            raise HTTPException(
                status_code=400,
                detail="Location coordinates rejected without explicit consent.",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        transcript = await asyncio.to_thread(
            transcribe_audio_bytes, data, mime_type, language_hint
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Audio transcription failed: {type(exc).__name__}",
        ) from exc

    if not transcript:
        raise HTTPException(status_code=422, detail="No speech detected in audio.")

    safe_mode = input_mode if input_mode in ("audio_record", "audio_upload", "live_speech") else "audio_record"
    payload = RawInputPayload(
        session_id=session_id,
        input_mode=safe_mode,
        language_hint=language_hint,
        text=transcript,
        consent=consent,
    )
    try:
        envelope = normalize_input(payload)
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not run_agent:
        control = classify_utterance(
            envelope["normalized_text"],
            require_wake_word=require_wake_word,
        )
        return {
            "status": "transcribed",
            "stage": f"mode_{safe_mode}",
            "transcript": transcript,
            "control": control.to_dict(),
            "envelope": envelope,
            "agent": None,
        }

    result = await asyncio.to_thread(
        _execute_controlled_agent,
        envelope,
        require_wake_word=require_wake_word,
        confirm_external_action=confirm_external_action,
        stage=f"mode_{safe_mode}",
    )
    result["transcript"] = transcript
    return result


@app.post("/api/speak")
async def speak(payload: SpeakRequest):
    cleaned = strip_for_speech(payload.text)
    if not cleaned:
        raise HTTPException(status_code=422, detail="Text is empty after stripping markdown and URLs.")
    lang = detect_language(cleaned, payload.language_hint or "Auto")
    try:
        result = await tts_service.synthesize(cleaned, language=lang)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"TTS synthesis failed: {type(exc).__name__}",
        ) from exc

    provider_header = result.provider
    if result.fallback_reason:
        provider_header = f"{result.provider}:{result.fallback_reason}"

    return Response(
        content=result.audio_bytes,
        media_type=result.media_type,
        headers={
            "X-TTS-Provider": provider_header,
            "X-TTS-Model": result.model,
            "X-TTS-Voice": result.voice_id,
            "X-TTS-Language": lang,
        },
    )


@app.websocket("/ws/live")
async def live_speech_ws(websocket: WebSocket):
    """True full-duplex WebSocket for Live Voice Mode, Text, Quick Record, and Card Actions.

    Client -> Server JSON:
      - {"type": "config", "session_id", "language_hint", "require_wake_word",
         "location_consent", "lat", "lng", "confirm_external_action", "audio_mime_type"}
      - {"type": "utterance", "text": "...", "input_mode": "live_speech" | "text"}
      - {"type": "audio_end", "mime_type": "audio/wav" | "audio/webm"}  (optional marker)
      - {"type": "barge_in"} / {"type": "stop"} / {"type": "interrupt"}
      - {"type": "card_action", "item_id": "hotel-2", "confirmed": false}
      - {"type": "ping"}

    Client -> Server Binary:
      - Raw audio bytes (VAD-segmented utterance clip) streamed directly over WS.

    Server -> Client JSON + Binary:
      - {"type": "ready", ...}
      - {"type": "configured", ...}
      - {"type": "state", "state": "listening"|"thinking"|"speaking", "turn_id": ...}
      - {"type": "barge_in_ack", "turn_id": ...}
      - {"type": "transcript", "text": "...", "turn_id": ...}
      - {"type": "reply", "turn_id": ..., "agent": {...}}
      - {"type": "audio_start", "turn_id": ..., "provider": ..., "voice_id": ..., "language": ..., "tts_text": ...}
      - <binary MP3 frames>
      - {"type": "audio_end", "turn_id": ...}
      - {"type": "action_result", "action": {...}, "display_text": ..., "tts_text": ..., "language": ...}
    """
    await websocket.accept()
    send_lock = asyncio.Lock()
    stt = {"n": 0, "done": 0}
    origin = websocket.headers.get("origin")
    if origin and origin not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    config: dict = {
        "session_id": f"live-{id(websocket)}",
        "language_hint": "Auto",
        "require_wake_word": False,
        "location_consent": False,
        "lat": None,
        "lng": None,
        "confirm_external_action": False,
        "audio_mime_type": "audio/wav",
    }

    async def send_json_safe(data: dict) -> None:
        async with send_lock:
            try:
                await websocket.send_json(data)
            except Exception:
                pass

    async def send_bytes_safe(data: bytes) -> None:
        async with send_lock:
            try:
                await websocket.send_bytes(data)
            except Exception:
                pass

    async def stream_tts_for_turn(turn_id: int, tts_text: str, language: str) -> None:
        session_id = config["session_id"]
        cleaned = strip_for_speech(tts_text)
        if not cleaned or not flow_controller.is_current(session_id, turn_id):
            return

        await send_json_safe(
            {"type": "state", "state": "speaking", "turn_id": turn_id, "session_id": session_id}
        )
        parts = [p for p in split_sentences(cleaned) if p.strip()]
        if not parts:
            return
        pending = asyncio.create_task(tts_service.synthesize(parts[0], language=language))
        try:
            for seq in range(len(parts)):
                tts_result = await pending
                if seq + 1 < len(parts):  # prepare the next sentence while sending this one
                    pending = asyncio.create_task(
                        tts_service.synthesize(parts[seq + 1], language=language))
                if not flow_controller.is_current(session_id, turn_id):
                    return
                await send_json_safe({
                    "type": "audio_start", "turn_id": turn_id, "seq": seq,
                    "media_type": tts_result.media_type, "provider": tts_result.provider,
                    "fallback_reason": tts_result.fallback_reason,
                    "voice_id": tts_result.voice_id, "model": tts_result.model,
                    "language": language, "tts_text": parts[seq],
                })
                audio = tts_result.audio_bytes
                for offset in range(0, len(audio), 32768):
                    if not flow_controller.is_current(session_id, turn_id):
                        return
                    await send_bytes_safe(audio[offset : offset + 32768])
                await send_json_safe({"type": "audio_end", "turn_id": turn_id})
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if flow_controller.is_current(session_id, turn_id):
                await send_json_safe(
                    {"type": "error", "turn_id": turn_id, "detail": f"TTS failed: {type(exc).__name__}"})
        finally:
            pending.cancel()
        if flow_controller.is_current(session_id, turn_id):
            await send_json_safe(
                {"type": "state", "state": "listening", "turn_id": turn_id, "session_id": session_id})

    async def cancel_active_turn(
        reason: str, action: str = "barge_in", emit_ack: bool = True
    ) -> int:
        had_active = flow_controller.get_state(config["session_id"]).get("has_active_task", False)
        new_turn_id = flow_controller.interrupt(
            config["session_id"], action=action, reason=reason
        )
        if emit_ack and had_active:
            await send_json_safe(
                {
                    "type": "barge_in_ack",
                    "session_id": config["session_id"],
                    "turn_id": new_turn_id,
                    "action": action,
                    "reason": reason,
                }
            )
        return new_turn_id

    async def run_live_turn(raw_text: str, input_mode: str = "live_speech") -> None:
        session_id = config["session_id"]
        try:
            payload = RawInputPayload(
                session_id=session_id,
                input_mode=input_mode,
                language_hint=config["language_hint"],
                text=raw_text,
                consent=ConsentInput(
                    location_consent=bool(config["location_consent"]),
                    lat=config["lat"],
                    lng=config["lng"],
                ),
            )
            envelope = normalize_input(payload)
        except (PermissionError, ValueError) as exc:
            await send_json_safe({"type": "error", "detail": str(exc)})
            return

        control = classify_utterance(
            envelope["normalized_text"],
            require_wake_word=bool(config["require_wake_word"]),
        )

        if control.action in ("stop", "interrupt"):
            new_turn_id = flow_controller.interrupt(
                session_id,
                action=control.action,
                reason=control.matched_phrase or control.action,
            )
            await send_json_safe(
                {
                    "type": "control",
                    "session_id": session_id,
                    "turn_id": new_turn_id,
                    "control": control.to_dict(),
                }
            )
            return

        if control.action == "wake":
            await send_json_safe(
                {
                    "type": "control",
                    "session_id": session_id,
                    "turn_id": flow_controller.get_state(session_id)["turn_id"],
                    "control": control.to_dict(),
                }
            )
            return

        if control.action == "ignore":
            await send_json_safe(
                {
                    "type": "ignored",
                    "session_id": session_id,
                    "control": control.to_dict(),
                }
            )
            return

        # Full-duplex auto barge-in: new utterance interrupts any in-flight LLM or TTS task.
        flow_controller.interrupt(session_id, action="barge_in", reason="new_utterance")
        turn_id = flow_controller.start_turn(session_id)
        cleaned_envelope = dict(envelope)
        cleaned_envelope["normalized_text"] = control.cleaned_query

        await send_json_safe(
            {
                "type": "state",
                "state": "thinking",
                "session_id": session_id,
                "turn_id": turn_id,
                "control": control.to_dict(),
            }
        )

        async def _execute_pipeline() -> None:
            try:
                agent_result = await asyncio.to_thread(
                    run_vihara_agent,
                    cleaned_envelope,
                    False,  # booking consent is per card click, never session-wide
                    lambda: flow_controller.is_current(session_id, turn_id),
                )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                if flow_controller.is_current(session_id, turn_id):
                    await send_json_safe(
                        {
                            "type": "error",
                            "turn_id": turn_id,
                            "detail": f"Agent error: {type(exc).__name__}: {exc}",
                        }
                    )
                    await send_json_safe(
                        {"type": "state", "state": "listening", "turn_id": turn_id}
                    )
                return

            if not flow_controller.is_current(session_id, turn_id):
                return

            await send_json_safe(
                {
                    "type": "reply",
                    "session_id": session_id,
                    "turn_id": turn_id,
                    "control": control.to_dict(),
                    "envelope": cleaned_envelope,
                    "agent": agent_result,
                }
            )

            await stream_tts_for_turn(
                turn_id,
                agent_result.get("tts_text") or agent_result.get("display_text") or "",
                agent_result.get("language") or "English",
            )
            flow_controller.clear_task(session_id, turn_id)

        task = asyncio.create_task(_execute_pipeline())
        flow_controller.register_task(session_id, turn_id, task)

    async def handle_card_action(item_id: str, confirmed: bool) -> None:
        session_id = config["session_id"]
        res = open_availability_action(
            item_id=item_id,
            session_id=session_id,
            confirmed=confirmed,
        )
        lang = detect_language("", config["language_hint"])
        display_text, tts_text = _format_cards_summary_reply(res, lang)

        flow_controller.interrupt(session_id, action="barge_in", reason="card_action")
        turn_id = flow_controller.start_turn(session_id)

        await send_json_safe(
            {
                "type": "action_result",
                "session_id": session_id,
                "turn_id": turn_id,
                "action": res,
                "display_text": display_text,
                "tts_text": tts_text,
                "language": lang,
            }
        )

        async def _speak_action() -> None:
            await stream_tts_for_turn(turn_id, tts_text, lang)
            flow_controller.clear_task(session_id, turn_id)

        task = asyncio.create_task(_speak_action())
        flow_controller.register_task(session_id, turn_id, task)

    def build_live_greeting(language_hint: str) -> tuple[str, str, str]:
        lang = detect_language("", language_hint or "Tenglish")
        if language_hint == "Auto":
            lang = "Tenglish"
        if lang == "Telugu":
            return (
                "Telugu",
                "నమస్కారం! నేను విహార వాయిస్, మీ ఆంధ్రప్రదేశ్ ట్రావెల్ గైడ్. ఈరోజు ఎక్కడికి వెళ్లాలి అనుకుంటున్నారు?",
                "నమస్కారం! నేను విహార వాయిస్, మీ ఆంధ్రప్రదేశ్ ట్రావెల్ గైడ్. ఈరోజు ఎక్కడికి వెళ్లాలి అనుకుంటున్నారు?",
            )
        if lang == "Hindi":
            return (
                "Hindi",
                "नमस्ते! मैं विहारा वॉइस हूं, आपकी आंध्र प्रदेश ट्रैवल गाइड। बताइए, आज कहां घूमने का प्लान है?",
                "नमस्ते! मैं विहारा वॉइस हूं, आपकी आंध्र प्रदेश ट्रैवल गाइड। बताइए, आज कहां घूमने का प्लान है?",
            )
        if lang == "English":
            return (
                "English",
                "Namaskaram! I'm Vihara Voice, your Andhra Pradesh travel buddy. Where would you like to explore today?",
                "Namaskaram! I'm Vihara Voice, your Andhra Pradesh travel buddy. Where would you like to explore today?",
            )
        # Default Tenglish: warm urban code-mixed Tenglish (Telugu script + natural English terms)
        return (
            "Tenglish",
            "Namaskaram! Nenu Vihara Voice, mee Andhra Pradesh travel buddy. Ekkadiki veldam anukuntunnaru? Hotels, food, route — edi kavali ante adagandi!",
            "నమస్కారం! నేను Vihara Voice, మీ Andhra Pradesh travel buddy. ఎక్కడికి వెళ్దాం? Hotels, food, route, ఏది కావాలంటే అడగండి!",
        )

    async def handle_greeting() -> None:
        session_id = config["session_id"]
        flow_controller.interrupt(session_id, action="barge_in", reason="greeting")
        turn_id = flow_controller.start_turn(session_id)
        lang, display_text, tts_text = build_live_greeting(config["language_hint"])
        await send_json_safe(
            {
                "type": "reply",
                "session_id": session_id,
                "turn_id": turn_id,
                "is_greeting": True,
                "agent": {
                    "session_id": session_id,
                    "language": lang,
                    "tts_script": script_label_for_language(lang),  # type: ignore[arg-type]
                    "provider": "greeting",
                    "model": "vihara_live",
                    "reply": display_text,
                    "display_text": display_text,
                    "tts_text": tts_text,
                    "tools_used": [],
                    "cards": [],
                    "route": None,
                    "action": None,
                    "requires_confirmation": False,
                },
            }
        )

        async def _speak_greeting() -> None:
            await stream_tts_for_turn(turn_id, tts_text, lang)
            flow_controller.clear_task(session_id, turn_id)

        task = asyncio.create_task(_speak_greeting())
        flow_controller.register_task(session_id, turn_id, task)

    async def handle_binary_audio(audio_bytes: bytes, mime_type: str) -> None:
        session_id = config["session_id"]
        if not audio_bytes:
            return
        if len(audio_bytes) > MAX_AUDIO_BYTES:
            await send_json_safe({"type": "error", "detail": "Audio exceeds 10 MB limit."})
            return

        # Incoming speech immediately barges in on any currently speaking/thinking turn.
        stt["n"] += 1
        my_n = stt["n"]
        stt_turn_id = flow_controller.get_state(session_id)["turn_id"]
        await send_json_safe(
            {"type": "state", "state": "thinking", "turn_id": stt_turn_id, "session_id": session_id}
        )

        try:
            transcript = await asyncio.to_thread(
                transcribe_audio_bytes,
                audio_bytes,
                mime_type,
                config["language_hint"],
            )
        except Exception as exc:
            if my_n >= stt["done"]:
                await send_json_safe(
                    {"type": "error", "detail": f"STT failed: {type(exc).__name__}: {exc}"}
                )
                await send_json_safe(
                    {"type": "state", "state": "listening", "session_id": session_id}
                )
            return

        if my_n < stt["done"]:
            return

        if not transcript:
            await send_json_safe({"type": "ignored", "reason": "empty_transcript"})
            await send_json_safe({"type": "state", "state": "listening", "session_id": session_id})
            return

        stt["done"] = my_n
        await send_json_safe({"type": "transcript", "text": transcript, "session_id": session_id})
        await run_live_turn(transcript, input_mode="live_speech")

    await send_json_safe(
        {
            "type": "ready",
            "session_id": config["session_id"],
            "capabilities": load_settings().public_status(),
            "wake_words": list(DEFAULT_WAKE_WORDS),
            "stop_words": list(STOP_WORDS),
            "interrupt_words": list(INTERRUPT_WORDS),
        }
    )

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break

            if message.get("text") is not None:
                try:
                    data = json.loads(message["text"])
                except ValueError:
                    await send_json_safe({"type": "error", "detail": "Invalid JSON message."})
                    continue

                msg_type = data.get("type")
                if msg_type == "ping":
                    await send_json_safe({"type": "pong"})
                elif msg_type == "config":
                    for key in (
                        "session_id",
                        "language_hint",
                        "require_wake_word",
                        "location_consent",
                        "lat",
                        "lng",
                        "confirm_external_action",
                        "audio_mime_type",
                    ):
                        if key in data:
                            config[key] = data[key]
                    await send_json_safe({"type": "configured", "config": config})
                elif msg_type in ("barge_in", "stop", "interrupt"):
                    # Explicit client barge_in/stop always receives an ack.
                    new_turn_id = flow_controller.interrupt(
                        config["session_id"],
                        action=msg_type,
                        reason=str(data.get("reason") or msg_type),
                    )
                    await send_json_safe(
                        {
                            "type": "barge_in_ack",
                            "session_id": config["session_id"],
                            "turn_id": new_turn_id,
                            "action": msg_type,
                            "reason": str(data.get("reason") or msg_type),
                        }
                    )
                elif msg_type == "utterance":
                    ws_host = websocket.client.host if websocket.client else "unknown"
                    if not allow(f"ws:{ws_host}"):
                        await send_json_safe({"type": "error", "detail": "Too many requests. Please wait."})
                        continue
                    mode = str(data.get("input_mode") or "live_speech")
                    if mode not in ("live_speech", "text", "audio_record", "card_action"):
                        mode = "live_speech"
                    await run_live_turn(str(data.get("text", "")), input_mode=mode)
                elif msg_type == "greeting":
                    await handle_greeting()
                elif msg_type == "card_action":
                    await handle_card_action(
                        str(data.get("item_id", "")),
                        bool(data.get("confirmed", False)),
                    )
                else:
                    await send_json_safe(
                        {"type": "error", "detail": f"Unknown message type: {msg_type}"}
                    )

            elif message.get("bytes") is not None:
                ws_host = websocket.client.host if websocket.client else "unknown"
                if not allow(f"ws:{ws_host}"):
                    await send_json_safe({"type": "error", "detail": "Too many requests. Please wait."})
                    continue
                asyncio.create_task(
                    handle_binary_audio(message["bytes"], config["audio_mime_type"])
                )
    except WebSocketDisconnect:
        pass
    finally:
        flow_controller.interrupt(config["session_id"], action="stop", reason="disconnect")