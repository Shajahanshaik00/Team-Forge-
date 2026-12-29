import asyncio
import re
import threading
from dataclasses import dataclass, field
from typing import Literal

ControlAction = Literal["query", "wake", "interrupt", "stop", "ignore"]

DEFAULT_WAKE_WORDS: tuple[str, ...] = (
    "hey vihara",
    "hi vihara",
    "hello vihara",
    "namaskaram vihara",
    "namaste vihara",
    "ok vihara",
    "vihara",
    "హే విహార",
    "విహార",
    "हे विहार",
    "विहार",
)

STOP_WORDS: tuple[str, ...] = (
    "stop talking",
    "stop speaking",
    "stop listening",
    "stop now",
    "stop it",
    "stop please",
    "please stop",
    "shut up",
    "be quiet",
    "quiet please",
    "exit",
    "goodbye",
    "bye",
    "quit",
    "stop",
    "aagu",
    "aapandi",
    "aapu",
    "vaddhu",
    "vaddu",
    "ruko",
    "band karo",
    "chup",
    "ఆగు",
    "ఆపండి",
    "ఆపు",
    "వద్దు",
    "रुको",
    "बंद करो",
    "बस",
)

INTERRUPT_WORDS: tuple[str, ...] = (
    "hold on",
    "wait a second",
    "wait a minute",
    "one second",
    "one moment",
    "never mind",
    "nevermind",
    "pause",
    "cancel",
    "wait",
    "interrupt",
    "quiet",
    "koncham aagu",
    "ek minute",
    "ఒక్క నిమిషం",
    "एक मिनट",
)

_OPTIONAL_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:hey|hi|hello|please|ok|okay|yo|namaste|namaskaram|vihara|హే|విహార|नमस्ते|विहार)\s*[,!.:\-]*\s*)+",
    re.IGNORECASE,
)
_OPTIONAL_POLITE_SUFFIX_RE = re.compile(
    r"(?:\s*[,!.:\-]*\s*(?:please|now|vihara|bro|anna|akka|ra|garu|ji|bhai|విహార|जी))+$",
    re.IGNORECASE,
)


def _normalize_control_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    return cleaned


def _strip_leading_wake_word(text: str, wake_words: tuple[str, ...]) -> tuple[bool, str]:
    lowered = text.lower()
    ordered = sorted(wake_words, key=len, reverse=True)
    for wake in ordered:
        wake_lower = wake.lower()
        if lowered == wake_lower:
            return True, ""
        pattern = rf"^{re.escape(wake_lower)}(?:[\s,!.:\-]+(.*))?$"
        match = re.match(pattern, lowered, flags=re.DOTALL)
        if match:
            # Slice original text to preserve casing/script of the remainder.
            remainder = text[len(wake):].lstrip(" ,!.:-\t")
            return True, remainder.strip()
    return False, text


def _matches_control_phrase(text: str, phrases: tuple[str, ...]) -> str | None:
    """Match standalone or politely wrapped control phrases without triggering on mid-sentence nouns
    like 'bus stop near Tirupati' or 'non-stop train'."""
    candidate = text.strip(" ,!.:-?").lower()
    if not candidate:
        return None

    ordered = sorted(phrases, key=len, reverse=True)
    for phrase in ordered:
        p = phrase.lower()
        if candidate == p:
            return phrase

    stripped = _OPTIONAL_POLITE_PREFIX_RE.sub("", candidate).strip(" ,!.:-?")
    stripped = _OPTIONAL_POLITE_SUFFIX_RE.sub("", stripped).strip(" ,!.:-?")
    for phrase in ordered:
        p = phrase.lower()
        if stripped == p:
            return phrase

    return None


@dataclass
class ControlResult:
    action: ControlAction
    cleaned_query: str
    wake_detected: bool
    matched_phrase: str | None = None
    should_stop_audio: bool = False
    should_cancel_inflight: bool = False

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "cleaned_query": self.cleaned_query,
            "wake_detected": self.wake_detected,
            "matched_phrase": self.matched_phrase,
            "should_stop_audio": self.should_stop_audio,
            "should_cancel_inflight": self.should_cancel_inflight,
        }


def classify_utterance(
    text: str,
    require_wake_word: bool = False,
    wake_words: tuple[str, ...] = DEFAULT_WAKE_WORDS,
) -> ControlResult:
    """Classify a text or transcribed utterance into query / wake / interrupt / stop / ignore.

    Stop and interrupt phrases always take precedence so users can break out of an active flow
    or interrupt spoken playback immediately, even when wake-word gating is enabled.
    """
    normalized = _normalize_control_text(text)
    if not normalized:
        return ControlResult(
            action="ignore",
            cleaned_query="",
            wake_detected=False,
        )

    wake_detected, after_wake = _strip_leading_wake_word(normalized, wake_words)

    # Check stop/interrupt on both raw text and post-wake remainder (e.g. "Hey Vihara stop").
    stop_match = _matches_control_phrase(normalized, STOP_WORDS) or (
        _matches_control_phrase(after_wake, STOP_WORDS) if wake_detected and after_wake else None
    )
    if stop_match:
        return ControlResult(
            action="stop",
            cleaned_query="",
            wake_detected=wake_detected,
            matched_phrase=stop_match,
            should_stop_audio=True,
            should_cancel_inflight=True,
        )

    interrupt_match = _matches_control_phrase(normalized, INTERRUPT_WORDS) or (
        _matches_control_phrase(after_wake, INTERRUPT_WORDS) if wake_detected and after_wake else None
    )
    if interrupt_match:
        return ControlResult(
            action="interrupt",
            cleaned_query="",
            wake_detected=wake_detected,
            matched_phrase=interrupt_match,
            should_stop_audio=True,
            should_cancel_inflight=True,
        )

    if wake_detected and not after_wake:
        return ControlResult(
            action="wake",
            cleaned_query="",
            wake_detected=True,
            matched_phrase=normalized,
            should_stop_audio=True,
            should_cancel_inflight=False,
        )

    if require_wake_word and not wake_detected:
        return ControlResult(
            action="ignore",
            cleaned_query="",
            wake_detected=False,
        )

    query = after_wake if wake_detected else normalized
    return ControlResult(
        action="query",
        cleaned_query=query,
        wake_detected=wake_detected,
        should_stop_audio=False,
        should_cancel_inflight=False,
    )


@dataclass
class _SessionState:
    turn_id: int = 0
    last_action: str = "idle"
    last_reason: str | None = None
    active_task: asyncio.Task | None = None


class SessionFlowController:
    """Tracks active generation/turn IDs per session so stop/interrupt cancels in-flight work
    and drops stale replies safely across both HTTP and WebSocket flows."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, _SessionState] = {}

    def _get(self, session_id: str) -> _SessionState:
        if session_id not in self._sessions:
            self._sessions[session_id] = _SessionState()
        return self._sessions[session_id]

    def start_turn(self, session_id: str) -> int:
        with self._lock:
            state = self._get(session_id)
            state.turn_id += 1
            state.last_action = "processing"
            state.last_reason = None
            return state.turn_id

    def is_current(self, session_id: str, turn_id: int) -> bool:
        with self._lock:
            state = self._sessions.get(session_id)
            return bool(state and state.turn_id == turn_id)

    def register_task(self, session_id: str, turn_id: int, task: asyncio.Task) -> None:
        with self._lock:
            state = self._get(session_id)
            if state.turn_id == turn_id:
                state.active_task = task

    def clear_task(self, session_id: str, turn_id: int) -> None:
        with self._lock:
            state = self._sessions.get(session_id)
            if state and state.turn_id == turn_id:
                state.active_task = None
                if state.last_action == "processing":
                    state.last_action = "idle"

    def interrupt(self, session_id: str, action: str = "interrupt", reason: str | None = None) -> int:
        task_to_cancel: asyncio.Task | None = None
        with self._lock:
            state = self._get(session_id)
            state.turn_id += 1
            state.last_action = action
            state.last_reason = reason
            task_to_cancel = state.active_task
            state.active_task = None
            new_turn_id = state.turn_id

        if task_to_cancel and not task_to_cancel.done():
            task_to_cancel.cancel()
        return new_turn_id

    def get_state(self, session_id: str) -> dict:
        with self._lock:
            state = self._sessions.get(session_id)
            if not state:
                return {"session_id": session_id, "turn_id": 0, "status": "idle", "reason": None}
            return {
                "session_id": session_id,
                "turn_id": state.turn_id,
                "status": state.last_action,
                "reason": state.last_reason,
                "has_active_task": bool(state.active_task and not state.active_task.done()),
            }


flow_controller = SessionFlowController()
