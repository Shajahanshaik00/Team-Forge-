"""Vihara Voice Agent Orchestrator.

Workflow Order:
  Listen -> Detect language & location consent -> Call swappable tools ->
  Enforce native-script `tts_text` separated from `display_text` ->
  Push clickable Availability / Route Cards -> Wait for voice/click selection & redirect.
"""

from __future__ import annotations

import json
import re
from typing import Any

from backend.config import load_settings
from backend.llm_provider import get_llm_provider
from backend.pronunciation import (
    detect_language,
    enforce_pronunciation_protocol,
    script_label_for_language,
)
from backend.tools import (
    check_budget_fit,
    find_nearby_places,
    get_route_and_redirect,
    open_availability_action,
    search_tourist_info,
    session_store,
)

SYSTEM_INSTRUCTION = """You are Vihara Voice, a warm, lively Andhra Pradesh travel & culture real-time voice guide (like a friendly Vizag/Vijayawada local buddy).

STRICT OUTPUT FORMAT (mandatory):
Return ONLY valid JSON with these exact keys (no prose outside JSON, no markdown code fence):
{
  "language": "Telugu" | "Tenglish" | "Hindi" | "English",
  "display_text": "Warm, concise reply for the UI screen (2-4 sentences). May be Tenglish, Telugu, Hindi, or Indian English matching the user.",
  "tts_text": "Pure spoken script ONLY — ZERO markdown, ZERO asterisks, ZERO bullet points, ZERO URLs, ZERO emojis."
}

STRICT VOICE PRONUNCIATION PROTOCOL:
1. If `language` is "Telugu" or "Tenglish":
   - `display_text`: Natural friendly Tenglish (or Telugu script if the user used Telugu script).
   - `tts_text`: Code-mixed speech. Telugu words in Telugu script, but everyday English words and place names (hotel, temple, booking, super, route) stay in English letters so they are pronounced properly. Tone: polished, warm, urban Tenglish, not formal or bookish Telugu. NEVER write Telugu words in Roman letters.
   Example:
     display_text: "Arrey, Araku Valley ante super vibe untundi! Kinna 3 manchi hotels chupinchanu, edaina open cheyalante cheppu."
     tts_text: "అరకు Valley నిజంగా super vibe ఉంటుంది! కింద మూడు మంచి hotels చూపించాను, ఏదైనా open చేయాలంటే చెప్పండి."
2. If `language` is "Hindi":
   - `display_text`: Friendly conversational Hindi.
   - `tts_text`: ALWAYS pure Devanagari script (`देवनागरी`) ONLY! NEVER Roman Hindi in `tts_text`.
3. If `language` is "English":
   - `display_text`: Friendly, warm Indian English.
   - `tts_text`: Clean natural Indian English (no markdown, no URLs).
4. Strip ALL markdown, asterisks, bullet numbers, hashtags, URLs, and emojis from `tts_text`.

TOOL USAGE RULES:
- `search_tourist_info(query)`: Use for history, culture, entry fees, darshan/temple timings, best season, festivals.
- `find_nearby_places(location, category)`: Use for real hotels, vehicle rentals, food, temples, or beaches. Push clickable Availability Cards automatically.
- `get_route_and_redirect(origin, destination)`: Use for distance, ETA, and Google Maps redirect link.
- `open_availability_action(item_id)`: Use when the user asks to open/select a shown card by click or voice (e.g., "open the second hotel", "rendava hotel open chey", "hotel-2"). NEVER claim a booking/payment is completed or auto-booked! Always ask for explicit confirmation to open the redirect link.
- `check_budget_fit(budget_inr, estimated_items_inr)`: Use for INR trip budgets.

SAFETY RULES:
- Consent-based location ONLY: never reference or fabricate user coordinates unless `location_consent=true` with coordinates in context.
- Emergencies: advise calling 112 (or 108 for medical emergency) directly; never claim to dispatch services.
- Never auto-book hotels, vehicles, tickets, or darshan slots without explicit user confirmation.
"""

_VOICE_SELECT_RE = re.compile(
    r"\b(open|select|show|book|check|view|choose|pick|teruvu|open chey|chupinchu|kholo|dikhao|ఓపెన్|చూపించు|खोलो|दिखाओ)\b",
    re.I,
)
_ORDINAL_OR_ID_RE = re.compile(
    r"\b(first|second|third|fourth|fifth|1st|2nd|3rd|4th|5th|modati|rendava|rendo|moodava|pehla|dusra|doosra|teesra|hotel-\d+|vehicle_rental-\d+|food-\d+|route-\d+|మొదటి|రెండో|మూడో|पहला|दूसरा|तीसरा)\b",
    re.I,
)


def _build_user_prompt(
    envelope: dict[str, Any],
    detected_language: str,
    confirm_external_action: bool,
) -> str:
    session_id = envelope.get("session_id", "")
    user_text = envelope.get("normalized_text") or envelope.get("text") or ""
    consent = envelope.get("consent") or {}
    location_consent = bool(consent.get("location_consent", False))

    if location_consent and consent.get("lat") is not None and consent.get("lng") is not None:
        location_line = (
            f"Location (consented): lat={consent['lat']}, lng={consent['lng']}"
        )
    elif location_consent:
        location_line = "Location: consent enabled, no GPS coordinates supplied."
    else:
        location_line = "Location: NOT consented (do not assume or ask for coordinates)."

    history = session_store.get_history(session_id)[-6:]
    history_block = ""
    if history:
        lines = [f"{item['role']}: {item['text']}" for item in history]
        history_block = "Recent conversation:\n" + "\n".join(lines) + "\n\n"

    active_cards = session_store.get_cards(session_id)
    active_route = session_store.get_route(session_id)
    cards_block = ""
    if active_cards or active_route:
        summary_lines = [
            f"- {c.get('item_id')} (#{c.get('index')} {c.get('category')}): {c.get('name')}"
            for c in active_cards[:6]
        ]
        if active_route:
            summary_lines.append(
                f"- {active_route.get('item_id')} (route): {active_route.get('name')}"
            )
        cards_block = "Currently shown Availability Cards:\n" + "\n".join(summary_lines) + "\n\n"

    return (
        f"Detected language: {detected_language}\n"
        f"{location_line}\n"
        f"Explicit confirm_external_action flag: {confirm_external_action}\n\n"
        f"{history_block}"
        f"{cards_block}"
        f"User query: {user_text}"
    )


def _format_cards_summary_reply(
    action_result: dict[str, Any], language: str
) -> tuple[str, str]:
    """Generate clean native-script fallback reply if LLM key isn't set or direct card click occurs."""
    item = action_result.get("item") or {}
    name = item.get("name") or "selected option"
    status = action_result.get("status")

    if status == "not_found":
        msg = action_result.get("message") or "Item not found."
        if language in ("Telugu", "Tenglish"):
            return msg, "మీరు అడిగిన ఆప్షన్ కనిపించలేదు. దయచేసి మళ్లీ చెప్పండి."
        if language == "Hindi":
            return msg, "आपने जो विकल्प मांगा वह नहीं मिला। कृपया दोबारा बताएं।"
        return msg, msg

    if status == "ready_to_redirect":
        display = f"Confirmed! Opening {name} in a new tab. No automatic booking or payment was made."
        if language in ("Telugu", "Tenglish"):
            return display, "సరే, నిర్ధారించారు! ఈ ఆప్షన్ కొత్త ట్యాబ్ లో ఓపెన్ అవుతోంది. ఎలాంటి ఆటోమేటిక్ బుకింగ్ జరగలేదు."
        if language == "Hindi":
            return display, "ठीक है, पुष्टि हो गई! यह विकल्प नए टैब में खुल रहा है। कोई ऑटोमैटिक बुकिंग नहीं हुई है।"
        return display, display

    display = (
        f"Ready to open {name}. Please confirm below to open the external page — "
        "I will never auto-book without your explicit confirmation."
    )
    if language in ("Telugu", "Tenglish"):
        return (
            display,
            "ఈ ఆప్షన్ ఓపెన్ చేయడానికి సిద్ధంగా ఉంది. దయచేసి కింద కన్ఫర్మ్ చేయండి. మీ అనుమతి లేకుండా ఎప్పుడూ ఆటో బుక్ చేయను.",
        )
    if language == "Hindi":
        return (
            display,
            "यह विकल्प खोलने के लिए तैयार है। कृपया नीचे पुष्टि करें। आपकी अनुमति के बिना कोई बुकिंग नहीं होगी।",
        )
    return display, display


def run_vihara_agent(
    envelope: dict[str, Any], confirm_external_action: bool = False, is_current=lambda: True
) -> dict[str, Any]:
    """Execute the full Vihara Voice workflow turn."""
    session_id = str(envelope.get("session_id") or "")
    user_text = envelope.get("normalized_text") or envelope.get("text") or ""
    language_hint = envelope.get("language_hint") or "Auto"
    consent = envelope.get("consent") or {}
    location_consent = bool(consent.get("location_consent", False))
    lat = consent.get("lat") if location_consent else None
    lng = consent.get("lng") if location_consent else None

    detected_lang = detect_language(user_text, language_hint)
    settings = load_settings()

    emitted_cards: list[dict[str, Any]] = []
    emitted_route: dict[str, Any] | None = None
    action_result: dict[str, Any] | None = None
    requires_confirmation = False
    pending_action: dict[str, Any] | None = None

    def wrapped_search_tourist_info(query: str) -> dict[str, Any]:
        return search_tourist_info(query)

    def wrapped_find_nearby_places(
        location: str, category: str = "hotel", max_results: int = 4
    ) -> dict[str, Any]:
        nonlocal emitted_cards
        if not is_current():
            return {"error": "cancelled"}
        res = find_nearby_places(
            location=location,
            category=category,
            lat=lat,
            lng=lng,
            max_results=max_results,
            session_id=session_id,
        )
        emitted_cards = res.get("items") or []
        return res

    def wrapped_get_route_and_redirect(
        origin: str, destination: str, travel_mode: str = "DRIVE"
    ) -> dict[str, Any]:
        nonlocal emitted_route
        if not is_current():
            return {"error": "cancelled"}
        res = get_route_and_redirect(
            origin=origin,
            destination=destination,
            travel_mode=travel_mode,
            session_id=session_id,
        )
        if not res.get("error"):
            emitted_route = res
        return res

    def wrapped_open_availability_action(item_id: str) -> dict[str, Any]:
        nonlocal action_result, requires_confirmation, pending_action
        if not is_current():
            return {"error": "cancelled"}
        res = open_availability_action(
            item_id=item_id,
            session_id=session_id,
            confirmed=bool(confirm_external_action),
        )
        action_result = res
        if res.get("requires_confirmation"):
            requires_confirmation = True
            pending_action = res
        return res

    def wrapped_check_budget_fit(budget_inr: int, estimated_items_inr: list[int]) -> dict[str, Any]:
        return check_budget_fit(budget_inr, estimated_items_inr)

    tool_callables = {
        "search_tourist_info": wrapped_search_tourist_info,
        "find_nearby_places": wrapped_find_nearby_places,
        "get_route_and_redirect": wrapped_get_route_and_redirect,
        "open_availability_action": wrapped_open_availability_action,
        "check_budget_fit": wrapped_check_budget_fit,
    }

    # Fast deterministic path for voice/text card selection (e.g. "open the second hotel")
    # so it always works instantaneously even when an LLM provider is slow or unconfigured.
    if (
        _VOICE_SELECT_RE.search(user_text)
        and _ORDINAL_OR_ID_RE.search(user_text)
        and (session_store.get_cards(session_id) or session_store.get_route(session_id))
    ):
        direct_action = wrapped_open_availability_action(user_text)
        if direct_action.get("status") != "not_found":
            display_text, tts_text = _format_cards_summary_reply(direct_action, detected_lang)
            session_store.append_history(session_id, "user", user_text)
            session_store.append_history(session_id, "assistant", display_text)
            return {
                "session_id": session_id,
                "language": detected_lang,
                "language_hint": language_hint,
                "tts_script": script_label_for_language(detected_lang),
                "provider": "deterministic_action",
                "model": "card_resolver",
                "reply": display_text,
                "display_text": display_text,
                "tts_text": tts_text,
                "tools_used": ["open_availability_action"],
                "cards": session_store.get_cards(session_id),
                "route": session_store.get_route(session_id),
                "action": direct_action,
                "requires_confirmation": bool(direct_action.get("requires_confirmation")),
                "pending_action": direct_action if direct_action.get("requires_confirmation") else None,
                "pending_booking": direct_action if direct_action.get("requires_confirmation") else None,
                "confirm_external_action": bool(confirm_external_action),
            }

    provider = get_llm_provider(settings)
    user_prompt = _build_user_prompt(envelope, detected_lang, confirm_external_action)

    llm_result = provider.run_agent_turn(
        system_instruction=SYSTEM_INSTRUCTION,
        user_prompt=user_prompt,
        default_language=detected_lang,
        tool_callables=tool_callables,
        max_tool_calls=5,
    )

    final_lang = llm_result.language if llm_result.language in ("Telugu", "Tenglish", "Hindi", "English") else detected_lang
    display_text, tts_text = enforce_pronunciation_protocol(
        llm_result.display_text,
        llm_result.tts_text,
        final_lang,  # type: ignore[arg-type]
        transliterator=provider.transliterate_to_native_script,
    )

    if not display_text:
        display_text = "Sorry, I could not generate a response right now. Please try again."
        tts_text = display_text if final_lang == "English" else tts_text

    # Persist only if the user has not interrupted this turn
    if is_current():
        session_store.append_history(session_id, "user", user_text)
        session_store.append_history(session_id, "assistant", display_text)

    # Also keep legacy pending_booking field populated for backward compatibility
    return {
        "session_id": session_id,
        "language": final_lang,
        "language_hint": language_hint,
        "tts_script": script_label_for_language(final_lang),  # type: ignore[arg-type]
        "provider": llm_result.provider,
        "model": llm_result.model,
        "reply": display_text,
        "display_text": display_text,
        "tts_text": tts_text,
        "tools_used": llm_result.tools_used,
        "cards": emitted_cards,
        "route": emitted_route,
        "action": action_result,
        "requires_confirmation": requires_confirmation,
        "pending_action": pending_action,
        "pending_booking": pending_action,
        "confirm_external_action": bool(confirm_external_action),
    }


def transcribe_audio_bytes(
    audio_bytes: bytes,
    mime_type: str,
    language_hint: str = "Auto",
) -> str:
    """Transcribe audio bytes using the configured swappable LLM/STT provider."""
    if not audio_bytes:
        raise ValueError("Audio payload is empty.")
    provider = get_llm_provider(load_settings())
    return provider.transcribe_audio(audio_bytes, mime_type, language_hint)