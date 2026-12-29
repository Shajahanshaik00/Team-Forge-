"""Swappable LLM + STT Provider Abstraction (no vendor lock-in).

Supports:
  1. Gemini (`google-genai`) when LLM_PROVIDER=gemini (or auto-detected).
  2. Any OpenAI-compatible HTTP endpoint (OpenAI, Groq, OpenRouter, Ollama, Together, etc.)
     via `httpx` with zero extra SDK dependencies when LLM_PROVIDER=openai_compatible
     (or LLM_BASE_URL / `sk-...` key is set).
"""

from __future__ import annotations

import json
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

import httpx
from google import genai
from google.genai import types

from backend.config import Settings, load_settings
from backend.tools import TOOL_SCHEMAS_OPENAI


@dataclass
class AgentLLMResult:
    display_text: str
    tts_text: str
    language: str
    model: str
    provider: str
    raw_text: str = ""
    tools_used: list[str] = field(default_factory=list)


def _extract_json_block(text: str) -> dict[str, Any] | None:
    if not text:
        return None
    stripped = text.strip()
    # Strip optional markdown fences around JSON
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", stripped, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else stripped
    if not candidate.startswith("{"):
        brace_match = re.search(r"(\{.*\})", stripped, flags=re.DOTALL)
        if not brace_match:
            return None
        candidate = brace_match.group(1)
    try:
        parsed = json.loads(candidate)
        return parsed if isinstance(parsed, dict) else None
    except ValueError:
        return None


def parse_structured_reply(raw_text: str, default_language: str) -> tuple[str, str, str]:
    """Parse `{language, display_text, tts_text}` JSON returned by the LLM."""
    parsed = _extract_json_block(raw_text)
    if parsed:
        lang = str(parsed.get("language") or default_language).strip().capitalize()
        if lang not in ("Telugu", "Tenglish", "Hindi", "English"):
            lang = default_language
        display = str(parsed.get("display_text") or parsed.get("reply") or "").strip()
        tts = str(parsed.get("tts_text") or parsed.get("speech_text") or display).strip()
        if display or tts:
            return display or tts, tts or display, lang
    cleaned = (raw_text or "").strip()
    return cleaned, cleaned, default_language


class LLMProvider(ABC):
    name: str

    @abstractmethod
    def run_agent_turn(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        default_language: str,
        tool_callables: dict[str, Callable[..., dict[str, Any]]],
        max_tool_calls: int = 5,
    ) -> AgentLLMResult:
        """Execute one agent turn with function calling and structured output."""

    @abstractmethod
    def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        language_hint: str = "Auto",
    ) -> str:
        """Transcribe audio bytes to text."""

    @abstractmethod
    def transliterate_to_native_script(self, text: str, target_language: str) -> str:
        """Convert Romanized Telugu/Tenglish or Hindi text into pure native script for TTS."""


class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str, model: str) -> None:
        self.api_key = api_key
        self.model = model
        self._client = genai.Client(api_key=api_key)

    def run_agent_turn(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        default_language: str,
        tool_callables: dict[str, Callable[..., dict[str, Any]]],
        max_tool_calls: int = 5,
    ) -> AgentLLMResult:
        tools_used: list[str] = []

        # Gemini SDK infers tool schemas from typed wrapper functions with docstrings.
        def search_tourist_info(query: str) -> dict[str, Any]:
            """Search Andhra Pradesh tourist info: history, culture, entry fees, timings, festivals.

            Args:
                query: Search query string.
            """
            tools_used.append("search_tourist_info")
            return tool_callables["search_tourist_info"](query=query)

        def find_nearby_places(
            location: str, category: str = "hotel", max_results: int = 4
        ) -> dict[str, Any]:
            """Find real hotels, vehicle rentals, food, temples, or attractions near a location.

            Args:
                location: City, town, or landmark in Andhra Pradesh.
                category: One of hotel, vehicle_rental, food, temple, beach, attraction.
                max_results: Maximum number of cards to return (1-8).
            """
            tools_used.append("find_nearby_places")
            return tool_callables["find_nearby_places"](
                location=location, category=category, max_results=max_results
            )

        def get_route_and_redirect(
            origin: str, destination: str, travel_mode: str = "DRIVE"
        ) -> dict[str, Any]:
            """Calculate distance, ETA, and Google Maps redirect URL between two locations.

            Args:
                origin: Starting location.
                destination: Ending location.
                travel_mode: DRIVE, TWO_WHEELER, WALK, BICYCLE, or TRANSIT.
            """
            tools_used.append("get_route_and_redirect")
            return tool_callables["get_route_and_redirect"](
                origin=origin, destination=destination, travel_mode=travel_mode
            )

        def open_availability_action(item_id: str) -> dict[str, Any]:
            """Open an availability or route card by item_id or spoken ordinal (e.g. 'second hotel').

            NEVER auto-books without explicit user confirmation.

            Args:
                item_id: Item ID like 'hotel-2' or phrase like 'second hotel'.
            """
            tools_used.append("open_availability_action")
            return tool_callables["open_availability_action"](item_id=item_id)

        def check_budget_fit(budget_inr: int, estimated_items_inr: list[int]) -> dict[str, Any]:
            """Check whether estimated INR trip expenses fit within a budget.

            Args:
                budget_inr: Total available trip budget in INR.
                estimated_items_inr: List of expense items in INR.
            """
            tools_used.append("check_budget_fit")
            return tool_callables["check_budget_fit"](
                budget_inr=budget_inr, estimated_items_inr=estimated_items_inr
            )

        chat = self._client.chats.create(
            model=self.model,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0.35,
                tools=[
                    search_tourist_info,
                    find_nearby_places,
                    get_route_and_redirect,
                    open_availability_action,
                    check_budget_fit,
                ],
                automatic_function_calling=types.AutomaticFunctionCallingConfig(
                    maximum_remote_calls=max_tool_calls
                ),
            ),
        )
        response = chat.send_message(user_prompt)
        raw_text = (response.text or "").strip()
        display_text, tts_text, language = parse_structured_reply(raw_text, default_language)
        return AgentLLMResult(
            display_text=display_text,
            tts_text=tts_text,
            language=language,
            model=self.model,
            provider=self.name,
            raw_text=raw_text,
            tools_used=tools_used,
        )

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        language_hint: str = "Auto",
    ) -> str:
        prompt = (
            f"Transcribe this audio verbatim. Expected language: {language_hint} "
            "(may contain Telugu script, Tenglish, Hindi/Devanagari, or Indian English). "
            "Preserve short control words like stop, wait, pause, cancel, aagu, ruko, vihara, "
            "and item selection phrases like 'open the second hotel' accurately. "
            "Return ONLY the transcript text with no commentary or quotes. "
            "If the audio is silent or unintelligible, return an empty string."
        )
        response = self._client.models.generate_content(
            model=self.model,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                prompt,
            ],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        return (response.text or "").strip()

    def transliterate_to_native_script(self, text: str, target_language: str) -> str:
        if target_language in ("Telugu", "Tenglish"):
            script_rule = (
                "Rewrite the following as natural spoken Tenglish. Telugu words in Telugu script, but everyday English words and place names (hotel, temple, booking, super, route) stay in English letters so they are pronounced properly. Tone: polished, warm, urban Tenglish, not formal or bookish Telugu. NO markdown, NO URLs."
            )
        elif target_language == "Hindi":
            script_rule = (
                "Convert the following text into natural spoken DEVANAGARI SCRIPT (देवनागरी ONLY). "
                "Keep place names written phonetically in Devanagari so TTS sounds native. "
                "NO Roman/English letters, NO markdown, NO URLs."
            )
        else:
            return text
        response = self._client.models.generate_content(
            model=self.model,
            contents=f"{script_rule}\n\nText:\n{text}\n\nOutput ONLY the converted script:",
            config=types.GenerateContentConfig(temperature=0.1),
        )
        return (response.text or "").strip()


class OpenAICompatibleProvider(LLMProvider):
    """Vendor-neutral HTTP adapter for OpenAI, Groq, OpenRouter, Ollama, etc."""

    name = "openai_compatible"

    def __init__(self, api_key: str, model: str, base_url: str = "") -> None:
        self.api_key = api_key
        self.model = model
        self.base_url = (base_url or "https://api.openai.com/v1").rstrip("/")

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def run_agent_turn(
        self,
        *,
        system_instruction: str,
        user_prompt: str,
        default_language: str,
        tool_callables: dict[str, Callable[..., dict[str, Any]]],
        max_tool_calls: int = 5,
    ) -> AgentLLMResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_instruction},
            {"role": "user", "content": user_prompt},
        ]
        tools_used: list[str] = []
        raw_text = ""

        with httpx.Client(timeout=30.0) as client:
            for _ in range(max_tool_calls + 1):
                body = {
                    "model": self.model,
                    "messages": messages,
                    "tools": TOOL_SCHEMAS_OPENAI,
                    "tool_choice": "auto",
                    "temperature": 0.35,
                }
                resp = client.post(
                    f"{self.base_url}/chat/completions",
                    headers=self._headers(),
                    json=body,
                )
                resp.raise_for_status()
                data = resp.json()
                choice_msg = data["choices"][0]["message"]
                tool_calls = choice_msg.get("tool_calls") or []

                if not tool_calls:
                    raw_text = (choice_msg.get("content") or "").strip()
                    break

                messages.append(choice_msg)
                for call in tool_calls:
                    fn = call.get("function") or {}
                    fn_name = fn.get("name", "")
                    args_str = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(args_str)
                    except ValueError:
                        args = {}

                    handler = tool_callables.get(fn_name)
                    if handler:
                        tools_used.append(fn_name)
                        try:
                            result = handler(**args)
                        except Exception as exc:
                            result = {"error": f"{type(exc).__name__}: {exc}"}
                    else:
                        result = {"error": f"Unknown tool: {fn_name}"}

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.get("id", fn_name),
                            "content": json.dumps(result, ensure_ascii=False),
                        }
                    )

        display_text, tts_text, language = parse_structured_reply(raw_text, default_language)
        return AgentLLMResult(
            display_text=display_text,
            tts_text=tts_text,
            language=language,
            model=self.model,
            provider=self.name,
            raw_text=raw_text,
            tools_used=tools_used,
        )

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        mime_type: str,
        language_hint: str = "Auto",
    ) -> str:
        ext_map = {
            "audio/wav": "clip.wav",
            "audio/mpeg": "clip.mp3",
            "audio/mp4": "clip.m4a",
            "audio/ogg": "clip.ogg",
            "audio/webm": "clip.webm",
            "audio/flac": "clip.flac",
        }
        filename = ext_map.get(mime_type, "clip.webm")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        files = {"file": (filename, audio_bytes, mime_type)}
        data = {"model": "whisper-1"}
        if language_hint == "Telugu":
            data["language"] = "te"
        elif language_hint == "Hindi":
            data["language"] = "hi"
        elif language_hint == "English":
            data["language"] = "en"

        with httpx.Client(timeout=30.0) as client:
            resp = client.post(
                f"{self.base_url}/audio/transcriptions",
                headers=headers,
                data=data,
                files=files,
            )
            resp.raise_for_status()
            return (resp.json().get("text") or "").strip()

    def transliterate_to_native_script(self, text: str, target_language: str) -> str:
        if target_language in ("Telugu", "Tenglish"):
            instruction = (
                "Rewrite the user text as natural spoken Tenglish: Telugu words in Telugu script, everyday English words "
                "and place names in English letters. Polished, warm, urban tone. No markdown, no URLs."
            )
        elif target_language == "Hindi":
            instruction = (
                "Convert the user text to natural spoken DEVANAGARI SCRIPT (देवनागरी ONLY). "
                "Output ONLY Devanagari script with no Roman letters, markdown, or URLs."
            )
        else:
            return text
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json={
                    "model": self.model,
                    "temperature": 0.1,
                    "messages": [
                        {"role": "system", "content": instruction},
                        {"role": "user", "content": text},
                    ],
                },
            )
            resp.raise_for_status()
            return (resp.json()["choices"][0]["message"]["content"] or "").strip()


def get_llm_provider(settings: Settings | None = None) -> LLMProvider:
    s = settings or load_settings()
    if not s.has_llm_key:
        raise RuntimeError(
            "LLM_API_KEY is not set. Add LLM_API_KEY (or GEMINI_API_KEY) to .env before running Vihara Voice."
        )
    provider = s.resolved_llm_provider
    if provider == "openai_compatible":
        return OpenAICompatibleProvider(
            api_key=s.llm_api_key,
            model=s.resolved_llm_model,
            base_url=s.llm_base_url,
        )
    return GeminiProvider(api_key=s.llm_api_key, model=s.resolved_llm_model)