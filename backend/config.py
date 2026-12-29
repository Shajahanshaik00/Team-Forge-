"""Centralized environment-driven configuration for Vihara Voice.

No vendor lock-in: LLM, STT, TTS, and Maps keys are all loaded from `.env`
with clean backwards compatibility for existing `GEMINI_*` variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    # LLM (swappable: gemini | openai_compatible | auto)
    llm_provider: str
    llm_api_key: str
    llm_model: str
    llm_base_url: str

    # Google Maps Platform (Places API New + Routes API)
    google_maps_api_key: str

    # ElevenLabs TTS (primary when configured; falls back cleanly to edge-tts)
    elevenlabs_api_key: str
    elevenlabs_voice_id: str
    elevenlabs_model: str

    # Optional provider selectors
    tts_provider: str  # auto | elevenlabs | edge_tts
    stt_provider: str  # auto | gemini | openai_compatible

    # Audio & runtime limits
    max_audio_bytes: int = 10 * 1024 * 1024

    @property
    def resolved_llm_provider(self) -> str:
        explicit = self.llm_provider.strip().lower()
        if explicit and explicit != "auto":
            return explicit
        if self.llm_base_url:
            return "openai_compatible"
        if self.llm_api_key.startswith("sk-"):
            return "openai_compatible"
        return "gemini"

    @property
    def resolved_llm_model(self) -> str:
        if self.llm_model:
            return self.llm_model
        if self.resolved_llm_provider == "openai_compatible":
            return "gpt-4o-mini"
        return "gemini-3.5-flash-lite"

    @property
    def has_llm_key(self) -> bool:
        return bool(self.llm_api_key)

    @property
    def has_maps_key(self) -> bool:
        return bool(self.google_maps_api_key)

    @property
    def has_elevenlabs(self) -> bool:
        return bool(self.elevenlabs_api_key and self.elevenlabs_voice_id)

    def public_status(self) -> dict:
        """Safe non-secret capability summary for /api/health and UI."""
        return {
            "llm_provider": self.resolved_llm_provider,
            "llm_model": self.resolved_llm_model,
            "llm_configured": self.has_llm_key,
            "maps_configured": self.has_maps_key,
            "elevenlabs_configured": self.has_elevenlabs,
            "tts_provider": (
                "elevenlabs"
                if (self.tts_provider in ("auto", "elevenlabs") and self.has_elevenlabs)
                else "edge_tts"
            ),
            "stt_provider": (
                self.resolved_llm_provider
                if self.stt_provider == "auto"
                else self.stt_provider
            ),
        }


def load_settings() -> Settings:
    load_dotenv(override=False)
    llm_api_key = (
        os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY") or ""
    ).strip()
    llm_model = (
        os.getenv("LLM_MODEL") or os.getenv("GEMINI_MODEL") or ""
    ).strip()
    return Settings(
        llm_provider=(os.getenv("LLM_PROVIDER") or "auto").strip().lower(),
        llm_api_key=llm_api_key,
        llm_model=llm_model,
        llm_base_url=(os.getenv("LLM_BASE_URL") or "").strip().rstrip("/"),
        google_maps_api_key=(os.getenv("GOOGLE_MAPS_API_KEY") or "").strip(),
        elevenlabs_api_key=(os.getenv("ELEVENLABS_API_KEY") or "").strip(),
        elevenlabs_voice_id=(os.getenv("ELEVENLABS_VOICE_ID") or "").strip(),
        elevenlabs_model=(
            os.getenv("ELEVENLABS_MODEL") or "eleven_v4_turbo"
        ).strip(),
        tts_provider=(os.getenv("TTS_PROVIDER") or "auto").strip().lower(),
        stt_provider=(os.getenv("STT_PROVIDER") or "auto").strip().lower(),
    )
