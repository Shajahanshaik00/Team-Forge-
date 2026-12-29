"""Swappable TTS Provider Layer for Vihara Voice.

Supports ElevenLabs (when ELEVENLABS_API_KEY + ELEVENLABS_VOICE_ID are set)
with automatic, native-script fallback to edge-tts:
- Telugu / Tenglish -> te-IN-ShrutiNeural (pure Telugu script)
- Hindi             -> hi-IN-SwaraNeural (Devanagari)
- English           -> en-IN-NeerjaNeural (Indian English)
"""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass

import edge_tts
from elevenlabs.client import ElevenLabs

from backend.config import Settings, load_settings
from backend.pronunciation import (
    DEVANAGARI_SCRIPT_RE,
    TELUGU_SCRIPT_RE,
    strip_for_speech,
)

ELEVENLABS_OUTPUT_FORMAT = "mp3_44100_128"
EDGE_VOICES = {
    "Telugu": os.getenv("EDGE_TTS_TELUGU_VOICE", "te-IN-ShrutiNeural"),
    "Tenglish": os.getenv("EDGE_TTS_TELUGU_VOICE", "te-IN-ShrutiNeural"),
    "Hindi": os.getenv("EDGE_TTS_HINDI_VOICE", "hi-IN-SwaraNeural"),
    "English": os.getenv("EDGE_TTS_ENGLISH_VOICE", "en-IN-NeerjaExpressiveNeural"),
}
EDGE_PROSODY = {
    "Telugu": ("+5%", "+1Hz"),
    "Tenglish": ("+5%", "+1Hz"),
    "Hindi": ("+4%", "+0Hz"),
    "English": ("+3%", "+0Hz"),
}


@dataclass
class TTSResult:
    audio_bytes: bytes
    media_type: str
    provider: str
    voice_id: str
    model: str = ""
    fallback_reason: str | None = None


class TTSProvider(ABC):
    @abstractmethod
    async def synthesize(self, text: str, language: str = "English") -> TTSResult:
        """Synthesize cleaned `tts_text` into audio bytes."""


def select_edge_voice(text: str, language: str | None = None) -> str:
    if TELUGU_SCRIPT_RE.search(text):
        return EDGE_VOICES["Telugu"]
    if DEVANAGARI_SCRIPT_RE.search(text):
        return EDGE_VOICES["Hindi"]
    if language in EDGE_VOICES:
        return EDGE_VOICES[language]
    return EDGE_VOICES["English"]


class ElevenLabsTTSProvider(TTSProvider):
    def __init__(self, api_key: str, voice_id: str, model_id: str = "eleven_v4_turbo") -> None:
        self.api_key = api_key
        self.voice_id = voice_id
        self.model_id = model_id

    def _synthesize_sync(self, text: str) -> bytes:
        from elevenlabs import VoiceSettings

        client = ElevenLabs(api_key=self.api_key)
        stream = client.text_to_speech.convert(
            voice_id=self.voice_id,
            text=text,
            model_id=self.model_id,
            output_format=ELEVENLABS_OUTPUT_FORMAT,
            voice_settings=VoiceSettings(
                stability=0.62,
                similarity_boost=0.78,
                style=0.12,
                use_speaker_boost=True,
                speed=0.96,
            ),
        )
        return b"".join(chunk for chunk in stream if chunk)

    async def synthesize(self, text: str, language: str = "English") -> TTSResult:
        audio = await asyncio.to_thread(self._synthesize_sync, text)
        if not audio:
            raise RuntimeError("ElevenLabs returned empty audio.")
        return TTSResult(
            audio_bytes=audio,
            media_type="audio/mpeg",
            provider="elevenlabs",
            voice_id=self.voice_id,
            model=self.model_id,
        )


class EdgeTTSProvider(TTSProvider):
    async def synthesize(self, text: str, language: str = "English") -> TTSResult:
        voice = select_edge_voice(text, language)
        rate, pitch = EDGE_PROSODY.get(language, ("+3%", "+0Hz"))
        communicator = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch)
        chunks: list[bytes] = []
        async for chunk in communicator.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                chunks.append(chunk["data"])
        audio = b"".join(chunks)
        if not audio:
            raise RuntimeError("edge-tts returned empty audio.")
        return TTSResult(
            audio_bytes=audio,
            media_type="audio/mpeg",
            provider="edge_tts",
            voice_id=voice,
            model="edge-neural",
        )


class TTSService:
    """High-level TTS facade with strict sanitization and automatic fallback."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()
        self.edge = EdgeTTSProvider()

    async def synthesize(self, tts_text: str, language: str = "English") -> TTSResult:
        cleaned = strip_for_speech(tts_text)
        if not cleaned:
            raise ValueError("TTS text is empty after stripping markdown and URLs.")

        s = load_settings()
        wants_eleven = s.tts_provider in ("auto", "elevenlabs")
        fallback_reason: str | None = None

        if wants_eleven and s.has_elevenlabs:
            provider = ElevenLabsTTSProvider(
                api_key=s.elevenlabs_api_key,
                voice_id=s.elevenlabs_voice_id,
                model_id=s.elevenlabs_model,
            )
            try:
                return await provider.synthesize(cleaned, language)
            except Exception as exc:
                fallback_reason = f"elevenlabs_error:{type(exc).__name__}"
        elif wants_eleven and not s.has_elevenlabs:
            fallback_reason = "no_elevenlabs_env"

        result = await self.edge.synthesize(cleaned, language)
        result.fallback_reason = fallback_reason
        return result


tts_service = TTSService()
