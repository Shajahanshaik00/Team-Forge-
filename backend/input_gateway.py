"""Input normalization & consent validation gateway for Vihara Voice."""

import re
from pydantic import BaseModel, Field


class ConsentInput(BaseModel):
    location_consent: bool = False
    lat: float | None = Field(default=None, ge=-90, le=90)
    lng: float | None = Field(default=None, ge=-180, le=180)


class RawInputPayload(BaseModel):
    session_id: str = Field(min_length=3, max_length=64)
    input_mode: str = Field(
        pattern="^(voice_stt|live_speech|audio_record|audio_upload|text|card_action)$"
    )
    language_hint: str = Field(
        default="Auto", pattern="^(Auto|English|Telugu|Tenglish|Hindi)$"
    )
    text: str = Field(min_length=1, max_length=1500)
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    consent: ConsentInput = Field(default_factory=ConsentInput)


def normalize_input(payload: RawInputPayload) -> dict:
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", payload.text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        raise ValueError("Input text is empty after sanitization.")

    has_coords = payload.consent.lat is not None or payload.consent.lng is not None
    if has_coords and not payload.consent.location_consent:
        raise PermissionError("Location coordinates rejected without explicit consent.")

    return {
        "session_id": payload.session_id,
        "input_mode": payload.input_mode,
        "language_hint": payload.language_hint,
        "raw_text": payload.text,
        "normalized_text": cleaned,
        "confidence": payload.confidence,
        "consent": payload.consent.model_dump(),
    }
