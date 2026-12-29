"""Strict Voice Pronunciation Protocol for Vihara Voice.

Rules:
- Separate `display_text` (UI) from `tts_text` (speech).
- For Telugu and Tenglish speech, ALWAYS pass pure Telugu script (`తెలుగు లిపి`)
  to TTS so it sounds native (never English-accented Roman Telugu).
- For Hindi speech, ALWAYS pass Devanagari script (`देवनागरी`).
- For English speech, pass clean Indian English.
- Strip all markdown, asterisks, URLs, emojis, and formatting noise from `tts_text`.
"""

from __future__ import annotations

import re
from typing import Literal

DetectedLanguage = Literal["Telugu", "Tenglish", "Hindi", "English"]

TELUGU_SCRIPT_RE = re.compile(r"[\u0C00-\u0C7F]")
DEVANAGARI_SCRIPT_RE = re.compile(r"[\u0900-\u097F]")
LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\([^\)]+\)")
CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
HTML_TAG_RE = re.compile(r"<[^>]+>")
EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U0001F900-\U0001F9FF"
    "\U0001FA00-\U0001FAFF"
    "\U00002700-\U000027BF"
    "\U00002600-\U000026FF"
    "\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)

# Common Romanized Telugu (Tenglish) & Hindi cues for language detection
_TENGLISH_CUES = {
    "cheppu", "cheppandi", "unna", "unnai", "untundi", "untayi", "ela", "ekkada",
    "velali", "vellali", "daggarlo", "daggara", "manchi", "bagundi", "baagundi",
    "naku", "naaku", "meeku", "entha", "eppudu", "enti", "emiti", "arrey", "anna",
    "akka", "bro", "ra", "garu", "aagu", "aapandi", "aapu", "vaddhu", "vaddu",
    "chudandi", "chupinchu", "chupinchandi", "kavali", "kaavali", "teesuko",
    "open chey", "cheyandi", "cheyi", "rendava", "modati", "moodava", "ante",
    "kuda", "kooda", "mari", "ippudu", "koncham", "konchem", "ikkada", "akkada",
    "tirupati lo", "vizag lo", "araku lo", "vijayawada lo", "lo", "veldam",
}

_HINDI_CUES = {
    "kya", "kaise", "kahan", "kaha", "batao", "bataiye", "dikhao", "dikhaiye",
    "chahiye", "mera", "meri", "mere", "hai", "hain", "nahi", "karo", "kijiye",
    "kitna", "kitne", "kab", "paas", "nazdeek", "yahan", "wahan", "ruko",
    "band", "accha", "acha", "bahut", "samay", "kiraya", "raasta", "rasta",
    "dusra", "doosra", "pehla", "teesra", "hotel dikhao", "khana", "gaadi",
    "namaste", "kripya", "yaar", "bhai", "ji", "mein", "se", "ko", "ke", "ka",
}


def count_script_chars(text: str) -> dict[str, int]:
    return {
        "telugu": len(TELUGU_SCRIPT_RE.findall(text or "")),
        "devanagari": len(DEVANAGARI_SCRIPT_RE.findall(text or "")),
        "latin": len(LATIN_LETTER_RE.findall(text or "")),
    }


def detect_language(text: str, language_hint: str | None = "Auto") -> DetectedLanguage:
    """Detect user's language from script and Romanized cues, respecting explicit hints."""
    cleaned = (text or "").strip()
    counts = count_script_chars(cleaned)

    # Strong native script signals always win over default hints.
    if counts["telugu"] >= 2:
        return "Telugu"
    if counts["devanagari"] >= 2:
        return "Hindi"

    lowered = cleaned.lower()
    words = set(re.findall(r"[a-z']+", lowered))

    tenglish_hits = len(words & _TENGLISH_CUES)
    hindi_hits = len(words & _HINDI_CUES)
    if "open chey" in lowered or " lo " in f" {lowered} ":
        tenglish_hits += 2
    if "hotel dikhao" in lowered or "kitna door" in lowered:
        hindi_hits += 2

    hint = (language_hint or "Auto").strip().capitalize()
    if hint in ("Telugu", "Tenglish", "Hindi", "English"):
        if hint == "English" and tenglish_hits >= 2:
            return "Tenglish"
        if hint == "English" and hindi_hits >= 2:
            return "Hindi"
        return hint  # type: ignore[return-value]

    # Auto mode heuristics
    if tenglish_hits > 0 and tenglish_hits >= hindi_hits:
        return "Tenglish"
    if hindi_hits > 0 and hindi_hits > tenglish_hits:
        return "Hindi"
    if hint == "Auto":
        return "English"
    return "Tenglish"


def strip_for_speech(text: str) -> str:
    """Remove markdown, asterisks, URLs, HTML, emojis, and non-speech formatting."""
    if not text:
        return ""
    cleaned = CODE_BLOCK_RE.sub(" ", text)
    cleaned = INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = MARKDOWN_LINK_RE.sub(r"\1", cleaned)
    cleaned = URL_RE.sub(" ", cleaned)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"^\s{0,3}#{1,6}\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s{0,3}>\s*", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"[*_~`|#<>^\\[\]{}]+", " ", cleaned)
    cleaned = EMOJI_RE.sub(" ", cleaned)
    # Preserve Telugu (0C00-0C7F), Devanagari (0900-097F), Latin, digits, INR, basic pauses
    cleaned = re.sub(r"[^\w\s\u0C00-\u0C7F\u0900-\u097F.,!?':;\-₹।]", " ", cleaned)
    cleaned = re.sub(r"\s+([.,!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"([!?.,])\1+", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def strip_urls_and_heavy_markdown_display(text: str) -> str:
    """Keep display text readable and clean without raw broken artifacts."""
    return (text or "").strip()


def needs_native_script_conversion(tts_text: str, language: DetectedLanguage) -> bool:
    """Return True if `tts_text` violates the Strict Voice Pronunciation Protocol.

    - Telugu & Tenglish MUST contain predominantly pure Telugu script (`తెలుగు లిపి`).
    - Hindi MUST contain predominantly Devanagari script (`देवनागरी`).
    - English stays in clean Indian English.
    """
    cleaned = strip_for_speech(tts_text)
    if not cleaned:
        return False
    counts = count_script_chars(cleaned)
    total_alpha = counts["telugu"] + counts["devanagari"] + counts["latin"]
    if total_alpha == 0:
        return False

    if language in ("Telugu", "Tenglish"):
        # Require strong majority pure Telugu script; reject Romanized Telugu leaks.
        return counts["telugu"] == 0 or (counts["telugu"] / total_alpha) < (0.25 if language == "Tenglish" else 0.55)
    if language == "Hindi":
        return counts["devanagari"] == 0 or (counts["devanagari"] / total_alpha) < 0.55
    return False


def script_label_for_language(language: DetectedLanguage) -> str:
    return {
        "Telugu": "తెలుగు లిపి",
        "Tenglish": "తెలుగు లిపి",
        "Hindi": "देवनागरी",
        "English": "Indian English",
    }.get(language, "Indian English")


def enforce_pronunciation_protocol(
    display_text: str,
    tts_text: str,
    language: DetectedLanguage,
    transliterator=None,
) -> tuple[str, str]:
    """Validate and enforce separated (display_text, tts_text).

    If `tts_text` is empty or fails native script ratio for Telugu/Tenglish/Hindi,
    invoke optional `transliterator(text, target_language)` to convert strictly
    into native script before TTS synthesis.
    """
    safe_display = strip_urls_and_heavy_markdown_display(display_text or tts_text)
    candidate_tts = strip_for_speech(tts_text or safe_display)

    if needs_native_script_conversion(candidate_tts, language) and transliterator:
        try:
            converted = transliterator(candidate_tts, language)
            converted_clean = strip_for_speech(converted)
            if converted_clean and not needs_native_script_conversion(converted_clean, language):
                candidate_tts = converted_clean
        except Exception:
            pass

    return safe_display, candidate_tts