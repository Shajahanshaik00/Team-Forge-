"""Swappable Travel & Culture Tool Layer for Vihara Voice.

Tools:
  a) search_tourist_info(query) -> history, entry fees, timings.
  b) find_nearby_places(location, category) -> real hotels, vehicle rentals, food
     via Google Maps Places API (New), with transparent web fallback when key absent.
  c) get_route_and_redirect(origin, destination) -> distance, ETA, and Google Maps
     redirect URL via Google Maps Routes API (with redirect-only fallback).
  d) open_availability_action(item_id) -> resolves card by item_id, ordinal
     ("second hotel", "rendava hotel", "doosra"), or title match. NEVER auto-books.
  e) check_budget_fit(budget_inr, estimated_items_inr) -> INR trip budget helper.
"""

from __future__ import annotations

import re
import threading
import time
from typing import Any
from urllib.parse import quote_plus

import httpx
from ddgs import DDGS

from backend.config import load_settings

PLACES_SEARCH_TEXT_URL = "https://places.googleapis.com/v1/places:searchText"
ROUTES_COMPUTE_URL = "https://routes.googleapis.com/directions/v2:computeRoutes"

CATEGORY_QUERIES = {
    "hotel": "hotels and resorts",
    "hotels": "hotels and resorts",
    "stay": "hotels and lodges",
    "resort": "resorts",
    "vehicle_rental": "car and bike rentals",
    "rental": "car and bike rentals",
    "car_rental": "car rental",
    "bike_rental": "bike and scooter rental",
    "food": "best local restaurants and food",
    "restaurant": "restaurants",
    "cafe": "cafes",
    "attraction": "tourist attractions and places to visit",
    "temple": "famous temples",
    "beach": "beaches",
}

PRICE_LEVEL_LABELS = {
    "PRICE_LEVEL_FREE": "Free",
    "PRICE_LEVEL_INEXPENSIVE": "₹ Budget",
    "PRICE_LEVEL_MODERATE": "₹₹ Moderate",
    "PRICE_LEVEL_EXPENSIVE": "₹₹₹ Upscale",
    "PRICE_LEVEL_VERY_EXPENSIVE": "₹₹₹₹ Luxury",
}

ORDINAL_PATTERNS: list[tuple[re.Pattern[str], int]] = [
    (re.compile(r"\b(1st|first|one|modati|okato|pehla|pehle|మొదటి|ఒకటో|पहला)\b", re.I), 1),
    (re.compile(r"\b(2nd|second|two|rendava|rendo|dusra|doosra|doosre|రెండో|రెండవ|दूसरा)\b", re.I), 2),
    (re.compile(r"\b(3rd|third|three|moodava|moodo|teesra|teesre|మూడో|మూడవ|तीसरा)\b", re.I), 3),
    (re.compile(r"\b(4th|fourth|four|nalugava|nalugo|chautha|నాలుగో|चौथा)\b", re.I), 4),
    (re.compile(r"\b(5th|fifth|five|aidava|aido|panchva|ఐదో|पांचवा)\b", re.I), 5),
]


def _normalize_category(category: str) -> str:
    raw = (category or "attraction").strip().lower().replace(" ", "_")
    if raw in CATEGORY_QUERIES:
        return raw
    if any(k in raw for k in ("hotel", "stay", "lodge", "room", "resort")):
        return "hotel"
    if any(k in raw for k in ("rent", "bike", "car", "scoot", "vehicle", "cab")):
        return "vehicle_rental"
    if any(k in raw for k in ("food", "eat", "restaurant", "tiffin", "biryani", "cafe")):
        return "food"
    if "temple" in raw:
        return "temple"
    if "beach" in raw:
        return "beach"
    return "attraction"


def _build_maps_search_url(query: str, place_id: str | None = None) -> str:
    base = f"https://www.google.com/maps/search/?api=1&query={quote_plus(query)}"
    if place_id:
        return f"{base}&query_place_id={quote_plus(place_id)}"
    return base


def _build_maps_directions_url(
    origin: str, destination: str, travel_mode: str = "driving"
) -> str:
    mode_map = {
        "DRIVE": "driving",
        "DRIVING": "driving",
        "TWO_WHEELER": "driving",
        "WALK": "walking",
        "WALKING": "walking",
        "BICYCLE": "bicycling",
        "TRANSIT": "transit",
    }
    mode = mode_map.get(travel_mode.upper(), "driving")
    return (
        "https://www.google.com/maps/dir/?api=1"
        f"&origin={quote_plus(origin)}"
        f"&destination={quote_plus(destination)}"
        f"&travelmode={mode}"
    )


def _format_duration_seconds(duration_str: str | None) -> str:
    if not duration_str:
        return ""
    match = re.match(r"^(\d+(?:\.\d+)?)s$", str(duration_str).strip())
    if not match:
        return str(duration_str)
    total_sec = int(float(match.group(1)))
    hours, rem = divmod(total_sec, 3600)
    minutes = rem // 60
    if hours and minutes:
        return f"{hours} hr {minutes} min"
    if hours:
        return f"{hours} hr"
    return f"{max(1, minutes)} min"


class SessionCardStore:
    """Thread-safe per-session cache of displayed Availability Cards and Routes."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cards: dict[str, list[dict[str, Any]]] = {}
        self._routes: dict[str, dict[str, Any]] = {}
        self._history: dict[str, list[dict[str, str]]] = {}
        self._pending_action: dict[str, dict[str, Any] | None] = {}

    def set_cards(self, session_id: str, cards: list[dict[str, Any]], replace: bool = True) -> None:
        if not session_id:
            return
        with self._lock:
            existing = [] if replace else list(self._cards.get(session_id, []))
            existing.extend(cards)
            self._cards[session_id] = existing

    def get_cards(self, session_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._cards.get(session_id, []))

    def set_route(self, session_id: str, route: dict[str, Any]) -> None:
        if not session_id:
            return
        with self._lock:
            self._routes[session_id] = route

    def get_route(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._routes.get(session_id)

    def set_pending_action(self, session_id: str, action: dict[str, Any] | None) -> None:
        if not session_id:
            return
        with self._lock:
            self._pending_action[session_id] = action

    def get_pending_action(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._pending_action.get(session_id)

    def append_history(self, session_id: str, role: str, text: str, max_turns: int = 12) -> None:
        if not session_id or not text:
            return
        with self._lock:
            hist = self._history.setdefault(session_id, [])
            hist.append({"role": role, "text": text})
            if len(hist) > max_turns:
                self._history[session_id] = hist[-max_turns:]

    def get_history(self, session_id: str) -> list[dict[str, str]]:
        with self._lock:
            return list(self._history.get(session_id, []))

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            self._cards.pop(session_id, None)
            self._routes.pop(session_id, None)
            self._history.pop(session_id, None)
            self._pending_action.pop(session_id, None)

    def resolve_item(self, session_id: str, item_ref: str) -> dict[str, Any] | None:
        """Resolve an item by exact item_id, ordinal phrase, or fuzzy title match."""
        ref = (item_ref or "").strip()
        if not ref:
            return None

        with self._lock:
            cards = list(self._cards.get(session_id, []))
            route = self._routes.get(session_id)

        all_items = list(cards)
        if route:
            all_items.append(route)

        if not all_items:
            return None

        # 1) Exact item_id match
        ref_lower = ref.lower()
        for item in all_items:
            if str(item.get("item_id", "")).lower() == ref_lower:
                return item

        # 2) Route request
        if "route" in ref_lower or "map" in ref_lower or "directions" in ref_lower:
            if route and not any(k in ref_lower for k in ("hotel", "rental", "food")):
                return route

        # 3) Category-filtered ordinal match (e.g. "second hotel")
        target_cat = None
        if any(k in ref_lower for k in ("hotel", "stay", "resort", "lodge", "హోటల్", "होटल")):
            target_cat = "hotel"
        elif any(k in ref_lower for k in ("rental", "bike", "car", "vehicle", "బండి", "కారు", "गाड़ी")):
            target_cat = "vehicle_rental"
        elif any(k in ref_lower for k in ("food", "restaurant", "cafe", "భోజనం", "खाना")):
            target_cat = "food"

        pool = [c for c in cards if c.get("category") == target_cat] if target_cat else cards
        if not pool:
            pool = cards

        for pattern, idx in ORDINAL_PATTERNS:
            if pattern.search(ref):
                if 1 <= idx <= len(pool):
                    return pool[idx - 1]

        # Numeric index match ("#2", "item 2", "2")
        num_match = re.search(r"\b([1-9])\b", ref_lower)
        if num_match:
            idx = int(num_match.group(1))
            if 1 <= idx <= len(pool):
                return pool[idx - 1]

        # 4) Substring title match
        for item in all_items:
            title = str(item.get("name") or item.get("title") or "").lower()
            if title and (ref_lower in title or title in ref_lower):
                return item

        return None


session_store = SessionCardStore()


# ============================================================================
# Tool a) search_tourist_info
# ============================================================================
def search_tourist_info(query: str) -> dict[str, Any]:
    """Search Andhra Pradesh tourist info: history, culture, entry fees, timings, festivals.

    Args:
        query: Search query string, e.g. 'Lepakshi temple timings entry fee history'.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {"query": query, "results": [], "error": "Empty search query."}

    if "andhra" not in cleaned_query.lower() and "ap " not in cleaned_query.lower():
        search_q = f"{cleaned_query} Andhra Pradesh"
    else:
        search_q = cleaned_query

    try:
        with DDGS() as ddgs:
            raw_results = list(ddgs.text(search_q, max_results=5))
    except Exception as exc:
        return {
            "query": cleaned_query,
            "source": "web_search",
            "results": [],
            "error": f"Search failed: {type(exc).__name__}",
        }

    results = [
        {
            "title": str(item.get("title", "")).strip(),
            "snippet": str(item.get("body", "")).strip(),
            "url": str(item.get("href", "")).strip(),
        }
        for item in raw_results
        if isinstance(item, dict)
    ]
    return {
        "query": cleaned_query,
        "source": "web_search",
        "results": results,
    }


# ============================================================================
# Tool b) find_nearby_places (Google Maps Places API New + honest fallback)
# ============================================================================
def find_nearby_places(
    location: str,
    category: str = "hotel",
    lat: float | None = None,
    lng: float | None = None,
    max_results: int = 4,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Find real hotels, vehicle rentals, food, or attractions near a location.

    Uses Google Maps Places API (New) (`places:searchText`) when `GOOGLE_MAPS_API_KEY`
    is configured. Falls back transparently to web search + Google Maps redirect links
    so no fake availability or prices are ever fabricated.
    """
    norm_cat = _normalize_category(category)
    cat_phrase = CATEGORY_QUERIES.get(norm_cat, norm_cat.replace("_", " "))
    loc_clean = (location or "Visakhapatnam, Andhra Pradesh").strip()
    if "andhra" not in loc_clean.lower() and "india" not in loc_clean.lower():
        query_text = f"{cat_phrase} in {loc_clean}, Andhra Pradesh"
    else:
        query_text = f"{cat_phrase} in {loc_clean}"

    settings = load_settings()
    cards: list[dict[str, Any]] = []
    source = "google_places_new"
    fallback_reason: str | None = None

    if settings.has_maps_key:
        body: dict[str, Any] = {
            "textQuery": query_text,
            "maxResultCount": max(1, min(int(max_results), 8)),
            "languageCode": "en",
        }
        if lat is not None and lng is not None:
            body["locationBias"] = {
                "circle": {
                    "center": {"latitude": float(lat), "longitude": float(lng)},
                    "radius": 10000.0,
                }
            }
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": settings.google_maps_api_key,
            "X-Goog-FieldMask": (
                "places.id,places.displayName,places.formattedAddress,places.rating,"
                "places.userRatingCount,places.priceLevel,places.googleMapsUri,"
                "places.websiteUri,places.nationalPhoneNumber,places.currentOpeningHours.openNow"
            ),
        }
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(PLACES_SEARCH_TEXT_URL, json=body, headers=headers)
            if resp.status_code == 200:
                data = resp.json()
                for idx, place in enumerate(data.get("places", [])[:max_results], start=1):
                    name = (place.get("displayName") or {}).get("text") or "Unnamed Place"
                    address = place.get("formattedAddress") or loc_clean
                    place_id = place.get("id") or ""
                    maps_url = place.get("googleMapsUri") or _build_maps_search_url(
                        f"{name} {loc_clean}", place_id=place_id
                    )
                    price_raw = place.get("priceLevel")
                    open_now = (place.get("currentOpeningHours") or {}).get("openNow")
                    item_id = f"{norm_cat}-{idx}"
                    cards.append(
                        {
                            "item_id": item_id,
                            "index": idx,
                            "category": norm_cat,
                            "name": name,
                            "address": address,
                            "rating": place.get("rating"),
                            "review_count": place.get("userRatingCount"),
                            "price_label": PRICE_LEVEL_LABELS.get(price_raw, ""),
                            "open_now": open_now,
                            "phone": place.get("nationalPhoneNumber") or "",
                            "maps_url": maps_url,
                            "website_url": place.get("websiteUri") or "",
                            "redirect_url": place.get("websiteUri") or maps_url,
                            "action_label": "Check Availability" if norm_cat in ("hotel", "vehicle_rental") else "Open on Google Maps",
                            "source": "google_places_new",
                            "place_id": place_id,
                        }
                    )
            else:
                fallback_reason = f"places_api_http_{resp.status_code}"
        except Exception as exc:
            fallback_reason = f"places_api_error:{type(exc).__name__}"
    else:
        fallback_reason = "no_google_maps_api_key"

    if not cards:
        source = "web_fallback"
        try:
            with DDGS() as ddgs:
                raw_results = list(ddgs.text(f"top {query_text}", max_results=max_results))
        except Exception:
            raw_results = []

        for idx, item in enumerate(raw_results[:max_results], start=1):
            raw_title = str(item.get("title", "")).strip()
            clean_name = re.split(r"\s[-|–—:]\s", raw_title)[0].strip() or raw_title
            url = str(item.get("href", "")).strip()
            snippet = str(item.get("body", "")).strip()[:160]
            maps_url = _build_maps_search_url(f"{clean_name} {loc_clean}")
            item_id = f"{norm_cat}-{idx}"
            cards.append(
                {
                    "item_id": item_id,
                    "index": idx,
                    "category": norm_cat,
                    "name": clean_name[:72],
                    "address": loc_clean,
                    "snippet": snippet,
                    "rating": None,
                    "review_count": None,
                    "price_label": "",
                    "open_now": None,
                    "phone": "",
                    "maps_url": maps_url,
                    "website_url": url,
                    "redirect_url": url or maps_url,
                    "action_label": "Check Availability" if norm_cat in ("hotel", "vehicle_rental") else "View Details",
                    "source": "web_fallback",
                }
            )

        if not cards:
            # Always emit at least one honest Google Maps search card.
            search_url = _build_maps_search_url(query_text)
            cards.append(
                {
                    "item_id": f"{norm_cat}-1",
                    "index": 1,
                    "category": norm_cat,
                    "name": f"Search {cat_phrase.title()} in {loc_clean}",
                    "address": loc_clean,
                    "snippet": "Open Google Maps to browse live availability, ratings, and directions.",
                    "maps_url": search_url,
                    "redirect_url": search_url,
                    "action_label": "Open Google Maps",
                    "source": "maps_redirect",
                }
            )

    if session_id:
        session_store.set_cards(session_id, cards, replace=True)

    return {
        "location": loc_clean,
        "category": norm_cat,
        "source": source,
        "fallback_reason": fallback_reason,
        "count": len(cards),
        "items": cards,
    }


# ============================================================================
# Tool c) get_route_and_redirect (Google Maps Routes API + redirect fallback)
# ============================================================================
def get_route_and_redirect(
    origin: str,
    destination: str,
    travel_mode: str = "DRIVE",
    session_id: str | None = None,
) -> dict[str, Any]:
    """Calculate distance, ETA, and Google Maps redirect URL via Routes API."""
    orig = (origin or "").strip()
    dest = (destination or "").strip()
    if not orig or not dest:
        return {"error": "Both origin and destination are required."}

    mode = (travel_mode or "DRIVE").strip().upper()
    if mode not in ("DRIVE", "WALK", "BICYCLE", "TWO_WHEELER", "TRANSIT"):
        mode = "DRIVE"

    redirect_url = _build_maps_directions_url(orig, dest, mode)
    settings = load_settings()
    route_data: dict[str, Any] = {
        "item_id": "route-1",
        "index": 1,
        "category": "route",
        "name": f"{orig} → {dest}",
        "origin": orig,
        "destination": dest,
        "travel_mode": mode,
        "distance_km": None,
        "distance_text": "",
        "eta_text": "",
        "redirect_url": redirect_url,
        "maps_url": redirect_url,
        "action_label": "Open Directions in Google Maps",
        "source": "redirect_only",
        "fallback_reason": None,
    }

    if settings.has_maps_key:
        payload = {
            "origin": {"address": orig},
            "destination": {"address": dest},
            "travelMode": mode,
            "routingPreference": "TRAFFIC_AWARE" if mode in ("DRIVE", "TWO_WHEELER") else None,
            "languageCode": "en-IN",
            "units": "METRIC",
        }
        payload = {k: v for k, v in payload.items() if v is not None}
        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": settings.google_maps_api_key,
            "X-Goog-FieldMask": "routes.duration,routes.distanceMeters,routes.description",
        }
        try:
            with httpx.Client(timeout=10.0) as client:
                resp = client.post(ROUTES_COMPUTE_URL, json=payload, headers=headers)
            if resp.status_code == 200:
                routes = (resp.json() or {}).get("routes") or []
                if routes:
                    best = routes[0]
                    dist_m = int(best.get("distanceMeters") or 0)
                    dist_km = round(dist_m / 1000.0, 1) if dist_m else None
                    eta = _format_duration_seconds(best.get("duration"))
                    route_data.update(
                        {
                            "distance_km": dist_km,
                            "distance_text": f"{dist_km} km" if dist_km is not None else "",
                            "eta_text": eta,
                            "summary": best.get("description") or "",
                            "source": "google_routes_api",
                        }
                    )
                else:
                    route_data["fallback_reason"] = "routes_api_empty"
            else:
                route_data["fallback_reason"] = f"routes_api_http_{resp.status_code}"
        except Exception as exc:
            route_data["fallback_reason"] = f"routes_api_error:{type(exc).__name__}"
    else:
        route_data["fallback_reason"] = "no_google_maps_api_key"

    if session_id:
        session_store.set_route(session_id, route_data)

    return route_data


# ============================================================================
# Tool d) open_availability_action (click OR live voice; NEVER auto-books)
# ============================================================================
def open_availability_action(
    item_id: str,
    session_id: str | None = None,
    confirmed: bool = False,
) -> dict[str, Any]:
    """Prepare or confirm opening an availability/redirect card.

    NEVER auto-books or executes payment. Always returns `auto_booked=False`
    and requires explicit user confirmation before opening external links.
    """
    item = session_store.resolve_item(session_id or "", item_id) if session_id else None
    if not item:
        available = [
            f"{c.get('item_id')}: {c.get('name')}"
            for c in session_store.get_cards(session_id or "")
        ]
        return {
            "status": "not_found",
            "item_id": item_id,
            "auto_booked": False,
            "requires_confirmation": False,
            "message": (
                f"Could not find item '{item_id}'. "
                + (
                    f"Available options: {', '.join(available)}."
                    if available
                    else "Ask for nearby hotels, rentals, food, or a route first."
                )
            ),
        }

    redirect_url = item.get("redirect_url") or item.get("maps_url") or ""
    action_record = {
        "item_id": item.get("item_id"),
        "name": item.get("name"),
        "category": item.get("category"),
        "redirect_url": redirect_url,
        "maps_url": item.get("maps_url") or redirect_url,
        "action_label": item.get("action_label") or "Open Availability",
        "auto_booked": False,
        "confirmed": bool(confirmed),
        "timestamp": time.time(),
    }

    if not confirmed:
        if session_id:
            session_store.set_pending_action(session_id, action_record)
        return {
            "status": "confirmation_required",
            "auto_booked": False,
            "requires_confirmation": True,
            "item": item,
            "redirect_url": redirect_url,
            "message": (
                f"Ready to open '{item.get('name')}' ({item.get('category')}). "
                "Please confirm before opening the external page. No booking has been made."
            ),
        }

    if session_id:
        session_store.set_pending_action(session_id, None)
    return {
        "status": "ready_to_redirect",
        "auto_booked": False,
        "requires_confirmation": False,
        "confirmed": True,
        "item": item,
        "redirect_url": redirect_url,
        "message": (
            f"Confirmed! Opening '{item.get('name')}' in a new tab. "
            "No automatic booking or payment was performed."
        ),
    }


# ============================================================================
# Tool e) check_budget_fit
# ============================================================================
def check_budget_fit(budget_inr: int, estimated_items_inr: list[int]) -> dict[str, Any]:
    """Check whether estimated trip expenses in INR fit within a budget."""
    if budget_inr < 0:
        return {"error": "Budget must be non-negative.", "fits": False}
    if any(amount < 0 for amount in estimated_items_inr):
        return {"error": "Estimated expense items must be non-negative.", "fits": False}

    total_estimated = sum(estimated_items_inr)
    remaining = budget_inr - total_estimated
    fits = remaining >= 0
    return {
        "budget_inr": budget_inr,
        "estimated_items_inr": estimated_items_inr,
        "total_estimated_inr": total_estimated,
        "remaining_inr": remaining,
        "fits": fits,
        "summary": (
            f"Fits within budget with INR {remaining} remaining."
            if fits
            else f"Over budget by INR {abs(remaining)}."
        ),
    }


# ============================================================================
# Backward-compatible alias for older callers
# ============================================================================
search_travel_info = search_tourist_info


def request_booking_confirmation(
    item_type: str, item_name: str, confirmed: bool = False
) -> dict[str, Any]:
    """Legacy booking confirmation gate kept for compatibility."""
    if not confirmed:
        return {
            "status": "confirmation_required",
            "item_type": item_type,
            "item_name": item_name,
            "confirmed": False,
            "auto_booked": False,
            "message": f"Confirmation required before proceeding with {item_type} for '{item_name}'.",
        }
    return {
        "status": "confirmed_simulation",
        "item_type": item_type,
        "item_name": item_name,
        "confirmed": True,
        "auto_booked": False,
        "message": (
            f"User confirmed {item_type} request for '{item_name}'. "
            "No live payment or external provider reservation is wired."
        ),
    }


# OpenAI-compatible JSON schemas for swappable LLM tool calling
TOOL_SCHEMAS_OPENAI: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_tourist_info",
            "description": "Search Andhra Pradesh tourist info: history, culture, entry fees, timings, festivals.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string."}
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "find_nearby_places",
            "description": "Find real hotels, vehicle rentals, food, temples, or attractions near a location via Google Maps Places API (New).",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City, area, or landmark in Andhra Pradesh."},
                    "category": {
                        "type": "string",
                        "description": "Category: hotel, vehicle_rental, food, temple, beach, or attraction.",
                    },
                    "max_results": {"type": "integer", "default": 4},
                },
                "required": ["location", "category"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_route_and_redirect",
            "description": "Calculate distance, ETA, and Google Maps redirect URL between origin and destination.",
            "parameters": {
                "type": "object",
                "properties": {
                    "origin": {"type": "string"},
                    "destination": {"type": "string"},
                    "travel_mode": {
                        "type": "string",
                        "enum": ["DRIVE", "TWO_WHEELER", "WALK", "BICYCLE", "TRANSIT"],
                        "default": "DRIVE",
                    },
                },
                "required": ["origin", "destination"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_availability_action",
            "description": "Open an availability card by item_id or ordinal reference (e.g., 'hotel-2', 'second hotel'). NEVER auto-books without explicit confirmation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "item_id": {"type": "string", "description": "Item ID or spoken reference like 'second hotel'."},
                },
                "required": ["item_id"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_budget_fit",
            "description": "Check whether estimated INR trip expenses fit within a budget.",
            "parameters": {
                "type": "object",
                "properties": {
                    "budget_inr": {"type": "integer"},
                    "estimated_items_inr": {
                        "type": "array",
                        "items": {"type": "integer"},
                    },
                },
                "required": ["budget_inr", "estimated_items_inr"],
            },
        },
    },
]
