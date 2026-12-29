# Vihara Voice — Andhra Pradesh Live AI Travel & Culture Guide

Real-time, full-duplex travel & culture voice agent for Andhra Pradesh supporting **Tenglish**, **Telugu**, **Hindi**, and **Indian English** with native-script TTS pronunciation, Google Maps Places (New) & Routes API, clickable Availability Cards (never auto-books without explicit confirmation), and an animated multi-state character UI.

## Features
- **Shared Session Input Modes**: Full-duplex Live Voice (`/ws/live`), Quick Audio Record, Text Chat, and clickable Availability Cards.
- **Warm Urban Pronunciation Protocol**: Separates `display_text` (UI) from `tts_text` (speech). Code-mixed Tenglish keeps Telugu words in `తెలుగు లిపి` and everyday English words in English letters; Hindi uses Devanagari; English uses Indian English.
- **Swappable AI & Voice Stack** (`.env` driven, no vendor lock-in):
  - LLM/STT: Gemini (`gemini-3.5-flash-lite`) or any OpenAI-compatible endpoint
  - Maps: Google Maps Places API (New) & Routes API (with honest web/redirect fallback)
  - TTS: `edge-tts` (`te-IN-ShrutiNeural`, `hi-IN-SwaraNeural`, `en-IN-NeerjaExpressiveNeural`) or ElevenLabs
- **Safety & Consent**: Consent-based location only; never auto-books without explicit confirmation.

## Local Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env   # fill in your API keys
.\.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000
```
Open **http://127.0.0.1:8000** in Chrome or Edge.

## Push to GitHub
```powershell
git init
git add .
git commit -m "Vihara Voice full-duplex AI travel agent"
git branch -M main
git remote add origin https://github.com/<your-username>/<repo-name>.git
git push -u origin main
```
*(Your `.env`, `.venv/`, and local export archives are ignored by `.gitignore` — never commit API keys.)*

## Deployment

### Option A: Render / Railway (Recommended for Full Live Voice WebSockets)
Vercel Serverless functions do **not** keep persistent WebSockets (`/ws/live`) open or retain in-memory session cards across cold starts. For full hands-free **Live Voice Mode**, deploy directly from GitHub using the included `render.yaml` / `Procfile`:
1. Create a new **Web Service** on Render/Railway linked to your GitHub repo.
2. Add your environment variables (`LLM_API_KEY`, `GOOGLE_MAPS_API_KEY`, `TTS_PROVIDER`, optional `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `ALLOWED_ORIGINS`).
3. Deploy — full-duplex `wss://.../ws/live` works out of the box.

### Option B: Vercel (UI + REST Endpoints)
Included `vercel.json` + `api/index.py` deploy the frontend and REST endpoints (`/api/health`, `/api/agent`, `/api/input/audio`, `/api/speak`, `/api/items/open`).
1. Import your GitHub repository in Vercel.
2. Add the same environment variables in **Project Settings → Environment Variables**.
3. Deploy.

> **Note:** On Vercel Serverless, `Text`, `Quick Record`, `Speak`, and card actions work via REST fallback, while persistent `/ws/live` streaming requires a stateful host like Render/Railway. Also note `frontend/assets/character/` contains ~28 MB of PNG sprite sheets.

## Environment Variables
See `.env.example` for the full list (`LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `LLM_BASE_URL`, `GOOGLE_MAPS_API_KEY`, `TTS_PROVIDER`, `ELEVENLABS_API_KEY`, `ELEVENLABS_VOICE_ID`, `ELEVENLABS_MODEL`, `EDGE_TTS_*_VOICE`, `ALLOWED_ORIGINS`).
