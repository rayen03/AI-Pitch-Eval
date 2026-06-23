"""PitchLens — FastAPI application entry point."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from models import EvaluationRequest, EvaluationResponse
from evaluator import evaluate_deck, SYSTEM_PROMPT

# ── Environment & API key ───────────────────────────────────────────────────

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is not set. Create a .env file with GEMINI_API_KEY=<your key>."
    )

# ── Gemini client — initialised once at module level ────────────────────────

genai.configure(api_key=GEMINI_API_KEY)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

model = genai.GenerativeModel(
    model_name=GEMINI_MODEL,
    system_instruction=SYSTEM_PROMPT,
    generation_config=genai.GenerationConfig(
        temperature=0.2,
        top_p=0.8,
    ),
)

# ── FastAPI app ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="PitchLens",
    description="AI-Powered Investor Evaluation System",
    version="1.0.0",
)

# CORS — wide open for local dev convenience
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Static files
static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    """Serve the frontend."""
    return FileResponse(str(static_dir / "index.html"))


@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_deck_endpoint(request: EvaluationRequest):
    """Evaluate a pitch deck using the Gemini-powered VC simulation."""
    try:
        result = await evaluate_deck(model, request.deck_text)
        return result
    except google_exceptions.GoogleAPIError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini API error: {exc}",
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Evaluation parsing failed: {exc}",
        ) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected error: {exc}",
        ) from exc
