"""PitchLens — FastAPI application entry point."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from google import genai
from google.genai import errors as genai_errors
from groq import AsyncGroq, APIStatusError

from models import DECK_TEXT_MAX_LENGTH, EvaluationRequest, EvaluationResponse, ExtractTextResponse
from evaluator import evaluate_deck, SYSTEM_PROMPT  # noqa: F401 (SYSTEM_PROMPT re-exported)
from document_parser import DocumentParseError, extract_text_from_bytes, MAX_FILE_SIZE_BYTES

logger = logging.getLogger(__name__)

# ── Environment ───────────────────────────────────────────────────────────────

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY is not set in .env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

# ── Provider clients — initialised once at module level ───────────────────────

# New google.genai async client — replaces the deprecated google.generativeai package
gemini_client = genai.Client(api_key=GEMINI_API_KEY)

# Groq client is optional — gracefully absent if key not set
groq_client: AsyncGroq | None = AsyncGroq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

if groq_client:
    logger.info("Groq fallback provider initialised (model: llama-3.3-70b-versatile)")
else:
    logger.warning("GROQ_API_KEY not set — Groq fallback provider disabled")

# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(
    title="PitchLens",
    description="AI-Powered Investor Evaluation System",
    version="1.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

static_dir = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return FileResponse(str(static_dir / "index.html"))


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "gemini_model": GEMINI_MODEL,
        "groq_fallback": groq_client is not None,
    }


@app.post("/extract-text", response_model=ExtractTextResponse)
async def extract_text_endpoint(file: UploadFile = File(...)):
    """Extract plain text from an uploaded pitch deck file (PDF, DOCX, or PPTX)."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required.")

    content = await file.read()
    if len(content) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_FILE_SIZE_BYTES // (1024 * 1024)} MB size limit.",
        )

    try:
        deck_text = extract_text_from_bytes(file.filename, content)
    except DocumentParseError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Unexpected error extracting text from %s", file.filename)
        raise HTTPException(status_code=500, detail="Failed to extract text from file.") from exc

    truncated = len(deck_text) > DECK_TEXT_MAX_LENGTH
    if truncated:
        deck_text = deck_text[:DECK_TEXT_MAX_LENGTH]

    return ExtractTextResponse(
        filename=file.filename,
        char_count=len(deck_text),
        deck_text=deck_text,
        truncated=truncated,
    )


@app.post("/evaluate", response_model=EvaluationResponse)
async def evaluate_deck_endpoint(request: EvaluationRequest):
    try:
        return await evaluate_deck(
            gemini_client,
            request.deck_text,
            groq_client,
            primary_model=GEMINI_MODEL,
        )
    except genai_errors.APIError as exc:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {exc}") from exc
    except APIStatusError as exc:
        raise HTTPException(status_code=502, detail=f"Groq API error: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Evaluation parsing failed: {exc}") from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unexpected error: {exc}") from exc
