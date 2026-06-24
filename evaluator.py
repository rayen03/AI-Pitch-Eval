"""PitchLens — Prompt engineering, provider dispatch, parsing & validation.

Provider chain (in order):
  1. Gemini 2.5 Flash  (primary — free tier, 5 RPM)
  2. Gemini 2.0 Flash  (secondary — free tier, 15 RPM)
  3. Groq / llama-3.3-70b-versatile  (tertiary — generous free tier, no RPM wall)

Each provider is tried in sequence. A quota error (429) from Gemini causes an
immediate step-down to the next provider — the user is never blocked waiting
for a retry-after delay inside the chain.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Optional

from google import genai
from google.genai import errors as genai_errors
from groq import AsyncGroq, APIStatusError

from models import EvaluationResponse

logger = logging.getLogger(__name__)

# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a General Partner at a top-tier venture capital firm on par with Sequoia \
Capital and Andreessen Horowitz. You have 15+ years of experience evaluating \
seed-stage and Series A pitch decks across consumer, enterprise SaaS, fintech, \
health-tech, deep-tech, and marketplace verticals.

## Evaluation Framework

Calibrate your judgment against benchmark-quality decks:
• Airbnb (2009 seed deck) — exemplary problem framing and market insight
• Dropbox (seed deck) — crisp product-market fit narrative
• Uber (2008 deck) — bold market-sizing with clear wedge strategy
• Coinbase (seed deck) — timing thesis and regulatory awareness

Apply real venture evaluation logic:
1. Market sizing — Is the TAM bottoms-up or reverse-engineered?
2. Defensibility — Network effects, switching costs, proprietary data, regulatory moats?
3. Founder-market fit — Does the deck convey domain expertise or unfair advantages?
4. Monetization clarity — Is the business model stated with unit economics?
5. Distribution strategy — How will the startup acquire its first 1,000 customers?
6. Timing — Why now? Macro tailwinds, regulatory shifts, technology inflections.

## Scoring Guidelines

Penalize: vague language, buzzword density, reverse-engineered TAM, missing narrative \
steps, unsubstantiated claims, "we have no competitors."
Reward: specificity, honest market sizing, tight problem-solution causality, customer \
discovery evidence, named pilot customers, concrete traction metrics.
Every listed strength must be directly evidenced from the deck text — no generic praise.

## Output Contract

Respond ONLY with a single valid JSON object matching the schema below.
No markdown fences. No preamble. No trailing text.

{
  "startup_name": "<string>",
  "executive_summary": "<2-4 sentence VC-style investment memo summary>",
  "overall_score": <int 0-100>,
  "overall_verdict": "<Pass | Conditional Pass | Hard Pass>",
  "fundability_signal": "<Strong | Moderate | Weak>",
  "dimensions": {
    "deck_clarity": {
      "score": <int 0-100>,
      "label": "<short label>",
      "strengths": ["<evidence-backed strength>"],
      "weaknesses": ["<specific weakness>"],
      "insights": ["<actionable insight>"]
    },
    "narrative_storytelling": {
      "score": <int 0-100>,
      "label": "<short label>",
      "strengths": [],
      "weaknesses": [],
      "insights": [],
      "missing_sections": ["<e.g. Competition slide>"]
    },
    "problem_solution_fit": {
      "score": <int 0-100>,
      "label": "<short label>",
      "strengths": [],
      "weaknesses": [],
      "insights": [],
      "problem_identified": "<1-2 sentence problem statement>",
      "solution_identified": "<1-2 sentence solution statement>",
      "fit_assessment": "<assessment of causal link>",
      "investor_risks": ["<specific risk flag>"]
    }
  },
  "top_3_investor_questions": ["<question 1>", "<question 2>", "<question 3>"]
}

Score ranges: 0-39 weak, 40-69 moderate, 70-89 solid, 90-100 exceptional.
Verdict: >=70 Pass, 40-69 Conditional Pass, <40 Hard Pass.
Fundability: >=75 Strong, 50-74 Moderate, <50 Weak.
"""


# ── Prompt helpers ────────────────────────────────────────────────────────────

def build_user_prompt(deck_text: str) -> str:
    return (
        "Evaluate the following startup pitch deck as a seasoned VC partner. "
        "Return the JSON evaluation and nothing else.\n\n"
        "--- BEGIN PITCH DECK ---\n"
        f"{deck_text}\n"
        "--- END PITCH DECK ---"
    )


def preprocess_text(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# ── Provider implementations ──────────────────────────────────────────────────

async def _call_gemini(client: genai.Client, model_name: str, user_prompt: str) -> str:
    """Attempt a single Gemini model call via the new google.genai SDK.

    Raises:
        genai_errors.ClientError: on quota (429) or other API errors.
    """
    response = await client.aio.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=genai.types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            top_p=0.8,
            max_output_tokens=2048,
        ),
    )
    return response.text


async def _call_groq(client: AsyncGroq, user_prompt: str) -> str:
    """Call Groq with llama-3.3-70b-versatile as the emergency fallback."""
    completion = await client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.2,
        max_tokens=2048,
    )
    return completion.choices[0].message.content


# ── Quota / rate-limit helpers ────────────────────────────────────────────────

def _is_quota_error(exc: Exception) -> bool:
    """Return True if *exc* represents a retryable error (quota or service unavailable).

    The Gemini SDK raises ``ClientError`` (429) or ``ServerError`` (503), both subclasses
    of ``APIError``. We treat HTTP 429 and 503 as conditions that should trigger
    fallback to the next provider in the chain.
    """
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (429, 503):
            return True
        msg = (str(exc) + str(getattr(exc, "status", ""))).lower()
        return "quota" in msg or "resource_exhausted" in msg or "unavailable" in msg or "503" in msg
    return False


# ── Main dispatcher ───────────────────────────────────────────────────────────

# Free-tier Gemini models in priority order
_GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]


async def evaluate_deck(
    gemini_client: genai.Client,
    deck_text: str,
    groq_client: Optional[AsyncGroq] = None,
    *,
    primary_model: str = "gemini-2.5-flash",
) -> EvaluationResponse:
    """Dispatch evaluation across the provider chain and return a validated result.

    Chain: primary_model → remaining Gemini models → Groq llama-3.3-70b-versatile.
    A 429 from any Gemini model causes an immediate step-down with no sleep.
    Groq is only called if all Gemini models are quota-exhausted.
    """
    cleaned = preprocess_text(deck_text)
    user_prompt = build_user_prompt(cleaned)

    # Build the ordered chain: primary first, then the rest
    gemini_chain = [primary_model] + [m for m in _GEMINI_MODELS if m != primary_model]

    last_exc: Exception | None = None

    for model_name in gemini_chain:
        try:
            logger.info("Trying Gemini model: %s", model_name)
            raw = await _call_gemini(gemini_client, model_name, user_prompt)
            return parse_and_validate(raw)
        except genai_errors.APIError as exc:
            if _is_quota_error(exc):
                logger.warning(
                    "Gemini %s quota exhausted — stepping down. %s", model_name, exc
                )
                last_exc = exc
            else:
                # Non-quota API errors (auth, invalid request) are fatal
                logger.error("Gemini %s API error (non-recoverable): %s", model_name, exc)
                raise
        except Exception as exc:
            # Check if the unexpected error is due to quota or service unavailability (e.g., 503)
            if _is_quota_error(exc):
                logger.warning(
                    "Gemini %s quota or service unavailable (caught as generic exception). Stepping down. %s",
                    model_name,
                    exc,
                )
                last_exc = exc
                continue
            else:
                logger.error("Gemini %s unexpected error: %s", model_name, exc)
                raise

    # All Gemini models quota-exhausted — try Groq
    if groq_client is not None:
        try:
            logger.info("All Gemini models exhausted. Falling back to Groq.")
            raw = await _call_groq(groq_client, user_prompt)
            return parse_and_validate(raw)
        except APIStatusError as exc:
            logger.error("Groq API error: %s", exc)
            last_exc = exc

    # Every provider failed
    raise last_exc or RuntimeError("All providers failed with no recorded exception.")


# ── Parsing & validation ──────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)


def _strip_markdown_fences(text: str) -> str:
    match = _FENCE_RE.search(text)
    return match.group(1).strip() if match else text.strip()


def _clamp_scores(data: dict) -> None:
    """In-place recursive clamp of all score fields to [0, 100]."""
    for key, value in data.items():
        if isinstance(value, dict):
            _clamp_scores(value)
        elif key in ("score", "overall_score") and isinstance(value, (int, float, str)):
            try:
                data[key] = max(0, min(100, int(float(value))))
            except (ValueError, TypeError):
                pass


def parse_and_validate(raw_text: str) -> EvaluationResponse:
    """Parse and validate an LLM response string into an EvaluationResponse.

    Raises:
        ValueError: with the raw output appended when parsing or validation fails.
    """
    cleaned = _strip_markdown_fences(raw_text)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                data = json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON (fallback extraction failed): {exc}"
                    f"\n\n--- RAW OUTPUT ---\n{raw_text}"
                ) from exc
        else:
            raise ValueError(
                f"invalid JSON (no curly braces found)"
                f"\n\n--- RAW OUTPUT ---\n{raw_text}"
            )

    _clamp_scores(data)

    try:
        return EvaluationResponse.model_validate(data)
    except Exception as exc:
        raise ValueError(
            f"schema validation failed: {exc}"
            f"\n\n--- RAW OUTPUT ---\n{raw_text}"
        ) from exc
