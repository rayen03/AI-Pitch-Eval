"""PitchLens — Prompt engineering, provider dispatch, parsing & validation.

Provider chain (in order):
  1. Gemini 2.5 Flash  (primary — free tier, 10 RPM)
  2. Gemini 2.0 Flash  (secondary — free tier, 15 RPM)
  3. Groq / llama-3.3-70b-versatile  (tertiary — generous free tier, no RPM wall)

Design notes:
- Groq is instantiated lazily inside _call_groq using an async context manager.
  Instantiating AsyncGroq at module/startup time triggers an eager DNS probe which
  raises [Errno 11002] getaddrinfo failed if the network is momentarily unavailable.
- A 429 / ResourceExhausted from Gemini causes immediate step-down to the next
  provider with no sleep — the user is never blocked by retry-after delays.
- Non-quota Gemini errors (auth, invalid request) are fatal and bypass the chain.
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

_MAX_OUTPUT_TOKENS = 8192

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
    """Single Gemini model call via the google.genai SDK.

    Returns the raw text string. Raises genai_errors.APIError on quota or API failure.
    Raises ValueError if the model returns an empty or blocked response.
    """
    response = await client.aio.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=genai.types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.2,
            top_p=0.8,
            max_output_tokens=_MAX_OUTPUT_TOKENS,
        ),
    )

    # response.text can be None when the response is safety-filtered or the
    # candidate list is empty — treat this as a provider-level failure so the
    # chain steps down to the next model rather than crashing with an AttributeError.
    text = response.text
    if not text or not text.strip():
        raise ValueError(
            f"empty LLM response from {model_name} "
            "(response may have been safety-filtered or candidates list was empty)"
        )

    return text


async def _call_groq(api_key: str, user_prompt: str) -> str:
    """Call Groq with llama-3.3-70b-versatile.

    Creates a short-lived AsyncGroq client inside an async context manager to
    avoid the eager DNS probe that AsyncGroq triggers on instantiation — which
    causes [Errno 11002] getaddrinfo failed when called at module load time.
    """
    async with AsyncGroq(api_key=api_key) as client:
        completion = await client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
            max_tokens=_MAX_OUTPUT_TOKENS,
        )
    return completion.choices[0].message.content


# ── Quota / error classification ──────────────────────────────────────────────

def _is_quota_error(exc: Exception) -> bool:
    """Return True for retryable provider errors (429, 503, ResourceExhausted)."""
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if code in (429, 503):
            return True
        msg = (str(exc) + str(getattr(exc, "status", ""))).lower()
        return any(k in msg for k in ("quota", "resource_exhausted", "unavailable"))
    return False


def _is_parse_failure(exc: ValueError) -> bool:
    """Return True if a ValueError indicates a recoverable LLM output issue."""
    msg = str(exc).lower()
    return any(k in msg for k in ("truncated json", "invalid json", "empty llm"))


# ── Main dispatcher ───────────────────────────────────────────────────────────

_GEMINI_MODELS = ["gemini-2.5-flash", "gemini-2.0-flash"]


async def evaluate_deck(
    gemini_client: genai.Client,
    deck_text: str,
    groq_api_key: Optional[str] = None,
    *,
    primary_model: str = "gemini-2.5-flash",
) -> EvaluationResponse:
    """Dispatch evaluation across the provider chain and return a validated result.

    Chain: primary_model → remaining Gemini models → Groq llama-3.3-70b-versatile.
    Step-down triggers: 429, 503, or unparseable output from Gemini.
    Fatal (no step-down): non-quota Gemini API errors (auth failure, bad request).
    """
    cleaned = preprocess_text(deck_text)
    user_prompt = build_user_prompt(cleaned)

    gemini_chain = [primary_model] + [m for m in _GEMINI_MODELS if m != primary_model]
    last_exc: Exception | None = None

    for model_name in gemini_chain:
        try:
            logger.info("Trying Gemini model: %s", model_name)
            raw = await _call_gemini(gemini_client, model_name, user_prompt)
            return parse_and_validate(raw)
        except genai_errors.APIError as exc:
            if _is_quota_error(exc):
                logger.warning("Gemini %s quota exhausted — stepping down.", model_name)
                last_exc = exc
            else:
                logger.error("Gemini %s fatal API error: %s", model_name, exc)
                raise
        except ValueError as exc:
            if _is_parse_failure(exc):
                logger.warning("Gemini %s unparseable output — stepping down. %s", model_name, exc)
                last_exc = exc
            else:
                raise

    # All Gemini models exhausted — try Groq
    if groq_api_key:
        try:
            logger.info("All Gemini models exhausted. Falling back to Groq.")
            raw = await _call_groq(groq_api_key, user_prompt)
            return parse_and_validate(raw)
        except APIStatusError as exc:
            logger.error("Groq API error: %s", exc)
            last_exc = exc
        except OSError as exc:
            # Catches [Errno 11002] getaddrinfo failed and similar network errors
            logger.error("Groq network error: %s", exc)
            last_exc = exc

    raise last_exc or RuntimeError("All providers failed with no recorded exception.")


# ── Parsing & validation ──────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)


def _strip_markdown_fences(text: str) -> str:
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    stripped = text.strip()
    # Handle unclosed opening fence (truncated output)
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*\n?", "", stripped, count=1)
    return stripped.strip()


def _clamp_scores(data: dict) -> None:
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
        ValueError: with the raw output appended when parsing or schema validation fails.
    """
    if not raw_text or not raw_text.strip():
        raise ValueError("empty LLM response\n\n--- RAW OUTPUT ---\n(empty)")

    cleaned = _strip_markdown_fences(raw_text)
    open_idx = cleaned.find("{")
    close_idx = cleaned.rfind("}")

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        if open_idx != -1 and close_idx > open_idx:
            try:
                data = json.loads(cleaned[open_idx:close_idx + 1])
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON (brace-extraction failed): {exc}"
                    f"\n\n--- RAW OUTPUT ---\n{raw_text}"
                ) from exc
        elif open_idx != -1 and close_idx == -1:
            raise ValueError(
                "truncated JSON response (hit token limit before closing brace)"
                f"\n\n--- RAW OUTPUT ---\n{raw_text}"
            )
        else:
            raise ValueError(
                "invalid JSON (no JSON object found in response)"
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
