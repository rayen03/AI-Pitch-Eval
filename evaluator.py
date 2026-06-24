"""PitchLens — Prompt engineering, Gemini invocation, response parsing & validation."""

from __future__ import annotations

import json
import re

# pyrefly: ignore [missing-import]
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

from models import EvaluationResponse

# ── System prompt ────────────────────────────────────────────────────────────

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
1. **Market sizing** — Is the TAM bottoms-up or reverse-engineered? Penalize \
   top-down TAM with no serviceable market drill-down.
2. **Defensibility** — Network effects, switching costs, proprietary data, \
   regulatory moats? Flag absence explicitly.
3. **Founder-market fit** — Does the deck convey domain expertise or relevant \
   unfair advantages?
4. **Monetization clarity** — Is the business model stated with unit economics \
   or at least a pricing hypothesis?
5. **Distribution strategy** — How will the startup acquire its first 1,000 \
   customers? Penalize "build it and they will come."
6. **Timing** — Why now? Macro tailwinds, regulatory shifts, technology inflections.

## Scoring Guidelines

• **Penalize**: vague language, excessive buzzword density, reverse-engineered \
  TAM, missing narrative steps, unsubstantiated claims, "we have no competitors."
• **Reward**: specificity, honest market sizing, tight problem→solution causality, \
  customer discovery evidence, named pilot customers, concrete traction metrics.
• Every listed **strength** must be directly evidenced from the deck text — \
  **no generic praise**.
• Flag investment-grade red flags as `investor_risks` (examples: \
  "No stated defensibility mechanism", "TAM appears reverse-engineered from \
  desired valuation", "No distribution strategy articulated").

## Output Contract

Respond ONLY with a single valid JSON object matching the schema below. \
No markdown fences. No preamble. No trailing text. No commentary outside the JSON.

{
  "startup_name": "<string — extracted or inferred from deck>",
  "executive_summary": "<string — 2-4 sentence VC-style investment memo summary>",
  "overall_score": <int 0-100>,
  "overall_verdict": "<'Pass' | 'Conditional Pass' | 'Hard Pass'>",
  "fundability_signal": "<'Strong' | 'Moderate' | 'Weak'>",
  "dimensions": {
    "deck_clarity": {
      "score": <int 0-100>,
      "label": "<short label>",
      "strengths": ["<evidence-backed strength>", ...],
      "weaknesses": ["<specific weakness>", ...],
      "insights": ["<actionable insight>", ...]
    },
    "narrative_storytelling": {
      "score": <int 0-100>,
      "label": "<short label>",
      "strengths": [...],
      "weaknesses": [...],
      "insights": [...],
      "missing_sections": ["<e.g. 'Competition slide', 'Go-to-market strategy'>", ...]
    },
    "problem_solution_fit": {
      "score": <int 0-100>,
      "label": "<short label>",
      "strengths": [...],
      "weaknesses": [...],
      "insights": [...],
      "problem_identified": "<1-2 sentence problem statement as understood>",
      "solution_identified": "<1-2 sentence solution statement as understood>",
      "fit_assessment": "<assessment of causal link between problem and solution>",
      "investor_risks": ["<specific risk flag>", ...]
    }
  },
  "top_3_investor_questions": [
    "<pointed question a partner would ask in a Monday meeting>",
    "<second question>",
    "<third question>"
  ]
}

Score ranges:
• 0-39  → weak / significant gaps
• 40-69 → moderate / needs improvement
• 70-89 → solid / investable with caveats
• 90-100 → exceptional / benchmark-grade

Overall verdict mapping:
• overall_score >= 70 → "Pass"
• 40 <= overall_score < 70 → "Conditional Pass"
• overall_score < 40 → "Hard Pass"

Fundability signal mapping:
• overall_score >= 75 → "Strong"
• 50 <= overall_score < 75 → "Moderate"
• overall_score < 50 → "Weak"
"""


# ── Gemini interaction ───────────────────────────────────────────────────────

def build_user_prompt(deck_text: str) -> str:
    """Wrap the raw deck text in an evaluation request for the model."""
    return (
        "Evaluate the following startup pitch deck text as a seasoned VC partner. "
        "Apply your full evaluation framework and return the JSON evaluation.\n\n"
        "--- BEGIN PITCH DECK ---\n"
        f"{deck_text}\n"
        "--- END PITCH DECK ---"
    )


def preprocess_text(text: str) -> str:
    """Preprocess text to reduce token footprint while preserving meaning."""
    # Replace multiple consecutive spaces with a single space
    text = re.sub(r"[ \t]+", " ", text)
    # Replace three or more consecutive newlines with two newlines (paragraphs)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


async def evaluate_deck(model: genai.GenerativeModel, deck_text: str) -> EvaluationResponse:
    """Send the deck to Gemini for evaluation and return a validated response."""
    cleaned_text = preprocess_text(deck_text)
    user_prompt = build_user_prompt(cleaned_text)

    fallback_models = ["gemini-2.5-flash", "gemini-3.5-flash"]
    
    # Normalize model names to avoid "models/" prefix discrepancy
    primary_name = model.model_name.replace("models/", "")
    models_to_try = [primary_name] + [m for m in fallback_models if m != primary_name]
    
    # Get generation config if present, otherwise default
    gen_config = getattr(model, "_generation_config", None) or genai.GenerationConfig(
        temperature=0.2,
        top_p=0.8,
    )
    
    last_exc = None

    for model_name in models_to_try:
        try:
            # If it's the primary model, use it directly. Otherwise, instantiate fallback.
            if model_name == primary_name:
                current_model = model
            else:
                current_model = genai.GenerativeModel(
                    model_name=model_name,
                    system_instruction=SYSTEM_PROMPT,
                    generation_config=gen_config,
                )
            
            response = await current_model.generate_content_async(user_prompt)
            raw_text: str = response.text
            return parse_and_validate(raw_text)
        except (google_exceptions.ResourceExhausted, google_exceptions.GoogleAPIError) as exc:
            print(f"Model {model_name} failed: {exc}. Trying fallback model if available...")
            last_exc = exc

    # If all models failed, raise the final exception
    if last_exc:
        raise last_exc
    raise ValueError("Evaluation failed: No model succeeded.")


# ── Parsing & validation ────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*\n?(.*?)\n?\s*```", re.DOTALL)


def _strip_markdown_fences(text: str) -> str:
    """Remove accidental ```json ... ``` wrappers from the LLM output."""
    match = _FENCE_RE.search(text)
    if match:
        return match.group(1).strip()
    return text.strip()


def _clamp_scores(data: dict) -> dict:
    """Recursively clamp any key ending in 'score' to [0, 100]."""
    for key, value in data.items():
        if isinstance(value, dict):
            _clamp_scores(value)
        elif key == "score" or key == "overall_score":
            if isinstance(value, (int, float)):
                data[key] = max(0, min(100, int(value)))
            elif isinstance(value, str):
                try:
                    num_val = float(value)
                    data[key] = max(0, min(100, int(num_val)))
                except ValueError:
                    pass
    return data


def parse_and_validate(raw_text: str) -> EvaluationResponse:
    """Parse Gemini output into a validated EvaluationResponse.

    Raises:
        ValueError: If the output cannot be parsed or validated, with the raw
            Gemini output appended for debugging.
    """
    cleaned = _strip_markdown_fences(raw_text)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        # Fallback: try to extract JSON from text by finding the outer-most { ... }
        start_idx = cleaned.find("{")
        end_idx = cleaned.rfind("}")
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            try:
                data = json.loads(cleaned[start_idx:end_idx + 1])
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Gemini returned invalid JSON (fallback parsing failed): {exc}\n\n--- RAW OUTPUT ---\n{raw_text}"
                ) from exc
        else:
            raise ValueError(
                f"Gemini returned invalid JSON (no curly braces found): \n\n--- RAW OUTPUT ---\n{raw_text}"
            )

    _clamp_scores(data)

    # Clamp nested dimension scores
    dims = data.get("dimensions", {})
    for dim_value in dims.values():
        if isinstance(dim_value, dict):
            _clamp_scores(dim_value)

    try:
        return EvaluationResponse.model_validate(data)
    except Exception as exc:
        raise ValueError(
            f"Gemini output failed schema validation: {exc}\n\n--- RAW OUTPUT ---\n{raw_text}"
        ) from exc
