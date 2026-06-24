"""PitchLens — Pydantic request/response models for the evaluation pipeline."""

from typing import Literal

from pydantic import BaseModel, Field

DECK_TEXT_MAX_LENGTH = 15000


# ── Request ──────────────────────────────────────────────────────────────────

class EvaluationRequest(BaseModel):
    deck_text: str = Field(
        ...,
        min_length=100,
        max_length=DECK_TEXT_MAX_LENGTH,
        description="Full text content of the pitch deck to evaluate.",
    )


class ExtractTextResponse(BaseModel):
    filename: str
    char_count: int = Field(..., ge=100)
    deck_text: str = Field(..., min_length=100, max_length=DECK_TEXT_MAX_LENGTH)
    truncated: bool = False


# ── Dimension sub-models ────────────────────────────────────────────────────

class DimensionResult(BaseModel):
    score: int = Field(..., ge=0, le=100)
    label: str
    strengths: list[str]
    weaknesses: list[str]
    insights: list[str]


class ProblemSolutionResult(DimensionResult):
    problem_identified: str
    solution_identified: str
    fit_assessment: str
    investor_risks: list[str]


class NarrativeResult(DimensionResult):
    missing_sections: list[str]


class EvaluationDimensions(BaseModel):
    deck_clarity: DimensionResult
    narrative_storytelling: NarrativeResult
    problem_solution_fit: ProblemSolutionResult


# ── Top-level response ──────────────────────────────────────────────────────

class EvaluationResponse(BaseModel):
    startup_name: str
    executive_summary: str
    overall_score: int = Field(..., ge=0, le=100)
    overall_verdict: Literal["Pass", "Conditional Pass", "Hard Pass"]
    fundability_signal: Literal["Strong", "Moderate", "Weak"]
    dimensions: EvaluationDimensions
    top_3_investor_questions: list[str] = Field(..., min_length=1)
