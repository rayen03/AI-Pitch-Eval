import pytest
from pydantic import ValidationError
import copy

from models import (
    EvaluationRequest,
    EvaluationResponse,
    DimensionResult,
    ProblemSolutionResult,
    NarrativeResult
)

# Helper to construct valid mock dictionary for response
def get_valid_response_data() -> dict:
    return {
        "startup_name": "Ryvlo",
        "executive_summary": "Ryvlo is a privacy-focused all-in-one workspace for businesses, consolidating CRM, project management, invoicing, and domain tracking into a single secure client portal. The team has a strong background, and the SaaS business model is highly scalable.",
        "overall_score": 85,
        "overall_verdict": "Pass",
        "fundability_signal": "Strong",
        "dimensions": {
            "deck_clarity": {
                "score": 90,
                "label": "Clear",
                "strengths": ["Clear problem statement"],
                "weaknesses": ["Minor structure improvements"],
                "insights": ["Expand on roadmap"]
            },
            "narrative_storytelling": {
                "score": 80,
                "label": "Good Story",
                "strengths": ["Strong thesis"],
                "weaknesses": ["Lacks narrative punch"],
                "insights": ["Refine competitive landscape slide"],
                "missing_sections": ["Competitive Matrix"]
            },
            "problem_solution_fit": {
                "score": 85,
                "label": "Strong Fit",
                "strengths": ["Addressed sprawl"],
                "weaknesses": ["Needs validation data"],
                "insights": ["Conduct user surveys"],
                "problem_identified": "Tool sprawl.",
                "solution_identified": "All-in-one platform.",
                "fit_assessment": "Excellent alignment.",
                "investor_risks": ["Notion competition"]
            }
        },
        "top_3_investor_questions": [
            "What is the CAC payback period?",
            "How secure is the credential vault?",
            "What is the hiring roadmap?"
        ]
    }

def test_evaluation_request_accepts_exactly_min_boundary():
    # Exactly 100 characters
    deck_text = "A" * 100
    req = EvaluationRequest(deck_text=deck_text)
    assert req.deck_text == deck_text

def test_evaluation_request_rejects_below_min_boundary():
    # 99 characters
    deck_text = "A" * 99
    with pytest.raises(ValidationError) as exc_info:
        EvaluationRequest(deck_text=deck_text)
    assert "string_too_short" in str(exc_info.value) or "min_length" in str(exc_info.value)

def test_evaluation_request_rejects_above_max_boundary():
    # 15001 characters
    deck_text = "A" * 15001
    with pytest.raises(ValidationError) as exc_info:
        EvaluationRequest(deck_text=deck_text)
    assert "string_too_long" in str(exc_info.value) or "max_length" in str(exc_info.value)

def test_evaluation_request_rejects_missing_deck_text():
    with pytest.raises(ValidationError) as exc_info:
        EvaluationRequest()  # missing field
    assert "Field required" in str(exc_info.value)

def test_evaluation_response_rejects_overall_score_outside_range():
    data = get_valid_response_data()
    
    # Below 0
    data["overall_score"] = -1
    with pytest.raises(ValidationError) as exc_info:
        EvaluationResponse.model_validate(data)
    assert "greater_than_equal" in str(exc_info.value) or "ge" in str(exc_info.value)
    
    # Above 100
    data = get_valid_response_data()
    data["overall_score"] = 101
    with pytest.raises(ValidationError) as exc_info:
        EvaluationResponse.model_validate(data)
    assert "less_than_equal" in str(exc_info.value) or "le" in str(exc_info.value)

def test_evaluation_response_rejects_invalid_overall_verdict():
    data = get_valid_response_data()
    data["overall_verdict"] = "Invalid Verdict"
    with pytest.raises(ValidationError) as exc_info:
        EvaluationResponse.model_validate(data)
    assert "Input should be" in str(exc_info.value) or "literal" in str(exc_info.value)

def test_evaluation_response_rejects_invalid_fundability_signal():
    data = get_valid_response_data()
    data["fundability_signal"] = "Invalid Signal"
    with pytest.raises(ValidationError) as exc_info:
        EvaluationResponse.model_validate(data)
    assert "Input should be" in str(exc_info.value) or "literal" in str(exc_info.value)

def test_evaluation_response_requires_top_3_investor_questions_non_empty():
    data = get_valid_response_data()
    data["top_3_investor_questions"] = []
    with pytest.raises(ValidationError) as exc_info:
        EvaluationResponse.model_validate(data)
    assert "too_short" in str(exc_info.value) or "min_length" in str(exc_info.value)

def test_dimension_result_rejects_score_outside_range():
    valid_dim = {
        "score": 105,  # Invalid: > 100
        "label": "Highly Validated",
        "strengths": ["Direct addressing of SMB tool sprawl."],
        "weaknesses": ["Needs more quantitative validation of customer pain points."],
        "insights": ["Include early pilot feedback metrics."]
    }
    with pytest.raises(ValidationError) as exc_info:
        DimensionResult.model_validate(valid_dim)
    assert "less_than_equal" in str(exc_info.value) or "le" in str(exc_info.value)

    valid_dim["score"] = -10  # Invalid: < 0
    with pytest.raises(ValidationError) as exc_info:
        DimensionResult.model_validate(valid_dim)
    assert "greater_than_equal" in str(exc_info.value) or "ge" in str(exc_info.value)

def test_problem_solution_result_requires_investor_risks():
    data = {
        "score": 85,
        "label": "Strong Fit",
        "strengths": ["Addressed sprawl"],
        "weaknesses": ["Needs validation data"],
        "insights": ["Conduct user surveys"],
        "problem_identified": "Tool sprawl.",
        "solution_identified": "All-in-one platform.",
        "fit_assessment": "Excellent alignment."
        # "investor_risks" is missing
    }
    with pytest.raises(ValidationError) as exc_info:
        ProblemSolutionResult.model_validate(data)
    assert "Field required" in str(exc_info.value) or "missing" in str(exc_info.value)

def test_narrative_result_requires_missing_sections():
    data = {
        "score": 80,
        "label": "Good Story",
        "strengths": ["Strong thesis"],
        "weaknesses": ["Lacks narrative punch"],
        "insights": ["Refine competitive landscape slide"]
        # "missing_sections" is missing
    }
    with pytest.raises(ValidationError) as exc_info:
        NarrativeResult.model_validate(data)
    assert "Field required" in str(exc_info.value) or "missing" in str(exc_info.value)
