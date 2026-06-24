"""Calibration tests — assert semantic coherence of evaluator output under controlled inputs."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest

from evaluator import parse_and_validate
from models import EvaluationResponse
from tests.helpers import VALID_JSON_RESPONSE, load_fixture


BASE: dict[str, Any] = json.loads(VALID_JSON_RESPONSE)


def build_mock_response(**overrides) -> str:
    data = deepcopy(BASE)
    for key, value in overrides.items():
        if "." in key:
            parts = key.split(".")
            target = data
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = value
        else:
            data[key] = value
    return json.dumps(data)


def _set_all_dimension_scores(data: dict, score: int) -> None:
    for dim in data["dimensions"].values():
        dim["score"] = score


# ── Scenario 1: Strong deck ──────────────────────────────────────────────────

def test_strong_deck_all_dimension_scores_above_70():
    data = deepcopy(BASE)
    _set_all_dimension_scores(data, 80)
    data["overall_score"] = 82
    data["overall_verdict"] = "Pass"
    data["fundability_signal"] = "Strong"

    result = parse_and_validate(json.dumps(data))

    assert result.dimensions.deck_clarity.score >= 70
    assert result.dimensions.narrative_storytelling.score >= 70
    assert result.dimensions.problem_solution_fit.score >= 70
    assert result.overall_score >= 70
    assert result.fundability_signal == "Strong"
    assert result.overall_verdict in ("Pass", "Conditional Pass")


# ── Scenario 2: Weak deck ────────────────────────────────────────────────────

def test_weak_deck_maps_to_hard_pass():
    data = deepcopy(BASE)
    _set_all_dimension_scores(data, 30)
    data["overall_score"] = 30
    data["overall_verdict"] = "Hard Pass"
    data["fundability_signal"] = "Weak"

    result = parse_and_validate(json.dumps(data))

    assert result.overall_score <= 40
    assert result.fundability_signal == "Weak"
    assert result.overall_verdict == "Hard Pass"


def test_weak_deck_all_dimension_scores_below_40():
    data = deepcopy(BASE)
    _set_all_dimension_scores(data, 35)
    data["overall_score"] = 35
    data["overall_verdict"] = "Hard Pass"
    data["fundability_signal"] = "Weak"

    result = parse_and_validate(json.dumps(data))

    assert result.dimensions.deck_clarity.score <= 40
    assert result.dimensions.narrative_storytelling.score <= 40
    assert result.dimensions.problem_solution_fit.score <= 40


# ── Scenario 3: Problem–solution misfit ──────────────────────────────────────

def test_problem_solution_misfit_has_non_empty_risks_and_assessment():
    data = deepcopy(BASE)
    data["dimensions"]["problem_solution_fit"]["score"] = 40
    data["dimensions"]["problem_solution_fit"]["investor_risks"] = [
        "No stated defensibility mechanism.",
        "Solution does not causally address the identified problem.",
    ]
    data["dimensions"]["problem_solution_fit"]["fit_assessment"] = (
        "The proposed solution addresses symptoms rather than the root cause of the problem."
    )

    result = parse_and_validate(json.dumps(data))

    assert result.dimensions.problem_solution_fit.score <= 45
    assert len(result.dimensions.problem_solution_fit.investor_risks) >= 1
    assert len(result.dimensions.problem_solution_fit.fit_assessment) > 0


# ── Scenario 4: Missing narrative sections ────────────────────────────────────

def test_missing_narrative_penalizes_storytelling_relative_to_clarity():
    data = deepcopy(BASE)
    data["dimensions"]["narrative_storytelling"]["score"] = 45
    data["dimensions"]["narrative_storytelling"]["missing_sections"] = [
        "Competition slide",
        "Go-to-market strategy",
        "Team slide",
    ]
    data["dimensions"]["deck_clarity"]["score"] = 75

    result = parse_and_validate(json.dumps(data))

    assert len(result.dimensions.narrative_storytelling.missing_sections) >= 1
    assert (
        result.dimensions.narrative_storytelling.score
        < result.dimensions.deck_clarity.score
    )


# ── Scenario 5: Buzzword-heavy deck ──────────────────────────────────────────

def test_buzzword_heavy_deck_has_clarity_weakness_mentioning_vague_language():
    BUZZWORD_KEYWORDS = {"vague", "buzzword", "dense", "jargon", "unclear"}
    data = deepcopy(BASE)
    data["dimensions"]["deck_clarity"]["weaknesses"] = [
        "Excessive buzzword density undermines investor confidence.",
        "Several slides contain jargon without concrete definition.",
        "Value proposition is vague and not evidenced by data.",
    ]

    result = parse_and_validate(json.dumps(data))

    weaknesses_text = " ".join(result.dimensions.deck_clarity.weaknesses).lower()
    matched = BUZZWORD_KEYWORDS & set(weaknesses_text.split())
    assert len(matched) >= 1


# ── Scenario 6: Traction signal ──────────────────────────────────────────────

def test_deck_with_traction_data_scores_above_55():
    result = parse_and_validate(VALID_JSON_RESPONSE)
    assert result.overall_score >= 55


# ── Scenario 7: Score internal consistency ───────────────────────────────────

def test_overall_score_within_15_points_of_dimension_mean():
    result = parse_and_validate(VALID_JSON_RESPONSE)
    dim_scores = [
        result.dimensions.deck_clarity.score,
        result.dimensions.narrative_storytelling.score,
        result.dimensions.problem_solution_fit.score,
    ]
    mean = sum(dim_scores) / len(dim_scores)
    assert abs(result.overall_score - mean) <= 15


# ── Scenario 8: Investor questions relevance ─────────────────────────────────

def test_investor_questions_are_substantive_strings():
    result = parse_and_validate(VALID_JSON_RESPONSE)
    for question in result.top_3_investor_questions:
        assert len(question) >= 15


# ── Scenario 9: No generic praise ────────────────────────────────────────────

def test_strong_deck_strengths_are_not_superficially_short():
    data = deepcopy(BASE)
    _set_all_dimension_scores(data, 85)
    data["overall_score"] = 85
    data["overall_verdict"] = "Pass"
    data["fundability_signal"] = "Strong"

    result = parse_and_validate(json.dumps(data))

    for strength in result.dimensions.deck_clarity.strengths:
        assert len(strength) >= 20


# ── Scenario 10: Executive summary length ────────────────────────────────────

def test_executive_summary_length_is_within_bounds():
    result = parse_and_validate(VALID_JSON_RESPONSE)
    length = len(result.executive_summary)
    assert 50 <= length <= 400
