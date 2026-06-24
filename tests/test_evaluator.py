"""Unit tests for evaluator.py — parsing, validation, and Gemini invocation logic."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.api_core import exceptions as google_exceptions

from evaluator import build_user_prompt, parse_and_validate, evaluate_deck, SYSTEM_PROMPT
from models import EvaluationResponse
from tests.helpers import VALID_JSON_RESPONSE, load_fixture


# ── build_user_prompt ────────────────────────────────────────────────────────

def test_build_user_prompt_contains_deck_text():
    deck_text = "This is a test pitch deck with enough content to verify inclusion."
    prompt = build_user_prompt(deck_text)
    assert deck_text in prompt


def test_build_user_prompt_contains_delimiters():
    prompt = build_user_prompt("some deck text")
    assert "BEGIN PITCH DECK" in prompt
    assert "END PITCH DECK" in prompt


# ── parse_and_validate ───────────────────────────────────────────────────────

def test_parse_and_validate_succeeds_on_valid_json():
    result = parse_and_validate(VALID_JSON_RESPONSE)
    assert isinstance(result, EvaluationResponse)
    assert result.startup_name == "Ryvlo"


def test_parse_and_validate_strips_json_fenced_response():
    fenced = f"```json\n{VALID_JSON_RESPONSE}\n```"
    result = parse_and_validate(fenced)
    assert isinstance(result, EvaluationResponse)


def test_parse_and_validate_strips_bare_fenced_response():
    fenced = f"```\n{VALID_JSON_RESPONSE}\n```"
    result = parse_and_validate(fenced)
    assert isinstance(result, EvaluationResponse)


def test_parse_and_validate_raises_on_prose_input():
    prose = load_fixture("raw_text_response.txt")
    with pytest.raises(ValueError) as exc_info:
        parse_and_validate(prose)
    assert "invalid JSON" in str(exc_info.value) or "no curly braces" in str(exc_info.value)


def test_parse_and_validate_raises_on_schema_mismatch():
    malformed = load_fixture("malformed_gemini.json")
    with pytest.raises(ValueError) as exc_info:
        parse_and_validate(malformed)
    assert "schema validation" in str(exc_info.value) or "RAW OUTPUT" in str(exc_info.value)


def test_parse_and_validate_clamps_overall_score_above_100():
    data = json.loads(VALID_JSON_RESPONSE)
    data["overall_score"] = 105
    result = parse_and_validate(json.dumps(data))
    assert result.overall_score == 100


def test_parse_and_validate_clamps_overall_score_below_0():
    data = json.loads(VALID_JSON_RESPONSE)
    data["overall_score"] = -5
    result = parse_and_validate(json.dumps(data))
    assert result.overall_score == 0


def test_parse_and_validate_clamps_dimension_score_above_100():
    data = json.loads(VALID_JSON_RESPONSE)
    data["dimensions"]["deck_clarity"]["score"] = 150
    result = parse_and_validate(json.dumps(data))
    assert result.dimensions.deck_clarity.score == 100


def test_parse_and_validate_clamps_dimension_score_below_0():
    data = json.loads(VALID_JSON_RESPONSE)
    data["dimensions"]["narrative_storytelling"]["score"] = -20
    result = parse_and_validate(json.dumps(data))
    assert result.dimensions.narrative_storytelling.score == 0


def test_parse_and_validate_raw_output_appended_on_failure():
    prose = load_fixture("raw_text_response.txt")
    with pytest.raises(ValueError) as exc_info:
        parse_and_validate(prose)
    assert "RAW OUTPUT" in str(exc_info.value)


# ── evaluate_deck ────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_evaluate_deck_calls_gemini_exactly_once():
    mock_response = MagicMock()
    mock_response.text = VALID_JSON_RESPONSE
    mock_model = MagicMock()
    mock_model.model_name = "gemini-2.5-flash"
    mock_model.generate_content_async = AsyncMock(return_value=mock_response)

    await evaluate_deck(mock_model, "A" * 100)

    mock_model.generate_content_async.assert_called_once()


@pytest.mark.asyncio
async def test_evaluate_deck_returns_evaluation_response():
    mock_response = MagicMock()
    mock_response.text = VALID_JSON_RESPONSE
    mock_model = MagicMock()
    mock_model.model_name = "gemini-2.5-flash"
    mock_model.generate_content_async = AsyncMock(return_value=mock_response)

    result = await evaluate_deck(mock_model, "A" * 100)

    assert isinstance(result, EvaluationResponse)


@pytest.mark.asyncio
async def test_evaluate_deck_raises_value_error_on_malformed_response():
    mock_response = MagicMock()
    mock_response.text = load_fixture("malformed_gemini.json")
    mock_model = MagicMock()
    mock_model.model_name = "gemini-2.5-flash"
    mock_model.generate_content_async = AsyncMock(return_value=mock_response)

    with pytest.raises(ValueError):
        await evaluate_deck(mock_model, "A" * 100)


@pytest.mark.asyncio
async def test_evaluate_deck_propagates_google_api_error():
    mock_model = MagicMock()
    mock_model.model_name = "gemini-2.5-flash"
    # No fallback models will succeed either — patch the constructor
    mock_model.generate_content_async = AsyncMock(
        side_effect=google_exceptions.GoogleAPIError("quota exceeded")
    )
    with patch(
        "evaluator.genai.GenerativeModel",
        side_effect=google_exceptions.GoogleAPIError("quota exceeded"),
    ):
        with pytest.raises(google_exceptions.GoogleAPIError):
            await evaluate_deck(mock_model, "A" * 100)
