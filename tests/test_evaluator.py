"""Unit tests for evaluator.py — parsing, validation, and dispatch logic."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from google.genai import errors as genai_errors

from evaluator import build_user_prompt, parse_and_validate, evaluate_deck, SYSTEM_PROMPT
from models import EvaluationResponse
from tests.helpers import VALID_JSON_RESPONSE, load_fixture


# ── Helpers ───────────────────────────────────────────────────────────────────

def _make_quota_error() -> genai_errors.ClientError:
    return genai_errors.ClientError(
        429, {"error": {"message": "quota exceeded", "status": "RESOURCE_EXHAUSTED"}}
    )


def _make_server_unavailable_error() -> genai_errors.ServerError:
    return genai_errors.ServerError(
        503,
        {
            "error": {
                "code": 503,
                "message": "This model is currently experiencing high demand.",
                "status": "UNAVAILABLE",
            }
        },
    )


def _make_mock_client() -> MagicMock:
    """Minimal google.genai.Client stub."""
    mock_response = MagicMock()
    mock_response.text = VALID_JSON_RESPONSE

    mock_aio_models = MagicMock()
    mock_aio_models.generate_content = AsyncMock(return_value=mock_response)

    mock_aio = MagicMock()
    mock_aio.models = mock_aio_models

    mock_client = MagicMock()
    mock_client.aio = mock_aio
    return mock_client


# ── build_user_prompt ─────────────────────────────────────────────────────────

def test_build_user_prompt_contains_deck_text():
    deck_text = "This is a test pitch deck with enough content to verify inclusion."
    prompt = build_user_prompt(deck_text)
    assert deck_text in prompt


def test_build_user_prompt_contains_delimiters():
    prompt = build_user_prompt("some deck text")
    assert "BEGIN PITCH DECK" in prompt
    assert "END PITCH DECK" in prompt


# ── parse_and_validate ────────────────────────────────────────────────────────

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
    assert "invalid JSON" in str(exc_info.value) or "no JSON object" in str(exc_info.value)


def test_parse_and_validate_raises_on_truncated_json():
    truncated = '{\n  "startup_name": "NovaPay",\n  "dimensions": {'
    with pytest.raises(ValueError) as exc_info:
        parse_and_validate(truncated)
    assert "truncated JSON" in str(exc_info.value)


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


# ── evaluate_deck ─────────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_evaluate_deck_calls_gemini_once_on_success():
    with patch("evaluator._call_gemini", new_callable=AsyncMock, return_value=VALID_JSON_RESPONSE) as mock_call:
        await evaluate_deck(_make_mock_client(), "A" * 100)
    mock_call.assert_called_once()


@pytest.mark.asyncio
async def test_evaluate_deck_returns_evaluation_response():
    with patch("evaluator._call_gemini", new_callable=AsyncMock, return_value=VALID_JSON_RESPONSE):
        result = await evaluate_deck(_make_mock_client(), "A" * 100)
    assert isinstance(result, EvaluationResponse)


@pytest.mark.asyncio
async def test_evaluate_deck_raises_value_error_on_malformed_response():
    with patch(
        "evaluator._call_gemini",
        new_callable=AsyncMock,
        return_value=load_fixture("malformed_gemini.json"),
    ), patch(
        "evaluator._call_groq",
        new_callable=AsyncMock,
        return_value=load_fixture("malformed_gemini.json"),
    ):
        with pytest.raises(ValueError):
            await evaluate_deck(_make_mock_client(), "A" * 100)


@pytest.mark.asyncio
async def test_evaluate_deck_steps_down_to_groq_on_quota():
    """A 429 from all Gemini models should trigger the Groq fallback."""
    groq_mock = AsyncMock()

    with patch("evaluator._call_gemini", new_callable=AsyncMock, side_effect=_make_quota_error()), \
         patch("evaluator._call_groq", new_callable=AsyncMock, return_value=VALID_JSON_RESPONSE) as groq_call:
        result = await evaluate_deck(_make_mock_client(), "A" * 100, groq_client=groq_mock)

    groq_call.assert_called_once()
    assert isinstance(result, EvaluationResponse)


@pytest.mark.asyncio
async def test_evaluate_deck_steps_down_on_server_unavailable():
    """A 503 ServerError from all Gemini models should trigger the Groq fallback."""
    groq_mock = AsyncMock()

    with patch(
        "evaluator._call_gemini",
        new_callable=AsyncMock,
        side_effect=_make_server_unavailable_error(),
    ), patch(
        "evaluator._call_groq",
        new_callable=AsyncMock,
        return_value=VALID_JSON_RESPONSE,
    ) as groq_call:
        result = await evaluate_deck(_make_mock_client(), "A" * 100, groq_client=groq_mock)

    groq_call.assert_called_once()
    assert isinstance(result, EvaluationResponse)


@pytest.mark.asyncio
async def test_evaluate_deck_propagates_non_quota_gemini_error():
    """A non-429 ClientError should propagate immediately without trying Groq."""
    fatal = genai_errors.ClientError(
        403, {"error": {"message": "invalid API key", "status": "UNAUTHENTICATED"}}
    )

    with patch("evaluator._call_gemini", new_callable=AsyncMock, side_effect=fatal), \
         patch("evaluator._call_groq", new_callable=AsyncMock) as groq_call:
        with pytest.raises(genai_errors.APIError):
            await evaluate_deck(_make_mock_client(), "A" * 100)

    groq_call.assert_not_called()
