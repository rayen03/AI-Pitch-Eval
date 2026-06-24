"""Integration tests for FastAPI routes in main.py."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, MagicMock, patch

from google.api_core import exceptions as google_exceptions

from main import app
from tests.helpers import VALID_JSON_RESPONSE, load_fixture

client = TestClient(app)


def _mock_model(response_text: str) -> MagicMock:
    mock_response = MagicMock()
    mock_response.text = response_text
    mock_model = MagicMock()
    mock_model.model_name = "gemini-2.5-flash"
    mock_model.generate_content_async = AsyncMock(return_value=mock_response)
    return mock_model


# ── POST /evaluate — valid input ─────────────────────────────────────────────

def test_evaluate_valid_deck_returns_200():
    with patch("main.model", _mock_model(VALID_JSON_RESPONSE)):
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.status_code == 200


def test_evaluate_valid_deck_response_matches_schema():
    with patch("main.model", _mock_model(VALID_JSON_RESPONSE)):
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    body = response.json()
    assert "startup_name" in body
    assert "overall_score" in body
    assert "dimensions" in body
    assert "top_3_investor_questions" in body


def test_evaluate_overall_score_is_int_in_range():
    with patch("main.model", _mock_model(VALID_JSON_RESPONSE)):
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    score = response.json()["overall_score"]
    assert isinstance(score, int)
    assert 0 <= score <= 100


def test_evaluate_overall_verdict_is_valid_literal():
    with patch("main.model", _mock_model(VALID_JSON_RESPONSE)):
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    verdict = response.json()["overall_verdict"]
    assert verdict in ("Pass", "Conditional Pass", "Hard Pass")


def test_evaluate_top_3_investor_questions_has_exactly_3_items():
    with patch("main.model", _mock_model(VALID_JSON_RESPONSE)):
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    questions = response.json()["top_3_investor_questions"]
    assert len(questions) == 3


def test_evaluate_response_content_type_is_json():
    with patch("main.model", _mock_model(VALID_JSON_RESPONSE)):
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert "application/json" in response.headers["content-type"]


# ── POST /evaluate — input validation ────────────────────────────────────────

def test_evaluate_deck_text_below_min_returns_422():
    response = client.post("/evaluate", json={"deck_text": "A" * 99})
    assert response.status_code == 422


def test_evaluate_deck_text_above_max_returns_422():
    response = client.post("/evaluate", json={"deck_text": "A" * 15001})
    assert response.status_code == 422


def test_evaluate_empty_body_returns_422():
    response = client.post("/evaluate", json={})
    assert response.status_code == 422


def test_evaluate_missing_deck_text_field_returns_422():
    response = client.post("/evaluate", json={"wrong_field": "value"})
    assert response.status_code == 422


# ── POST /evaluate — downstream error handling ───────────────────────────────

def test_evaluate_gemini_api_error_returns_502():
    mock_model = MagicMock()
    mock_model.model_name = "gemini-2.5-flash"
    mock_model.generate_content_async = AsyncMock(
        side_effect=google_exceptions.GoogleAPIError("service unavailable")
    )
    with patch("main.model", mock_model), \
         patch("evaluator.genai.GenerativeModel",
               side_effect=google_exceptions.GoogleAPIError("service unavailable")):
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.status_code == 502
    assert "Gemini API error" in response.json()["detail"]


def test_evaluate_parse_failure_returns_422():
    with patch("main.model", _mock_model(load_fixture("malformed_gemini.json"))):
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.status_code == 422
    assert "parsing failed" in response.json()["detail"]


# ── Other routes ─────────────────────────────────────────────────────────────

def test_docs_endpoint_returns_200():
    response = client.get("/docs")
    assert response.status_code == 200


def test_root_returns_200():
    response = client.get("/")
    assert response.status_code == 200
