"""Integration tests for FastAPI routes in main.py."""

from __future__ import annotations

import io

import pytest
from docx import Document
from fastapi.testclient import TestClient
from unittest.mock import AsyncMock, MagicMock, patch

from google.genai import errors as genai_errors

from main import app
from tests.helpers import VALID_JSON_RESPONSE, load_fixture

client = TestClient(app)


def _make_docx_upload(paragraphs: list[str]) -> tuple[str, bytes, str]:
    doc = Document()
    for para in paragraphs:
        doc.add_paragraph(para)
    buf = io.BytesIO()
    doc.save(buf)
    content = buf.getvalue()
    return ("deck.docx", content, "application/vnd.openxmlformats-officedocument.wordprocessingml.document")


def _make_quota_error() -> genai_errors.ClientError:
    """Return a ClientError that _is_quota_error() recognises as a 429."""
    return genai_errors.ClientError(
        429, {"error": {"message": "quota exceeded", "status": "RESOURCE_EXHAUSTED"}}
    )


def _patch_gemini_success():
    return patch("evaluator._call_gemini", new_callable=AsyncMock, return_value=VALID_JSON_RESPONSE)


def _patch_gemini_quota():
    return patch(
        "evaluator._call_gemini",
        new_callable=AsyncMock,
        side_effect=_make_quota_error(),
    )


def _patch_groq_success():
    return patch("evaluator._call_groq", new_callable=AsyncMock, return_value=VALID_JSON_RESPONSE)


def _patch_groq_absent():
    return patch("main.groq_client", None)


# ── POST /evaluate — valid input ──────────────────────────────────────────────

def test_evaluate_valid_deck_returns_200():
    with _patch_gemini_success():
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.status_code == 200


def test_evaluate_valid_deck_response_matches_schema():
    with _patch_gemini_success():
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    body = response.json()
    for key in ("startup_name", "overall_score", "dimensions", "top_3_investor_questions"):
        assert key in body


def test_evaluate_overall_score_is_int_in_range():
    with _patch_gemini_success():
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    score = response.json()["overall_score"]
    assert isinstance(score, int) and 0 <= score <= 100


def test_evaluate_overall_verdict_is_valid_literal():
    with _patch_gemini_success():
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.json()["overall_verdict"] in ("Pass", "Conditional Pass", "Hard Pass")


def test_evaluate_top_3_investor_questions_has_exactly_3_items():
    with _patch_gemini_success():
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert len(response.json()["top_3_investor_questions"]) == 3


def test_evaluate_response_content_type_is_json():
    with _patch_gemini_success():
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert "application/json" in response.headers["content-type"]


# ── POST /evaluate — Groq fallback ────────────────────────────────────────────

def test_evaluate_falls_back_to_groq_when_gemini_quota_exhausted():
    with _patch_gemini_quota(), _patch_groq_success():
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.status_code == 200
    assert response.json()["startup_name"] == "Ryvlo"


def test_evaluate_returns_502_when_all_providers_exhausted():
    groq_error = patch(
        "evaluator._call_groq",
        new_callable=AsyncMock,
        side_effect=_make_quota_error(),
    )
    with _patch_gemini_quota(), groq_error:
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.status_code in (502, 500)


# ── POST /evaluate — input validation ─────────────────────────────────────────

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


# ── POST /evaluate — parse failure ────────────────────────────────────────────

def test_evaluate_parse_failure_returns_422():
    malformed = patch(
        "evaluator._call_gemini",
        new_callable=AsyncMock,
        return_value=load_fixture("malformed_gemini.json"),
    )
    groq_malformed = patch(
        "evaluator._call_groq",
        new_callable=AsyncMock,
        return_value=load_fixture("malformed_gemini.json"),
    )
    with malformed, groq_malformed:
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.status_code == 422
    assert "parsing failed" in response.json()["detail"]


# ── Non-quota Gemini error is fatal (no Groq fallback) ────────────────────────

def test_evaluate_non_quota_gemini_error_returns_502_without_groq_fallback():
    fatal = genai_errors.ClientError(
        403, {"error": {"message": "invalid API key", "status": "UNAUTHENTICATED"}}
    )
    fatal_error = patch(
        "evaluator._call_gemini",
        new_callable=AsyncMock,
        side_effect=fatal,
    )
    with fatal_error:
        response = client.post("/evaluate", json={"deck_text": "A" * 100})
    assert response.status_code == 502


# ── POST /extract-text ────────────────────────────────────────────────────────

def test_extract_text_valid_docx_returns_200():
    filename, content, mime = _make_docx_upload(
        [
            "NovaPay — Frictionless Payments for Emerging Markets",
            "Problem: Over 1.4 billion adults remain unbanked or underbanked.",
            "Solution: Mobile-first payment platform with biometric KYC onboarding.",
        ]
    )
    response = client.post(
        "/extract-text",
        files={"file": (filename, content, mime)},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == filename
    assert body["char_count"] >= 100
    assert "NovaPay" in body["deck_text"]


def test_extract_text_invalid_extension_returns_422():
    response = client.post(
        "/extract-text",
        files={"file": ("notes.txt", b"x" * 200, "text/plain")},
    )
    assert response.status_code == 422


# ── Other routes ──────────────────────────────────────────────────────────────

def test_docs_endpoint_returns_200():
    assert client.get("/docs").status_code == 200


def test_root_returns_200():
    assert client.get("/").status_code == 200


def test_health_endpoint_returns_ok():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
