import pytest
import pytest_asyncio
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient
from httpx import AsyncClient
from google.genai import errors as genai_errors

from main import app
from tests.helpers import load_fixture, VALID_JSON_RESPONSE


@pytest.fixture
def client():
    return TestClient(app)


@pytest_asyncio.fixture
async def async_client():
    async with AsyncClient(app=app, base_url="http://test") as ac:
        yield ac


def _make_mock_gemini_client(response_text: str) -> MagicMock:
    """Build a minimal google.genai.Client mock that satisfies _call_gemini."""
    mock_response = MagicMock()
    mock_response.text = response_text

    mock_aio_models = MagicMock()
    mock_aio_models.generate_content = AsyncMock(return_value=mock_response)

    mock_aio = MagicMock()
    mock_aio.models = mock_aio_models

    mock_client = MagicMock()
    mock_client.aio = mock_aio
    return mock_client


@pytest.fixture
def mock_gemini_success():
    mock_client = _make_mock_gemini_client(VALID_JSON_RESPONSE)
    with patch("main.gemini_client", mock_client), \
         patch("evaluator._call_gemini", new_callable=AsyncMock, return_value=VALID_JSON_RESPONSE):
        yield mock_client


@pytest.fixture
def mock_gemini_malformed():
    malformed = load_fixture("malformed_gemini.json")
    with patch("evaluator._call_gemini", new_callable=AsyncMock, return_value=malformed), \
         patch("evaluator._call_groq", new_callable=AsyncMock, return_value=malformed):
        yield


@pytest.fixture
def mock_gemini_prose():
    prose = load_fixture("raw_text_response.txt")
    with patch("evaluator._call_gemini", new_callable=AsyncMock, return_value=prose), \
         patch("evaluator._call_groq", new_callable=AsyncMock, return_value=prose):
        yield


@pytest.fixture
def mock_gemini_fenced():
    fenced = f"```json\n{VALID_JSON_RESPONSE}\n```"
    with patch("evaluator._call_gemini", new_callable=AsyncMock, return_value=fenced):
        yield


@pytest.fixture
def mock_gemini_api_error():
    """Simulate a non-quota (fatal) Gemini error — Groq should NOT be tried."""
    fatal = genai_errors.ClientError(
        403, {"error": {"message": "invalid API key", "status": "UNAUTHENTICATED"}}
    )
    with patch(
        "evaluator._call_gemini",
        new_callable=AsyncMock,
        side_effect=fatal,
    ), patch(
        "evaluator._call_groq",
        new_callable=AsyncMock,
        side_effect=fatal,
    ):
        yield
