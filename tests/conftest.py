import pytest
import pytest_asyncio
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient
from httpx import AsyncClient
from google.api_core import exceptions as google_exceptions

from main import app
from tests.helpers import load_fixture, VALID_JSON_RESPONSE


@pytest.fixture
def client():
    """Synchronous FastAPI TestClient."""
    return TestClient(app)


@pytest_asyncio.fixture
async def async_client():
    """Asynchronous HTTPX Client for testing async endpoints."""
    async with AsyncClient(app=app, base_url="http://test") as ac:
        yield ac


def _make_mock_model(response_text: str) -> MagicMock:
    mock_response = MagicMock()
    mock_response.text = response_text
    mock_model = MagicMock()
    mock_model.model_name = "gemini-2.5-flash"
    mock_model.generate_content_async = AsyncMock(return_value=mock_response)
    return mock_model


@pytest.fixture
def mock_gemini_success():
    mock_model = _make_mock_model(VALID_JSON_RESPONSE)
    with patch("main.model", mock_model):
        yield mock_model


@pytest.fixture
def mock_gemini_malformed():
    mock_model = _make_mock_model(load_fixture("malformed_gemini.json"))
    with patch("main.model", mock_model):
        yield mock_model


@pytest.fixture
def mock_gemini_prose():
    mock_model = _make_mock_model(load_fixture("raw_text_response.txt"))
    with patch("main.model", mock_model):
        yield mock_model


@pytest.fixture
def mock_gemini_fenced():
    mock_model = _make_mock_model(f"```json\n{VALID_JSON_RESPONSE}\n```")
    with patch("main.model", mock_model):
        yield mock_model


@pytest.fixture
def mock_gemini_api_error():
    mock_model = MagicMock()
    mock_model.model_name = "gemini-2.5-flash"
    mock_model.generate_content_async = AsyncMock(
        side_effect=google_exceptions.GoogleAPIError("quota exceeded")
    )
    with patch("main.model", mock_model):
        yield mock_model
