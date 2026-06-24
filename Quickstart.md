# PitchLens — Quickstart Guide

PitchLens is an AI-powered startup pitch deck evaluation system. It simulates the analytical framework of a General Partner at a top-tier venture capital firm to analyze pitch text and return an investor-grade scorecard.

The application is built using **FastAPI** for the backend, **Pydantic** for schema validation/parsing, the **Gemini 2.5 Flash** model via the Google Gen AI SDK for AI analysis, and a modern, dark-mode **HTML5/Vanilla CSS/JS SPA** for the frontend interface.

---

## Prerequisites

Before running the project, ensure you have:

*   **Python 3.9 or higher** installed.
*   A **Gemini API Key**. You can obtain one from the [Google AI Studio](https://aistudio.google.com/).

---

## Setup & Installation

Follow these steps to set up and run the application locally:

### 1. Set Up a Virtual Environment

Initialize a Python virtual environment to keep dependencies isolated.

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 2. Install Dependencies

Install the required Python libraries using the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

*Note: The core dependencies are `fastapi`, `uvicorn[standard]`, `google-generativeai`, `python-dotenv`, and `pydantic`.*

### 3. Configure Environment Variables

Create a file named `.env` in the root directory of the project and add your Gemini API Key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

---

## Running the Application

Start the FastAPI development server using Uvicorn:

```bash
uvicorn main:app --reload
```

Once started:
*   **Web Interface (SPA):** Open your browser and navigate to `http://localhost:8000/` (or `http://127.0.0.1:8000/`).
*   **Interactive API Docs (Swagger):** Navigate to `http://localhost:8000/docs` to test endpoints and read the schema details.

---

## Architecture & Flow

Here is how the project is organized:

```
AI Pitch Eval/
│
├── static/
│   └── index.html         # Single-Page App (SPA) frontend with glassmorphic styling
│
├── .env                   # Local configuration (API keys)
├── evaluator.py           # VC System Prompt, prompt builder, and response parsing/clamping
├── main.py                # FastAPI entry point, CORS settings, static files mount, routes
├── models.py              # Pydantic schemas enforcing strict JSON formats for requests/responses
└── requirements.txt       # Python dependencies list
```

### Key Components

1.  **[main.py](file:///c:/dev/AI%20Pitch%20Eval/main.py):** Initializes the FastAPI app, loads configuration, instantiates the Gemini `GenerativeModel` with the `gemini-2.5-flash` model (configurable via `GEMINI_MODEL`), mounts static directories, and exposes the `/evaluate` endpoint.
2.  **[evaluator.py](file:///c:/dev/AI%20Pitch%20Eval/evaluator.py):** Implements the venture evaluation framework. It handles the structural prompts, regex cleanup of markdown fences from LLM responses, and validates/clamps JSON scores to range `[0, 100]`.
3.  **[models.py](file:///c:/dev/AI%20Pitch%20Eval/models.py):** Defines the data schema. The request requires `deck_text` (100 to 15,000 characters). The response enforces specific structures for startup dimensions:
    *   `deck_clarity`
    *   `narrative_storytelling`
    *   `problem_solution_fit`
4.  **[static/index.html](file:///c:/dev/AI%20Pitch%20Eval/static/index.html):** A premium UI that displays scores dynamically, provides detailed strengths and weaknesses, lists potential investor risks, and displays actionable advice and top investor questions.

---

## Testing the API directly

You can evaluate a deck programmatically using `curl` or any API client.

**Example Request:**

```bash
curl -X POST "http://localhost:8000/evaluate" \
     -H "Content-Type: application/json" \
     -d '{"deck_text": "We are building PitchLens. Our platform uses AI to evaluate startup pitch decks, mimicking the grading behavior of seasoned VCs. We address the problem that founders lack direct, high-quality, objective feedback before pitching. Our solution provides an instant dashboard highlighting clarity, storytelling, and problem-solution fit. Our team includes deep-learning researchers and venture analysts. We charge a monthly SaaS subscription for accelerators and founders."}'
```
