# PitchLens

**AI-Powered Investor Evaluation System**

PitchLens is a full-stack application that simulates how a seasoned venture capital General Partner would evaluate an early-stage startup pitch deck. Founders and accelerators can paste deck text or upload a file (PDF, DOCX, or PPTX), receive structured scores across investor-relevant dimensions, and get actionable feedback grounded in real VC evaluation logic.

For setup and local development, see the [Quickstart Guide](Quickstart.md).

---

## Demo

### Overview: input, verdict, and dimension scoring

![PitchLens overview — paste input, overall verdict, and deck clarity scoring](Screenshots/1.png)

The left panel accepts pitch content via **Paste Text** or **Upload File**. The right panel returns an investor-style scorecard: overall verdict, fundability signal, executive summary, and per-dimension analysis with evidence-backed strengths and weaknesses.

### Dimension breakdown: narrative and problem-solution fit

![PitchLens dimension cards — narrative storytelling and problem-solution fit](Screenshots/2.png)

Evaluations are decomposed into discrete investor lenses. Narrative scoring surfaces missing sections (for example, competition or market sizing). Problem-solution fit includes explicit problem and solution statements, a causal fit assessment, and flagged investor risks.

### File upload and due diligence output

![PitchLens file upload flow and due diligence questions](Screenshots/3.png)

Uploaded presentations are parsed server-side; extracted text populates the same evaluation pipeline used for pasted input. The output concludes with due diligence questions an investor would ask in a first meeting.

---

## System Architecture and Design Logic

PitchLens follows a **thin frontend, structured backend** design. The browser handles presentation and input collection; the server owns document parsing, prompt construction, LLM dispatch, and response validation. This keeps the evaluation contract stable regardless of how deck text arrives.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         Browser (static/index.html)                     │
│  Paste Text tab  ──┐                                                    │
│  Upload File tab ──┼──►  POST /extract-text  (optional preprocessor)    │
│                    │         │                                          │
│                    └────────►│  deck_text in textarea                  │
│                              ▼                                          │
│                       POST /evaluate  { "deck_text": "..." }            │
└─────────────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                            FastAPI (main.py)                            │
│  /extract-text  →  document_parser.py  →  cleansed plain text           │
│  /evaluate      →  evaluator.py        →  EvaluationResponse (Pydantic) │
└─────────────────────────────────────────────────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                     LLM Provider Chain (evaluator.py)                   │
│  1. Gemini 2.5 Flash   (primary)                                        │
│  2. Gemini 2.0 Flash   (secondary)                                      │
│  3. Groq llama-3.3-70b-versatile  (optional tertiary fallback)          │
└─────────────────────────────────────────────────────────────────────────┘
```

### Design principles

| Principle | Implementation |
|-----------|----------------|
| **Single evaluation pipeline** | File upload is a preprocessor only. Extracted text flows into the same `/evaluate` endpoint as pasted input. |
| **Structured outputs** | The LLM must return JSON matching a fixed schema. Pydantic validates every response before it reaches the client. |
| **Resilient inference** | Transient quota (429) and availability (503) errors trigger automatic step-down across Gemini models, then Groq if configured. |
| **Defensive parsing** | Markdown fences are stripped, JSON is recovered from noisy LLM output, and numeric scores are clamped to `[0, 100]`. |
| **Separation of concerns** | `main.py` routes and wires clients; `evaluator.py` owns prompts and dispatch; `document_parser.py` owns file ingestion; `models.py` owns the API contract. |

### Project structure

```
AI Pitch Eval/
├── main.py              # FastAPI app, routes, provider client initialization
├── evaluator.py         # VC system prompt, LLM dispatch, parse/validate pipeline
├── document_parser.py   # PDF / DOCX / PPTX text extraction and upload validation
├── models.py            # Pydantic request and response schemas
├── static/
│   └── index.html       # Single-page UI (vanilla HTML/CSS/JS)
├── tests/               # Unit, integration, and calibration tests
├── Screenshots/         # Demo images for documentation
├── Quickstart.md        # Local setup and run instructions
└── requirements.txt     # Python dependencies
```

### API surface

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | Serves the web UI |
| `/health` | GET | Reports model configuration and fallback availability |
| `/extract-text` | POST | Accepts `.pdf`, `.docx`, or `.pptx`; returns cleansed `deck_text` |
| `/evaluate` | POST | Accepts `{ "deck_text": "..." }`; returns full `EvaluationResponse` |
| `/docs` | GET | Interactive OpenAPI (Swagger) documentation |

---

## Tools, Models, and Frameworks

### Backend

| Layer | Technology | Role |
|-------|------------|------|
| API framework | [FastAPI](https://fastapi.tiangolo.com/) | Async HTTP routes, request validation, OpenAPI docs |
| ASGI server | [Uvicorn](https://www.uvicorn.org/) | Development and production serving |
| Schema validation | [Pydantic v2](https://docs.pydantic.dev/) | Strict typing for requests, responses, and LLM output |
| Configuration | [python-dotenv](https://github.com/theskumar/python-dotenv) | Environment-based API key management |
| File uploads | [python-multipart](https://github.com/Kludex/python-multipart) | Multipart form handling for `/extract-text` |

### Language models

| Provider | Model | Role |
|----------|-------|------|
| Google Gemini | `gemini-2.5-flash` (default, configurable via `GEMINI_MODEL`) | Primary evaluator |
| Google Gemini | `gemini-2.0-flash` | Secondary fallback on quota or availability errors |
| Groq (optional) | `llama-3.3-70b-versatile` | Tertiary fallback when `GROQ_API_KEY` is set |

Inference uses the [Google Gen AI SDK](https://github.com/googleapis/python-genai) (`google-genai`) with `temperature=0.2` and `max_output_tokens=2048` to favour consistent, analytical responses over creative variation.

### Document parsing

| Format | Library | Extraction strategy |
|--------|---------|---------------------|
| PDF | [pypdf](https://pypi.org/project/pypdf/) | Page-by-page text extraction with page markers |
| DOCX | [python-docx](https://python-docx.readthedocs.io/) | Paragraphs and table cell text |
| PPTX | [python-pptx](https://python-pptx.readthedocs.io/) | Slide-ordered text from shapes, groups, and tables |

Uploads are limited to **25 MB**. Extracted text is capped at **15,000 characters** to stay within model context and API constraints.

### Frontend

The UI is a single-page application built with **vanilla HTML, CSS, and JavaScript** — no build step or frontend framework. It uses a dark, data-dense layout with tabbed input modes, drag-and-drop upload, and animated result cards.

### Testing

| Tool | Coverage |
|------|----------|
| [pytest](https://docs.pytest.org/) + pytest-asyncio | Evaluator dispatch, API endpoints, document parsing |
| Calibration tests (`tests/test_calibration.py`) | Semantic coherence of scorecard structure under controlled scenarios |

---

## Evaluation Methodology and Reasoning Approach

PitchLens does not treat evaluation as open-ended summarization. It enforces a **fixed analytical framework** through a detailed system prompt, a strict JSON output contract, and server-side schema validation.

### Three evaluation dimensions

1. **Deck Clarity** — Is the deck readable, well-structured, and free of vague or buzzword-heavy language? Strengths must cite evidence from the deck text.
2. **Narrative and Storytelling** — Does the deck tell a coherent investment story across slides? Missing sections (for example, competition, go-to-market, team) are explicitly flagged.
3. **Problem-Solution Fit** — Is the problem clearly stated? Does the solution causally address it? Are investor risks (defensibility, timing, distribution) surfaced?

### Scoring and verdict logic

The system prompt defines explicit score bands and mapping rules:

| Score range | Interpretation |
|-------------|----------------|
| 0–39 | Weak |
| 40–69 | Moderate |
| 70–89 | Solid |
| 90–100 | Exceptional |

| Overall verdict | Threshold |
|---------------|-----------|
| Pass | Overall score >= 70 |
| Conditional Pass | 40–69 |
| Hard Pass | < 40 |

| Fundability signal | Threshold |
|--------------------|-----------|
| Strong | Overall score >= 75 |
| Moderate | 50–74 |
| Weak | < 50 |

### Reasoning pipeline

```
Deck text
  → preprocess 
  → user prompt with delimited deck content
  → LLM inference with system prompt
  → strip markdown fences / recover JSON
  → clamp scores to [0, 100]
  → Pydantic schema validation
  → structured EvaluationResponse
```

### Calibration and quality checks

Beyond schema validation, `tests/test_calibration.py` encodes expected semantic relationships — for example, weak decks map to Hard Pass, problem-solution misfit produces non-empty risk flags, missing narrative sections penalize storytelling relative to clarity, and investor questions must be substantive .

---

## How Investor-Level Thinking Was Incorporated

The system prompt positions the model as a **General Partner with 15+ years of seed and Series A experience** across consumer, enterprise SaaS, fintech, health-tech, deep-tech, and marketplace verticals. Investor logic is embedded in four layers:

### 1. Benchmark calibration

The model is instructed to calibrate judgment against well-known reference decks:

- **Airbnb (2009)** — problem framing and market insight
- **Dropbox** — product-market fit narrative
- **Uber (2008)** — market sizing and wedge strategy
- **Coinbase** — timing thesis and regulatory awareness

This anchors scoring to decks that real funds have historically treated as high quality.

### 2. Venture evaluation heuristics

The prompt requires explicit application of six investor lenses:

1. Market sizing quality (bottoms-up vs. reverse-engineered TAM)
2. Defensibility (network effects, switching costs, data moats, regulatory barriers)
3. Founder-market fit (domain expertise, unfair advantages)
4. Monetization clarity (business model, unit economics)
5. Distribution strategy (path to first 1,000 customers)
6. Timing ("why now" — macro, regulatory, or technology inflections)

### 3. Reward and penalty rules

| Rewarded | Penalized |
|----------|-----------|
| Specificity and honest market sizing | Vague language and buzzword density |
| Tight problem-solution causality | Reverse-engineered TAM |
| Customer discovery evidence | Missing narrative steps |
| Named pilots and traction metrics | Unsubstantiated claims |
| Concrete unit economics | "We have no competitors" |

Strengths must be **evidence-backed from the deck text** — generic praise is explicitly forbidden in the prompt.

### 4. Investor-ready output artifacts

The response schema mirrors what a GP would produce after a first read:

- **Executive summary** — 2–4 sentence investment memo
- **Overall verdict and fundability signal** — pass/fail framing with conviction level
- **Per-dimension scorecards** — strengths, weaknesses, and actionable insights
- **Problem-solution decomposition** — stated problem, stated solution, fit assessment, investor risks
- **Top 3 due diligence questions** — the questions an investor would ask in a follow-up meeting

The UI footer notes that output is calibrated against benchmark decks and **does not constitute financial advice** — a deliberate boundary between simulated judgment and investment recommendation.

---

## Assumptions, Simplifications, and Limitations

### Assumptions

- **Text is a sufficient proxy for the deck.** PitchLens evaluates extracted or pasted text, not slide visuals, charts, or design quality. A beautifully designed deck with weak copy may score differently than a human investor would after seeing the full presentation.
- **The LLM can approximate VC judgment.** The system simulates investor reasoning via prompt engineering; it does not replicate a specific fund's thesis, portfolio context, or partner preferences.


### Simplifications

- **Deterministic schema, probabilistic scores.** Structure is enforced by Pydantic; numeric scores and qualitative judgments vary with model, temperature, and provider fallback.
- **No human-in-the-loop review.** Output goes directly from model to UI after automated validation.


### Known limitations

| Limitation | Detail |
|------------|--------|
| **Input length cap** | 15,000 characters maximum per evaluation. Longer decks are truncated during extraction. |
| **File parsing fidelity** | PDF extraction may lose layout, tables, and chart content. Image-only slides produce little or no text. |
| **API cost and rate limits** | Free-tier Gemini limits (RPM) can trigger fallback. Heavy usage requires paid tiers or Groq configuration. |
| **Not a substitute for investors** | Scores reflect pattern-matched VC heuristics, not a funding decision. Founders should treat output as structured feedback, not validation. |


---

## Environment Variables

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `GEMINI_API_KEY` | Yes | — | Google Gemini API key |
| `GROQ_API_KEY` | No | — | Enables Groq fallback when Gemini is unavailable |
| `GEMINI_MODEL` | No | `gemini-2.5-flash` | Primary Gemini model name |

---

## Running Tests

```bash
pip install -r requirements.txt
pytest
```

The suite covers evaluator dispatch, provider fallback behaviour, API validation, document parsing, and calibration scenarios that assert semantic coherence of the scorecard structure.


