# Fake News Detection

![Project](https://img.shields.io/badge/Project-FakeNewsDetection-success?style=for-the-badge)
![Internship](https://img.shields.io/badge/Internship-PROTERNSHIP-orange?style=for-the-badge)

This project was completed as an internship project for **PROTERNSHIP** by Cantliver Labs.
Author: **MOHAMMED SAMI** — Roll No: **24R11A6674** — Section: **AIML-B**.

A full-stack project to detect whether news content is likely **REAL** or **FAKE** using text classification and image OCR.

## Live Demo

- Website (GitHub Pages): `https://ankit-xo.github.io/FakeNewsDetection/home`

## Website Screenshots

| Home | Text Check |
|---|---|
| ![Home Page](docs/screenshots/home.png) | ![Text Check Page](docs/screenshots/text-check.png) |

| Image Check | About |
|---|---|
| ![Image Check Page](docs/screenshots/image-check.png) | ![About Page](docs/screenshots/about.png) |


## Project Highlights

- Text news prediction with confidence score
- Image-based prediction using OCR + model inference
- Why-this-result explanation + fact-check tips
- API health indicator and retry UX
- Context-aware retry flow for both prediction and feedback failures
- Recent checks history (last 5 via localStorage)
- Feedback collection and contact email
- Mobile-optimized header/footer and responsive layout

## Model Performance Snapshot

| Metric | Value |
|---|---|
| Accuracy | 98.5% |
| Precision | 99.7% |
| Recall | 96.9% |
| F1 Score | 98.3% |
| Dataset Size | 38.8K+ records |
| Last Trained | 7 Apr 2026 |

Confusion matrix (validation split, positive class = FAKE):

| Actual \\ Predicted | FAKE | REAL |
|---|---:|---:|
| FAKE | 3470 | 110 |
| REAL | 9 | 4176 |

## Architecture

Frontend sends text/image input to FastAPI. Backend preprocesses text/OCR output, runs the model, and returns result + confidence + insights.

![Architecture Diagram](frontend/public/assets/architecture-diagram.svg)

## Tech Stack

- Frontend: React + Vite
- Backend: FastAPI
- ML: scikit-learn
- OCR: pytesseract + Pillow

## Project Structure

```text
FakeNewsDetection/
├── backend/
│   ├── core/
│   │   ├── main.py              # FastAPI app + API routes
│   │   └── train.py             # ML training pipeline
│   ├── models/                  # trained model files
│   └── feedback/                # user feedback logs
├── dataset/                     # datasets (Git LFS)
├── frontend/
│   ├── public/assets/           # logo, favicon, architecture diagram
│   ├── src/
│   ├── package.json
│   └── vite.config.js
├── docs/
│   └── screenshots/             # README website screenshots
├── Dockerfile                   # Render backend container
├── render.yaml                  # Render Blueprint config
├── Testing.md                   # QA checklist and test cases
├── requirements.txt
└── README.md
```

## Prerequisites

- Python 3.9+
- Node.js 18+
- npm
- Tesseract OCR installed

## Clone Repository

```bash
git clone https://github.com/ankit-xo/FakeNewsDetection.git
cd FakeNewsDetection
```

## Run Locally

### One Command Start

After installing Python dependencies and frontend packages once, start both backend and frontend together from the project root:

```bash
python3 run_dev.py
```

This starts:

- Frontend: `http://localhost:3000/home`
- Backend docs: `http://localhost:8000/docs`

If you already have a local `venv/`, the script will use it automatically.

### 1) Backend

macOS / Linux:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
uvicorn backend.core.main:app --host 0.0.0.0 --port 8000 --reload
```

Windows PowerShell:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
uvicorn backend.core.main:app --host 0.0.0.0 --port 8000 --reload
```

### 2) Frontend (new terminal)

```bash
cd frontend
npm install
npm run dev
```

### 3) Open App

- Frontend: `http://localhost:3000/home`
- Backend docs: `http://localhost:8000/docs`

### 4) Quick Health Check

- API health: `http://localhost:8000/api/health`
- Frontend health pill should show: `API Online • Model Ready`

## Quick Demo Flow (For Evaluator)

1. Open `Text Check` and click `Load Sample News`.
2. Click `Predict` and review:
   - result badge,
   - confidence bar,
   - `Why this result?`,
   - `Fact-check tips`.
3. Open `Image Check`, upload sample image, run prediction.
4. Test `Feedback` buttons (`Real` / `Fake`).
5. Disconnect backend briefly to verify error + retry UX.

## Environment Variable (Frontend)

Set backend base URL before deploy:

macOS / Linux:

```bash
cd frontend
VITE_API_BASE_URL=https://your-backend-url.com npm run deploy
```

Windows PowerShell:

```powershell
cd frontend
$env:VITE_API_BASE_URL="https://your-backend-url.com"
npm run deploy
```

## Deploy Frontend on GitHub Pages

```bash
cd frontend
npm install
npm run deploy
```

## Deploy Backend on Render (Docker)

This repository already includes `Dockerfile` and `render.yaml`.

1. Push latest code to GitHub.
2. In Render, create a new `Blueprint` or `Web Service`.
3. Use:
   - Runtime: Docker
   - Branch: `main`
   - Health Check Path: `/api/health`
4. Set env var:

```text
CORS_ALLOW_ORIGINS=https://ankit-xo.github.io,http://localhost:3000,http://127.0.0.1:3000
```

5. Deploy and verify:
   - `https://fake-news-detection-api-8zp1.onrender.com`

## AI Upgrades (RAG + Gemini + Observability)

This project has been extended with an AI Explanation layer, a lightweight RAG pipeline, and optional LangSmith observability. These features are additive and fail gracefully if not configured.

Key new modules (backend):
- `backend/core/rag.py` — FAISS-backed retrieval using `sentence-transformers` embeddings. Place trusted articles as `.txt` files under `backend/rag_docs/` to index.
- `backend/core/gemini_service.py` — wrapper to call Google Gemini (via `google.generativeai`) to generate explanations.
- `backend/core/langsmith_monitor.py` — optional tracing helper that writes local traces and integrates with LangSmith if `LANGSMITH_API_KEY` is set.

New response fields (preserved old fields for compatibility):

```
{
   "prediction": "FAKE",
   "confidence": 0.91,
   "ai_explanation": "...",
   "retrieved_sources": [ { "source": "doc.txt", "score": 0.87, "excerpt": "..." } ],
   ... (existing keys)
}
```

Environment variables (optional):
- `GEMINI_API_KEY` or `GOOGLE_API_KEY` — API key for Gemini (used by `gemini_service`).
- `GEMINI_MODEL` — model alias to use (default: `models/text-bison-001`).
- `LANGSMITH_API_KEY` — to enable LangSmith observability (optional). Local traces are written to `backend/langsmith_traces.json`.
- `FRONTEND_PUBLIC_BASE` and `CORS_ALLOW_ORIGINS` — unchanged; used for deployment.

How RAG works:
- Drop plain `.txt` files under `backend/rag_docs/` (create the folder).
- On first retrieval request the service will index documents (chunking long files) with `all-MiniLM-L6-v2` embeddings and FAISS. Retrieval returns top-3 documents with similarity scores and excerpts.

Fail-safes:
- If LangChain, FAISS, or embedding libraries are not installed, RAG will be disabled and the API will still return model predictions.
- If Gemini API is not configured or the request fails, the API returns a concise rule-based fallback explanation.

Updated dependencies:
- `langchain`, `faiss-cpu`, `sentence-transformers`, `transformers`, `google-generativeai`, `langsmith`

See `requirements.txt` for the full list.

## API Endpoints

- `GET /api/health`
- `POST /api/predict`
- `POST /api/predict-image`
- `POST /api/feedback`


## Notes

- Threshold for REAL classification: `0.50` (`PROB_THRESHOLD`)
- Dataset CSV files are tracked with Git LFS
- Render free plan may sleep after inactivity

## Author

**MOHAMMED SAMI**
- Internship: PROTERNSHIP — Cantliver Labs
- Roll No: 24R11A6674
- Section: AIML-B

If you need to contact the author, add a contact email here.
