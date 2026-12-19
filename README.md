## AI Exam Evaluator

Multi-language AI exam evaluator using PaddleOCR, zero-token Python grading for objective answers, and any OpenAI-compatible LLM (BYOM) for rubric-based scoring.

<img width="2720" height="1530" alt="Gemini_Generated_Image_0906f417aa88f1b9" src="https://github.com/user-attachments/assets/56917001-85e8-40d8-b707-a4139401f9f6" /># AI Exam Evaluator

Multi-language AI exam evaluator using **PaddleOCR**, zero-token **Python grading** for objective answers, and any **OpenAI-compatible LLM (BYOM)** for rubric-based scoring.



## Why This Exists

Grading handwritten and printed exam booklets manually is slow, repetitive, and inconsistent. Sending every page straight to a vision LLM is expensive and error-prone at arithmetic.

**AI Exam Evaluator** solves this with a **3-lane hybrid pipeline**:
- **Local OCR first** — converts PDFs to text locally with PaddleOCR (`0` vision API cost).
- **Python handles objective math** — MCQs, True/False, numericals (with unit checks), and exact matches cost `0` LLM tokens.
- **Any LLM handles descriptive answers** — bring your own model (Ollama, Groq, Gemini, OpenAI, OpenRouter, LM Studio, or vLLM) with built-in tolerance for cursive OCR typos.
- **Python owns the final score** — every criterion mark is clamped and summed in Python so an LLM can never hallucinate extra marks.

---

## Detailed End-to-End Flowchart



### How Each Stage Works

1. **Ingestion & OCR (`backend/ocr_engine.py`):** Converts PDF pages at 150 DPI using PyMuPDF and extracts merged text rows locally with PaddleOCR.
2. **Hybrid Aligner (`backend/aligner.py`):** Runs a fast `0`-token regex pass (`Q1..Qn`, multilingual labels). If answers are out of order or missing labels, it calls the LLM **once** to return only `[start, end]` line-number ranges and slices the verbatim OCR text in Python (preventing JSON truncation).
3. **3-Lane Grader (`backend/grader.py`):**
   - **Lane 1 (Objective · Python):** Grades MCQ, True/False, numerical, and exact-match answers deterministically (`0` LLM calls).
   - **Lane 2 (Descriptive · BYOM LLM):** Grades written answers against the teacher's rubric with OCR typo tolerance (e.g., reconstructing `x02 → CO2`, `toraff → tariff`).
   - **Lane 3 (Review Flag · Human-in-the-Loop):** Flags blurry/low-confidence crops and rate-limited fallback items so teachers only review uncertain questions.
4. **Guardrail & Storage (`backend/main.py`, `backend/database.py`):** Clamps marks to each criterion's max, sums totals in Python, saves results to SQLite (`data/evaluator.db`), and serves the web dashboard, HTML report modal, and CSV export.

---

## Key Features

- **100% Dynamic BYOM (`backend/llm_client.py`):** Switch between local or cloud OpenAI-compatible endpoints via `.env` or per-request fields, with live model discovery (`POST /api/llm/models`).
- **Dynamic Answer Keys:** Upload any exam key PDF (`key_parser.py`) to extract questions, rubrics, and marks once per exam.
- **Multi-Language Ready:** Supports multilingual question labels and configurable feedback language codes (`feedback_lang`).
- **Teacher Workflow Dashboard:** Three tabs — *Create/Upload Answer Keys*, *Evaluate Student Sheets*, and *Scores & Reports* (with CSV export).
- **Graceful Dry-Run Fallback:** If no API key is configured or an endpoint rate-limits (`429`), the system falls back safely and flags affected answers for human review instead of crashing.

---

## Verified Benchmarks

| Test Booklet | Type | Result | Notes |
| --- | --- | --- | --- |
| `student_response_sheet_10_questions.pdf` | Printed MCQs (10 Qs) | **5 / 10 (50%) — Exact match** | `0` LLM calls used; 100% local Python grading |
| `E18501 18E002 (3).pdf` (Course E18501 Power System) | Handwritten booklet (8 pages) | **8.5 / 9.0 (94.4%) vs. Human 9.0 / 9.0 on Q1–Q4** | Core LLM grader MAE: **`0.125` marks/question** |

> **Engineering insight:** On the full 19-mark handwritten test (`18.0/19.0` human ground truth), error decomposition showed the main early gap came from aligner truncation (fixed by switching to line-index range slicing) and API rate-limit pacing (`call_delay_seconds=3.0`), not from LLM grading quality.

---

## Quickstart

### 1. Clone & Set Up Environment

```bash
git clone https://github.com/<your-username>/ai-exam-evaluator.git
cd ai-exam-evaluator

conda create -n exam-eval python=3.11 -y
conda activate exam-eval
python -m pip install -r requirements.txt
python -m pip install "openai>=1.40.0"
```

*(Optional speed boost on CPU if using PaddlePaddle 3.3.x: `python -m pip install paddlepaddle==3.2.2`.)*

### 2. Configure Your LLM (`.env`)

Copy `.env.example` to `.env` and fill in any OpenAI-compatible provider:

```env
# Example: Groq (Free tier works)
LLM_BASE_URL=https://api.groq.com/openai/v1
LLM_API_KEY=your_api_key_here
LLM_MODEL=openai/gpt-oss-120b

# Example: Local Ollama (No API key needed)
# LLM_BASE_URL=http://localhost:11434/v1
# LLM_API_KEY=ollama
# LLM_MODEL=qwen2.5:7b
```

> Never commit your `.env` file or real student PDFs. Both are excluded in `.gitignore`.

### 3. Run the Server

```bash
uvicorn backend.main:app --reload
```

Open **`http://localhost:8000`** in your browser.

---

## Project Structure

```text
ai-exam-evaluator/
├── backend/
│   ├── main.py          # FastAPI routes, threadpool execution, PDF conversion
│   ├── ocr_engine.py    # Local PaddleOCR + row merging
│   ├── aligner.py       # Regex aligner + LLM line-index fallback
│   ├── key_parser.py    # Answer key PDF -> structured rubric JSON
│   ├── grader.py        # 3-lane grader + Python mark clamping/summing
│   ├── llm_client.py    # Dynamic OpenAI-compatible BYOM client
│   ├── database.py      # SQLite persistence (data/evaluator.db)
│   └── schemas.py       # Pydantic data models
├── frontend/
│   └── index.html       # 3-tab teacher web dashboard
├── docs/
│   ├── architecture.png # 3-phase system design & teacher workflow
│   └── flowchart.png    # Detailed end-to-end engineering flowchart
├── tests/               # Unit tests
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Core API Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Check server & active LLM configuration |
| `POST` | `/api/llm/models` | Discover available models from any OpenAI-compatible `base_url` |
| `POST` | `/api/exams/parse-key` | Parse an uploaded answer key PDF into a reusable exam rubric |
| `POST` | `/api/exams/{exam_id}/evaluate` | Run OCR, alignment, and 3-lane grading on a student PDF |
| `GET` | `/api/results` | Fetch saved evaluations for the dashboard and CSV export |

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Roadmap

- [ ] Side-by-side cropped image viewer for Lane 3 flagged handwritten answers
- [ ] Optional Vision-LLM escalation for diagrams, circuit sketches, and equations
- [ ] Batch folder evaluation queue with background worker progress bar
- [ ] Dynamic LLM provider card in the frontend UI

---

## License

MIT License — feel free to fork, adapt, and build on it.
