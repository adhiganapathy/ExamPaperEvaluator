"""FastAPI server powering the dynamic multi-exam AI Evaluator & educator Web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
import csv
import io
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from .aligner import rearrange_to_exam_pattern
from .database import (
    delete_exam,
    get_exam,
    get_submission_report,
    init_db,
    list_exams,
    list_results,
    save_exam,
    save_submission,
)
from .grader import evaluate_aligned_sheet
from .key_parser import parse_answer_key_file
from .llm_client import is_llm_configured, list_available_models, resolve_llm_config
from .mailer import render_email_html, send_email_report
from .ocr_engine import HybridOCREngine
from .schemas import ExamKey, QuestionKey
from .splitter import is_blank_page

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_HTML = BASE_DIR / "frontend" / "index.html"
UPLOADS_DIR = Path("data/uploads")


@asynccontextmanager
async def _lifespan(app: FastAPI):
    load_dotenv(BASE_DIR / ".env", override=True)
    init_db()
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(title="AI Exam Paper Evaluator", version="0.3.0", lifespan=_lifespan)


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    if not FRONTEND_HTML.exists():
        return HTMLResponse("<h1>Frontend UI not found.</h1>", status_code=404)
    return HTMLResponse(FRONTEND_HTML.read_text(encoding="utf-8"))


@app.get("/health")
def health() -> dict:
    configured = is_llm_configured()
    url, _, model = resolve_llm_config()
    return {
        "status": "ok",
        "llm_configured": configured,
        "groq_configured": configured,  # backwards compatible for existing UI
        "llm_base_url": url,
        "llm_model": model,
    }


class LLMConfigPayload(BaseModel):
    base_url: str = ""
    api_key: str = ""


@app.post("/api/llm/models")
def api_list_llm_models(payload: LLMConfigPayload) -> dict:
    try:
        models = list_available_models(base_url=payload.base_url, api_key=payload.api_key)
        return {"models": models, "count": len(models)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _slugify_id(title: str) -> str:
    slug = re.sub(r"[^A-Z0-9]+", "_", title.upper()).strip("_")[:20]
    return f"{slug or 'EXAM'}_{uuid.uuid4().hex[:6].upper()}"


class CreateExamPayload(BaseModel):
    exam_id: Optional[str] = None
    title: str
    language: str = "en"
    questions: List[QuestionKey]


@app.get("/api/exams")
def api_list_exams() -> List[Dict[str, Any]]:
    return list_exams()


@app.get("/api/exams/{exam_id}", response_model=ExamKey)
def api_get_exam(exam_id: str) -> ExamKey:
    exam = get_exam(exam_id)
    if not exam:
        raise HTTPException(status_code=404, detail="Exam not found.")
    return exam


@app.post("/api/exams", response_model=ExamKey)
def api_create_exam(payload: CreateExamPayload) -> ExamKey:
    if not payload.questions:
        raise HTTPException(status_code=400, detail="Add at least one question.")
    total = round(sum(q.max_marks for q in payload.questions), 2)
    exam_id = payload.exam_id or _slugify_id(payload.title)
    exam_key = ExamKey(
        exam_id=exam_id,
        title=payload.title.strip(),
        language=payload.language,
        total_marks=total,
        questions=payload.questions,
    )
    return save_exam(exam_key)


@app.delete("/api/exams/{exam_id}")
def api_delete_exam(exam_id: str) -> dict:
    ok = delete_exam(exam_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Exam not found.")
    return {"deleted": exam_id}


@app.post("/api/exams/parse-key")
def api_parse_key(
    file: UploadFile = File(...),
    language: str = Form("en"),
    use_groq: bool = Form(False),
    llm_base_url: str = Form(""),
    llm_api_key: str = Form(""),
    llm_model: str = Form(""),
) -> dict:
    suffix = Path(file.filename or "key.txt").suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name
    try:
        questions = parse_answer_key_file(
            tmp_path,
            lang=language,
            use_groq=use_groq,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            llm_model=llm_model,
        )
        return {"filename": file.filename, "questions": questions, "count": len(questions)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def _pdf_to_pngs(pdf_path: Path, out_dir: Path, dpi: int = 150) -> List[Path]:
    try:
        import pymupdf as fitz  # PyMuPDF
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install pymupdf to upload PDF answer sheets.") from exc
    doc = fitz.open(str(pdf_path))
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)
    saved: List[Path] = []
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img_p = out_dir / f"{pdf_path.stem}_p{i:03d}.png"
        pix.save(str(img_p))
        if not is_blank_page(str(img_p)):
            saved.append(img_p)
        else:
            img_p.unlink(missing_ok=True)
    return saved


@app.post("/api/exams/{exam_id}/evaluate")
def api_evaluate_student(
    exam_id: str,
    student_name: str = Form(...),
    student_id: str = Form(...),
    student_email: str = Form(""),
    dry_run: bool = Form(True),
    send_email: bool = Form(False),
    llm_base_url: str = Form(""),
    llm_api_key: str = Form(""),
    llm_model: str = Form(""),
    files: List[UploadFile] = File(...),
) -> dict:
    exam_key = get_exam(exam_id)
    if not exam_key:
        raise HTTPException(status_code=404, detail="Exam not found.")
    if not files:
        raise HTTPException(status_code=400, detail="Upload at least one image or PDF page.")

    sub_upload_dir = UPLOADS_DIR / exam_id / f"{student_id}_{uuid.uuid4().hex[:6]}"
    sub_upload_dir.mkdir(parents=True, exist_ok=True)

    page_images: List[Path] = []
    for f in files:
        safe_name = Path(f.filename or f"page_{uuid.uuid4().hex[:4]}.png").name
        dest = sub_upload_dir / safe_name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        if dest.suffix.lower() == ".pdf":
            page_images.extend(_pdf_to_pngs(dest, sub_upload_dir))
        else:
            page_images.append(dest)

    if not page_images:
        raise HTTPException(status_code=400, detail="All uploaded pages appear blank.")

    ocr = HybridOCREngine(lang=exam_key.language, crops_dir=str(sub_upload_dir / "low_conf_crops"))
    all_lines = []
    for idx, img_path in enumerate(page_images, start=1):
        t_ocr = time.time()
        print(f"[OCR] Reading page {idx}/{len(page_images)}...", flush=True)
        page_lines = ocr.extract_page(str(img_path), page_no=idx, student_id=student_id)
        all_lines.extend(page_lines)
        print(
            f"[OCR] Page {idx}/{len(page_images)} done ({len(page_lines)} lines, {time.time() - t_ocr:.1f}s)",
            flush=True,
        )

    use_dry = dry_run or not is_llm_configured(llm_base_url, llm_api_key, llm_model)
    aligned = rearrange_to_exam_pattern(
        ocr_lines=all_lines,
        exam_key=exam_key,
        student_id=student_id.strip(),
        student_name=student_name.strip(),
        student_email=student_email.strip() or f"{student_id.lower()}@example.edu",
        use_llm_fallback=not use_dry,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
    )
    report = evaluate_aligned_sheet(
        exam_key=exam_key,
        sheet=aligned,
        dry_run=use_dry,
        feedback_lang=exam_key.language,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
    )
    submission_id = save_submission(report, aligned.model_dump_json())

    emailed = False
    if send_email:
        emailed = send_email_report(report, templates_dir=str(BASE_DIR / "templates"))

    _, _, active_model = resolve_llm_config(llm_base_url, llm_api_key, llm_model)
    return {
        "submission_id": submission_id,
        "ocr_engine": ocr.active_engine,
        "mode": "dry_run" if use_dry else f"llm:{active_model}",
        "emailed": emailed,
        "report": report.model_dump(),
    }


@app.get("/api/results")
def api_list_results(exam_id: Optional[str] = None) -> List[Dict[str, Any]]:
    return list_results(exam_id=exam_id)


@app.get("/api/results/{submission_id}/html", response_class=HTMLResponse)
def api_result_html(submission_id: str) -> HTMLResponse:
    report = get_submission_report(submission_id)
    if not report:
        raise HTTPException(status_code=404, detail="Submission not found.")
    html = render_email_html(report, templates_dir=str(BASE_DIR / "templates"))
    return HTMLResponse(html)


@app.get("/api/exams/{exam_id}/export-csv")
def api_export_csv(exam_id: str) -> StreamingResponse:
    rows = list_results(exam_id=exam_id)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        ["Submission ID", "Student ID", "Student Name", "Email", "Awarded", "Max", "Percentage", "Review Questions", "Python Graded", "LLM Calls"]
    )
    for r in rows:
        writer.writerow(
            [
                r["submission_id"],
                r["student_id"],
                r["student_name"],
                r["student_email"],
                r["total_awarded"],
                r["total_max"],
                f"{r['percentage']}%",
                ", ".join(r["wrong_or_partial_questions"]),
                r["python_graded_count"],
                r["llm_calls_used"],
            ]
        )
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{exam_id}_scores.csv"'},
    )