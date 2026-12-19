"""Dynamic answer key parser: turns ANY uploaded .json, .csv, .txt, .pdf, or image into ExamKey questions."""

from __future__ import annotations

import csv
import io
import json
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from .llm_client import chat_json, is_llm_configured
from .ocr_engine import HybridOCREngine
from .schemas import QuestionKey, RubricCriterion


def _import_pymupdf():
    try:
        import pymupdf  # type: ignore

        return pymupdf
    except ImportError:
        import fitz  # type: ignore

        return fitz


def _extract_raw_text_from_file(file_path: str, lang: str = "en") -> str:
    p = Path(file_path)
    ext = p.suffix.lower()
    if ext in (".txt", ".md"):
        return p.read_text(encoding="utf-8", errors="ignore")
    if ext == ".pdf":
        pymupdf = _import_pymupdf()
        doc = pymupdf.open(str(p))
        text = "\n".join(page.get_text("text") for page in doc).strip()
        if text:
            return text

        ocr = HybridOCREngine(lang=lang)
        ocr_lines: List[str] = []
        with tempfile.TemporaryDirectory() as tmpdir:
            mat = pymupdf.Matrix(200 / 72.0, 200 / 72.0)
            for idx, page in enumerate(doc, start=1):
                pix = page.get_pixmap(matrix=mat, colorspace=pymupdf.csRGB)
                img_path = Path(tmpdir) / f"key_p{idx}.png"
                pix.save(str(img_path))
                lines = ocr.extract_page(str(img_path), page_no=idx, student_id="KEY_PARSE")
                ocr_lines.extend(l.text for l in lines)
        return "\n".join(ocr_lines).strip()
    if ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        ocr = HybridOCREngine(lang=lang)
        lines = ocr.extract_page(str(p), page_no=1, student_id="KEY_PARSE")
        return "\n".join(l.text for l in lines)
    raise ValueError(f"Unsupported answer key file format: {ext}")


def _guess_q_type(expected: str) -> str:
    e = expected.strip()
    if re.fullmatch(r"\(?[A-Da-d]\)?", e):
        return "mcq"
    if e.lower() in ("true", "false"):
        return "true_false"
    if re.fullmatch(r"[-+]?\d+(?:\.\d+)?(?:\s*[a-zA-Z/%^2]+)?", e):
        return "numerical"
    if len(e.split()) <= 18:
        return "short_answer"
    return "descriptive"


def _build_question_dict(q_no: str, q_type: str, max_marks: float, prompt: str, expected: str) -> Dict[str, Any]:
    rubric = []
    if q_type in ("short_answer", "descriptive"):
        kws = [w for w in re.findall(r"[a-zA-Z0-9]+", expected.lower()) if len(w) > 4][:6]
        rubric.append(
            RubricCriterion(
                criterion=f"Covers expected concepts for {q_no}",
                marks=max_marks,
                keywords=list(dict.fromkeys(kws)),
            ).model_dump()
        )
    return QuestionKey(
        q_no=q_no,
        q_type=q_type,  # type: ignore[arg-type]
        max_marks=max_marks,
        prompt=prompt,
        expected_answer=expected,
        rubric=rubric,
    ).model_dump()


def parse_table_style_text(text: str) -> List[Dict[str, Any]]:
    """Bulletproof parser for MCQ tables like Q.No. | A / Answer text | Marks (raw or layout)."""
    skip_exact = {"q. no.", "q.no.", "correct answer & concept reference", "marks", "mark"}
    lines: List[str] = []
    for raw_ln in text.replace("\r\n", "\n").replace("\r", "\n").splitlines():
        ln = raw_ln.strip()
        if not ln or ln.lower() in skip_exact:
            continue
        if ln.lower().startswith("teacher's reference copy"):
            break
        lines.append(ln)

    cleaned = "\n".join(lines)
    row_re = re.compile(
        r"(?:^|\n)(\d{1,3})\s+([A-D])\s*/\s*(.+?)(?=\n\d{1,3}\s+[A-D]\s*/|\Z)",
        re.DOTALL | re.IGNORECASE,
    )
    questions: List[Dict[str, Any]] = []
    for m in row_re.finditer(cleaned):
        q_no = f"Q{m.group(1)}"
        choice = m.group(2).upper()
        body_lines = [b.strip() for b in m.group(3).splitlines() if b.strip()]
        label = body_lines[0] if body_lines else ""

        max_marks = 1.0
        same_line_m = re.match(r"^(.*?)\s{2,}(\d+(?:\.\d+)?)$", label)
        if same_line_m:
            label = same_line_m.group(1).strip()
            max_marks = float(same_line_m.group(2))

        topic_parts: List[str] = []
        for bl in body_lines[1:]:
            if re.fullmatch(r"\d+(?:\.\d+)?", bl):
                max_marks = float(bl)
            else:
                topic_parts.append(bl)

        topic = re.sub(r"^Topic\s*:\s*", "", " ".join(topic_parts), flags=re.IGNORECASE).strip()
        prompt = f"{label} — {topic}" if topic else label
        questions.append(_build_question_dict(q_no, "mcq", max_marks, prompt, choice))
    return questions


def parse_csv_key(text: str) -> List[Dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text))
    questions: List[Dict[str, Any]] = []
    valid_types = {"mcq", "true_false", "numerical", "exact_match", "short_answer", "descriptive"}
    for idx, row in enumerate(reader, start=1):
        norm = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        if not any(norm.values()):
            continue
        q_no = norm.get("q_no") or f"Q{idx}"
        expected = norm.get("expected_answer") or norm.get("answer") or ""
        raw_type = (norm.get("q_type") or "").lower()
        q_type = raw_type if raw_type in valid_types else _guess_q_type(expected)
        try:
            max_marks = float(norm.get("max_marks") or norm.get("marks") or 2)
            if max_marks <= 0:
                max_marks = 2.0
        except ValueError:
            max_marks = 2.0
        prompt = norm.get("prompt") or norm.get("question") or f"Question {q_no}"
        kw_raw = norm.get("keywords") or ""
        rubric = []
        if kw_raw and q_type in ("short_answer", "descriptive"):
            kws = [k.strip() for k in re.split(r"[;|,]", kw_raw) if k.strip()]
            rubric.append(
                RubricCriterion(
                    criterion=f"Key concepts for {q_no}",
                    marks=max_marks,
                    keywords=kws,
                ).model_dump()
            )
        questions.append(
            QuestionKey(
                q_no=q_no,
                q_type=q_type,  # type: ignore[arg-type]
                max_marks=max_marks,
                prompt=prompt,
                expected_answer=expected,
                rubric=rubric,
            ).model_dump()
        )
    return questions


def parse_text_key_regex(text: str) -> List[Dict[str, Any]]:
    """Parse MCQ tables OR descriptive/rubric answer keys without splitting on 1./2./3. sub-bullets."""
    table_qs = parse_table_style_text(text)
    if len(table_qs) >= 2:
        return table_qs

    clean = text.replace("\r\n", "\n").replace("\r", "\n")

    explicit_re = re.compile(
        r"^(?:Question|Que|Q\.?)\s*([0-9]+[a-zA-Z]?)\s*(?:[\(\[]\s*(\d+(?:\.\d+)?)\s*(?:m|marks?)?\s*[\)\]])?\s*[:\.\-]?\s*",
        re.IGNORECASE | re.MULTILINE,
    )
    fallback_re = re.compile(
        r"^([0-9]+[a-zA-Z]?)\s*[\)\.]\s*(?:[\(\[]\s*(\d+(?:\.\d+)?)\s*(?:m|marks?)?\s*[\)\]])?\s*",
        re.IGNORECASE | re.MULTILINE,
    )

    matches = list(explicit_re.finditer(clean))
    if not matches:
        matches = list(fallback_re.finditer(clean))

    questions: List[Dict[str, Any]] = []
    seen_q_nos = set()

    for i, m in enumerate(matches):
        q_no = f"Q{m.group(1).strip().upper()}"
        start = m.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(clean)
        body = clean[start:end].strip()
        if not body:
            continue

        max_marks = float(m.group(2)) if m.group(2) else 2.0
        if not m.group(2):
            mm = re.search(
                r"(?:Evaluation Criteria.*?)(\d+(?:\.\d+)?)\s*(?:marks?|m)\b",
                body,
                re.IGNORECASE | re.DOTALL,
            )
            if not mm:
                mm = re.search(r"(\d+(?:\.\d+)?)\s*(?:marks?|m)\b", body, re.IGNORECASE)
            if mm:
                max_marks = float(mm.group(1))

        ans_split = re.split(
            r"(?:\||\n)\s*(?:Expected\s+Answer(?:\s+Points)?|Ans(?:wer)?|Key|Solution)\s*[:\-]\s*",
            body,
            maxsplit=1,
            flags=re.IGNORECASE,
        )
        if len(ans_split) == 2:
            prompt, expected = ans_split[0].strip(), ans_split[1].strip()
        else:
            prompt, expected = f"Question {q_no}", body

        base_q = q_no
        counter = 2
        while q_no in seen_q_nos:
            q_no = f"{base_q}_{counter}"
            counter += 1
        seen_q_nos.add(q_no)

        questions.append(_build_question_dict(q_no, _guess_q_type(expected), max_marks, prompt, expected))
    return questions


def parse_text_key_llm(
    text: str,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    prompt = f"""Extract all questions and expected answers from this answer key text into valid JSON.
Return ONLY JSON:
{{"questions": [{{"q_no": "Q1", "q_type": "mcq | true_false | numerical | exact_match | short_answer | descriptive", "max_marks": 1, "prompt": "...", "expected_answer": "...", "rubric": []}}]}}

Answer Key Text:
{text}
"""
    data = chat_json(
        prompt=prompt,
        max_tokens=4096,
        timeout=60.0,
        base_url=llm_base_url,
        api_key=llm_api_key,
        model=llm_model,
    )
    return data.get("questions", [])


def parse_answer_key_file(
    file_path: str,
    lang: str = "en",
    use_groq: bool = False,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> List[Dict[str, Any]]:
    ext = Path(file_path).suffix.lower()
    if ext == ".json":
        raw = json.loads(Path(file_path).read_text(encoding="utf-8"))
        return raw.get("questions", raw if isinstance(raw, list) else [])
    if ext == ".csv":
        return parse_csv_key(Path(file_path).read_text(encoding="utf-8", errors="ignore"))

    raw_text = _extract_raw_text_from_file(file_path, lang=lang)
    if use_groq and is_llm_configured(llm_base_url, llm_api_key, llm_model):
        return parse_text_key_llm(
            raw_text,
            llm_base_url=llm_base_url,
            llm_api_key=llm_api_key,
            llm_model=llm_model,
        )
    return parse_text_key_regex(raw_text)