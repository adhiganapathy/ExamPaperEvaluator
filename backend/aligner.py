"""Hybrid multi-language answer re-arranger:
1. Fast 0-token regex aligner for clean Q1..Qn, Tamil/Hindi labels, and table rows.
2. Automatic 1-call dynamic LLM line-range aligner for handwritten booklets using
   Roman numerals (i, ii, iii), topic headings, or out-of-order pages.
   The LLM returns ONLY [start_line, end_line] indices (~100 tokens total — never
   truncates!), and Python slices the exact verbatim OCR lines.
"""

from __future__ import annotations

import json
import re
import time
from typing import Dict, List, Optional, Tuple

from .llm_client import chat_json, is_llm_configured
from .schemas import AlignedAnswer, AlignedSheet, ExamKey, ExtractedBlock, OCRLine

_QUESTION_HEADER_PATTERNS = [
    re.compile(
        r"^\s*(?:[QO0](?:uestion)?|Ans(?:wer)?|Que|विना|வினா|प्रश्न|ప్రశ్న|ಪ್ರಶ್ನೆ|ചോദ്യം)"
        r"[\s\.:#-]*([0-9Il]+)(?:\s*\(([a-zA-Z0-9]+)\))?[\s\.\):\-#]*",
        re.IGNORECASE | re.UNICODE,
    ),
    re.compile(
        r"^\s*([0-9]+)\s*[\)\.:-]\s*",
        re.UNICODE,
    ),
    re.compile(
        r"^\s*([0-9]{1,3})(?:\s+(?=[a-dA-D][\)\.]|\[Unanswered\])|$)",
        re.UNICODE,
    ),
]

_HEADER_METADATA_RE = re.compile(
    r"^\s*(name|roll\s*no|student(?:\s+name|\s+answer|\s+response)?|exam\s*[a-z0-9]|date|subject|class|page\s*\d|q\.?\s*no\.?|total\s+questions|candidate\s+responses|end\s+of\s+student|cbse\s+class|scanned\s+with\s+camscanner)\b",
    re.IGNORECASE,
)

_UNANSWERED_RE = re.compile(
    r"^\s*\[?\s*(?:unanswered|not\s+answered|not\s+attempted|blank|skipped|n/?a|-+)\s*\]?\s*$",
    re.IGNORECASE,
)


def normalize_q_label(line: str, valid_q_nos: List[str]) -> Tuple[Optional[str], str]:
    """Detect if a line starts a new question answer and return (canonical_q_no, remainder)."""
    valid_set = {q.upper() for q in valid_q_nos}
    for pattern in _QUESTION_HEADER_PATTERNS:
        m = pattern.match(line)
        if not m:
            continue
        raw_num = m.group(1)
        num = raw_num.replace("I", "1").replace("l", "1")
        sub = m.group(2) if m.lastindex and m.lastindex >= 2 and m.group(2) else None
        candidate = f"Q{num}{sub.lower()}" if sub else f"Q{num}"
        if candidate.upper() in valid_set:
            remainder = line[m.end() :].strip()
            canonical = next(q for q in valid_q_nos if q.upper() == candidate.upper())
            return canonical, remainder
    return None, line.strip()


def group_lines_into_blocks(
    ocr_lines: List[OCRLine],
    exam_key: ExamKey,
    confidence_threshold: float = 0.75,
) -> List[ExtractedBlock]:
    """Group OCR lines across all pages into per-question ExtractedBlock objects."""
    valid_q_nos = [q.q_no for q in exam_key.questions]
    blocks: List[ExtractedBlock] = []
    current_q: Optional[str] = None
    current_raw_label: Optional[str] = None
    current_texts: List[str] = []
    current_pages: List[int] = []
    current_confs: List[float] = []
    current_crops: List[str] = []

    def flush() -> None:
        if not current_texts and not current_q:
            return
        avg_conf = sum(current_confs) / len(current_confs) if current_confs else 1.0
        blocks.append(
            ExtractedBlock(
                raw_label=current_raw_label,
                canonical_q_no=current_q,
                text="\n".join(t for t in current_texts if t).strip(),
                source_pages=sorted(set(current_pages)),
                avg_confidence=round(avg_conf, 3),
                needs_review=(avg_conf < confidence_threshold) or bool(current_crops),
                vision_crops=list(dict.fromkeys(current_crops)),
            )
        )

    for line in ocr_lines:
        raw = line.text.strip()
        if not raw:
            continue
        if _HEADER_METADATA_RE.match(raw):
            continue
        q_no, remainder = normalize_q_label(raw, valid_q_nos)
        if q_no is not None:
            flush()
            current_q = q_no
            current_raw_label = raw[:24]
            if remainder and not _UNANSWERED_RE.match(remainder):
                current_texts = [remainder]
            else:
                current_texts = []
            current_pages = [line.page_no]
            current_confs = [line.confidence]
            current_crops = [line.crop_path] if line.crop_path else []
        else:
            if _UNANSWERED_RE.match(raw):
                continue
            if current_q is None:
                current_raw_label = "UNMAPPED"
            current_texts.append(raw)
            current_pages.append(line.page_no)
            current_confs.append(line.confidence)
            if line.crop_path:
                current_crops.append(line.crop_path)

    flush()
    return blocks


def _should_use_llm_aligner(
    sheet: AlignedSheet,
    exam_key: ExamKey,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> bool:
    """Decide if the fast regex alignment likely missed topic-based or Roman-numeral answers."""
    if not is_llm_configured(llm_base_url, llm_api_key, llm_model):
        return False

    has_descriptive = any(
        q.q_type in ("short_answer", "descriptive") for q in exam_key.questions
    )
    if not has_descriptive:
        return False

    total_q = len(exam_key.questions)
    attempted = [a for a in sheet.aligned_answers.values() if a.status == "ATTEMPTED" and a.text.strip()]
    unmapped_chars = sum(len(b.text.strip()) for b in sheet.unmapped_blocks)

    if total_q >= 2 and len(attempted) <= 1:
        return True
    if unmapped_chars >= 120:
        return True
    if total_q >= 3 and len(attempted) < max(2, total_q // 2):
        max_len = max((len(a.text) for a in attempted), default=0)
        if max_len >= 500:
            return True

    return False


def _normalize_ranges(raw_entry, max_line: int) -> List[Tuple[int, int]]:
    """Accept [[1, 8], [14, 20]] OR [1, 8] and clamp safely to [1, max_line]."""
    if not isinstance(raw_entry, list) or not raw_entry:
        return []
    if all(isinstance(x, (int, float)) or (isinstance(x, str) and x.isdigit()) for x in raw_entry):
        if len(raw_entry) == 2:
            a, b = int(raw_entry[0]), int(raw_entry[1])
            lo, hi = max(1, min(a, b)), min(max_line, max(a, b))
            return [(lo, hi)] if lo <= hi else []
        return []
    pairs: List[Tuple[int, int]] = []
    for item in raw_entry:
        if isinstance(item, list) and len(item) == 2:
            try:
                a, b = int(item[0]), int(item[1])
            except (TypeError, ValueError):
                continue
            lo, hi = max(1, min(a, b)), min(max_line, max(a, b))
            if lo <= hi:
                pairs.append((lo, hi))
    return pairs


def align_with_llm(
    ocr_lines: List[OCRLine],
    exam_key: ExamKey,
    student_id: str,
    student_name: str,
    student_email: str,
    confidence_threshold: float = 0.75,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> Optional[AlignedSheet]:
    """Single-call line-index aligner: LLM returns ONLY [start, end] line ranges (~100 tokens),
    and Python slices the exact verbatim OCR lines. Never truncates!
    """
    if not is_llm_configured(llm_base_url, llm_api_key, llm_model) or not ocr_lines:
        return None

    clean_lines: List[OCRLine] = [
        ln for ln in ocr_lines
        if ln.text.strip() and "scanned with camscanner" not in ln.text.lower()
    ]
    if not clean_lines:
        return None

    indexed_transcript = "\n".join(
        f"[{i}] (p{ln.page_no}) {ln.text.strip()}"
        for i, ln in enumerate(clean_lines, start=1)
    )

    questions_spec = [
        {
            "q_no": q.q_no,
            "question": q.prompt[:200],
            "topic_hints": q.expected_answer[:140],
        }
        for q in exam_key.questions
    ]

    prompt = f"""You are an expert exam booklet organizer.
Below is a student's handwritten exam booklet extracted by OCR. Each line is numbered [1] to [{len(clean_lines)}] with its page number (pN).
Students often write answers out of order, use Roman numerals (i, ii, iii) or headings instead of Q1..Qn,
and OCR has cursive spelling typos (e.g., "toraff" -> "tariff", "kuA" -> "kVA", "x02" -> "CO2").

DO NOT copy any text. Return ONLY the line-number ranges [start, end] covering each question by TOPIC.
If an answer is split across two separate locations, include multiple ranges (e.g. [[60, 120], [140, 152]]).
If a question is truly unanswered, return [].
Ignore cover-page metadata (name, roll number, college name, date, signatures).

Return ONLY valid JSON with this exact format:
{{
  "ranges": {{
    {", ".join(f'"{q.q_no}": [[start, end]]' for q in exam_key.questions)}
  }}
}}

Exam Questions:
{json.dumps(questions_spec, ensure_ascii=False)}

Numbered OCR Transcript ({len(clean_lines)} lines):
{indexed_transcript[:24000]}
"""

    t0 = time.time()
    print(f"[aligner] Calling line-index LLM aligner ({len(clean_lines)} lines)...", flush=True)
    data = chat_json(
        prompt=prompt,
        max_tokens=1024,
        timeout=60.0,
        base_url=llm_base_url,
        api_key=llm_api_key,
        model=llm_model,
    )
    print(f"[aligner] LLM returned line ranges in {time.time() - t0:.1f}s", flush=True)

    ranges_map = data.get("ranges", data)
    if not isinstance(ranges_map, dict):
        return None

    aligned: Dict[str, AlignedAnswer] = {}
    coverage_summary: List[str] = []
    for q in exam_key.questions:
        pairs = _normalize_ranges(ranges_map.get(q.q_no, []), len(clean_lines))
        if not pairs:
            aligned[q.q_no] = AlignedAnswer(q_no=q.q_no, status="NOT_ATTEMPTED")
            coverage_summary.append(f"{q.q_no}=NONE")
            continue

        seen_indices: List[int] = []
        for lo, hi in pairs:
            for idx in range(lo, hi + 1):
                if idx not in seen_indices:
                    seen_indices.append(idx)

        sliced = [clean_lines[idx - 1] for idx in seen_indices]
        text = "\n".join(ln.text.strip() for ln in sliced if ln.text.strip()).strip()
        src_pages = sorted({ln.page_no for ln in sliced})
        confs = [ln.confidence for ln in sliced]
        avg_conf = sum(confs) / len(confs) if confs else 0.7
        crops = list(dict.fromkeys(ln.crop_path for ln in sliced if ln.crop_path))

        aligned[q.q_no] = AlignedAnswer(
            q_no=q.q_no,
            status="ATTEMPTED",
            text=text,
            source_pages=src_pages,
            avg_confidence=round(avg_conf, 3),
            needs_review=(avg_conf < confidence_threshold) or bool(crops),
            vision_crops=crops,
        )
        coverage_summary.append(f"{q.q_no}={src_pages}")

    print(f"[aligner] Page map: {', '.join(coverage_summary)}", flush=True)

    return AlignedSheet(
        exam_id=exam_key.exam_id,
        student_id=student_id,
        student_name=student_name,
        student_email=student_email,
        aligned_answers=aligned,
        unmapped_blocks=[],
    )


def rearrange_to_exam_pattern(
    ocr_lines: List[OCRLine],
    exam_key: ExamKey,
    student_id: str,
    student_name: str,
    student_email: str,
    confidence_threshold: float = 0.75,
    use_llm_fallback: bool = True,
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> AlignedSheet:
    """Re-arrange out-of-order, multi-page, and table-based answers into Exam A's exact Q1..Qn order.
    Uses 0-token regex first; automatically falls back to a 1-call dynamic LLM line-index aligner when
    a handwritten descriptive booklet lacks standard Q1..Qn labels.
    """
    blocks = group_lines_into_blocks(ocr_lines, exam_key, confidence_threshold=confidence_threshold)

    merged_texts: Dict[str, List[str]] = {q.q_no: [] for q in exam_key.questions}
    merged_pages: Dict[str, List[int]] = {q.q_no: [] for q in exam_key.questions}
    merged_confs: Dict[str, List[float]] = {q.q_no: [] for q in exam_key.questions}
    merged_crops: Dict[str, List[str]] = {q.q_no: [] for q in exam_key.questions}
    unmapped: List[ExtractedBlock] = []

    for blk in blocks:
        if blk.canonical_q_no and blk.canonical_q_no in merged_texts:
            if blk.text:
                merged_texts[blk.canonical_q_no].append(blk.text)
            merged_pages[blk.canonical_q_no].extend(blk.source_pages)
            merged_confs[blk.canonical_q_no].append(blk.avg_confidence)
            merged_crops[blk.canonical_q_no].extend(blk.vision_crops)
        else:
            unmapped.append(blk)

    aligned: Dict[str, AlignedAnswer] = {}
    for q in exam_key.questions:
        texts = merged_texts[q.q_no]
        if not texts:
            aligned[q.q_no] = AlignedAnswer(q_no=q.q_no, status="NOT_ATTEMPTED")
        else:
            avg_conf = sum(merged_confs[q.q_no]) / len(merged_confs[q.q_no])
            crops = list(dict.fromkeys(merged_crops[q.q_no]))
            aligned[q.q_no] = AlignedAnswer(
                q_no=q.q_no,
                status="ATTEMPTED",
                text="\n".join(texts).strip(),
                source_pages=sorted(set(merged_pages[q.q_no])),
                avg_confidence=round(avg_conf, 3),
                needs_review=(avg_conf < confidence_threshold) or bool(crops),
                vision_crops=crops,
            )

    regex_sheet = AlignedSheet(
        exam_id=exam_key.exam_id,
        student_id=student_id,
        student_name=student_name,
        student_email=student_email,
        aligned_answers=aligned,
        unmapped_blocks=unmapped,
    )

    if use_llm_fallback and _should_use_llm_aligner(
        regex_sheet,
        exam_key,
        llm_base_url=llm_base_url,
        llm_api_key=llm_api_key,
        llm_model=llm_model,
    ):
        try:
            llm_sheet = align_with_llm(
                ocr_lines=ocr_lines,
                exam_key=exam_key,
                student_id=student_id,
                student_name=student_name,
                student_email=student_email,
                confidence_threshold=confidence_threshold,
                llm_base_url=llm_base_url,
                llm_api_key=llm_api_key,
                llm_model=llm_model,
            )
            if llm_sheet is not None:
                regex_count = sum(1 for a in regex_sheet.aligned_answers.values() if a.status == "ATTEMPTED")
                llm_count = sum(1 for a in llm_sheet.aligned_answers.values() if a.status == "ATTEMPTED")
                if llm_count >= regex_count and llm_count > 0:
                    print(f"[aligner] Using dynamic LLM alignment ({llm_count}/{len(exam_key.questions)} mapped)", flush=True)
                    return llm_sheet
        except Exception as exc:
            print(f"[aligner] Dynamic LLM fallback skipped ({exc}); using regex alignment.", flush=True)

    return regex_sheet