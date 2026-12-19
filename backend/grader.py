"""3-lane cost-saving rubric grader:

- Lane 1 (0 LLM tokens): Pure Python checks for mcq, true_false, exact_match, numerical.
- Lane 2 (Dynamic BYOM text LLM): Evaluates descriptive/short answers against checklist rubric
  with built-in tolerance for handwritten cursive OCR typos, timeouts, and dry-run fallback.
- Lane 3 (Human / Vision flag): Any question with low-confidence OCR crops is flagged for review.
"""

from __future__ import annotations

import json
import re
import time
from typing import List, Optional

from .llm_client import chat_json
from .schemas import (
    AlignedAnswer,
    AlignedSheet,
    CriterionScore,
    ExamKey,
    QuestionEval,
    QuestionKey,
    StudentReport,
)


def _extract_first_number(text: str) -> Optional[float]:
    m = re.search(r"[-+]?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group(0)) if m else None


def _extract_mcq_choice(text: str) -> str:
    cleaned = text.strip().upper()
    m = re.match(r"^\(?([A-D])\)?(?:[\s\.\):-]|$)", cleaned)
    if m:
        return m.group(1)
    m2 = re.search(r"\b(?:OPTION|ANS(?:WER)?)\s*[:\-]?\s*\(?([A-D])\)?\b", cleaned)
    if m2:
        return m2.group(1)
    return cleaned[:1] if cleaned and cleaned[0] in "ABCD" else cleaned


def grade_objective_python(q: QuestionKey, ans: AlignedAnswer) -> QuestionEval:
    """Lane 1: Grade MCQ, True/False, exact match, and numerical answers in Python (0 LLM calls)."""
    student_raw = ans.text.strip()
    expected = q.expected_answer.strip()

    if q.q_type == "mcq":
        got = _extract_mcq_choice(student_raw)
        exp = _extract_mcq_choice(expected)
        correct = got == exp
        mistake = "" if correct else f"Selected '{got or student_raw}', expected '{exp}'."
        fix = "" if correct else f"Review the concept behind Option {exp}."
    elif q.q_type == "true_false":
        got_tf = "true" if "true" in student_raw.lower() else ("false" if "false" in student_raw.lower() else student_raw.lower())
        exp_tf = expected.lower()
        correct = got_tf == exp_tf
        mistake = "" if correct else f"Wrote '{student_raw}', expected '{expected}'."
        fix = "" if correct else f"The correct statement is {expected}."
    elif q.q_type == "numerical":
        got_num = _extract_first_number(student_raw)
        exp_num = _extract_first_number(expected)
        correct = (
            got_num is not None
            and exp_num is not None
            and abs(got_num - exp_num) <= q.tolerance
        )
        unit_match = re.search(r"[a-zA-Z/%^2]+$", expected)
        unit_note = ""
        if correct and unit_match:
            exp_unit = unit_match.group(0).lower()
            if exp_unit not in student_raw.lower():
                unit_note = f" (Missing unit '{unit_match.group(0)}')"
        if correct and not unit_note:
            mistake, fix = "", ""
        elif correct and unit_note:
            return QuestionEval(
                q_no=q.q_no,
                q_type=q.q_type,
                status="PARTIAL",
                awarded_marks=round(max(0.0, q.max_marks - 0.5), 2),
                max_marks=q.max_marks,
                student_answer=student_raw,
                expected_answer=expected,
                graded_by="python",
                mistake_summary=f"Numeric value is correct, but unit '{unit_match.group(0)}' is missing.",
                fix_suggestion=f"Always include units (here: {expected}).",
                needs_human_review=ans.needs_review,
            )
        else:
            mistake = f"Calculated '{student_raw}', expected '{expected}'."
            fix = f"Double-check formula substitution and arithmetic to reach {expected}."
    else:
        correct = student_raw.lower() == expected.lower()
        mistake = "" if correct else f"Wrote '{student_raw}', expected '{expected}'."
        fix = "" if correct else f"Expected exact value: {expected}."

    return QuestionEval(
        q_no=q.q_no,
        q_type=q.q_type,
        status="CORRECT" if correct else "WRONG",
        awarded_marks=q.max_marks if correct else 0.0,
        max_marks=q.max_marks,
        student_answer=student_raw,
        expected_answer=expected,
        graded_by="python",
        mistake_summary=mistake,
        fix_suggestion=fix,
        needs_human_review=ans.needs_review,
    )


def grade_descriptive_dry_run(q: QuestionKey, ans: AlignedAnswer) -> QuestionEval:
    """Offline rubric dry-run scorer so the full pipeline runs without an API key."""
    text_lower = ans.text.lower()
    criteria_scores: List[CriterionScore] = []
    missing_items: List[str] = []
    total = 0.0

    if not q.rubric:
        tokens = [w for w in re.findall(r"[a-zA-Z0-9]+", q.expected_answer.lower()) if len(w) > 3]
        hits = sum(1 for w in set(tokens) if w in text_lower)
        ratio = hits / max(1, len(set(tokens)))
        awarded = round(q.max_marks * min(1.0, ratio * 1.25), 2)
        total = awarded
        if ratio < 0.7:
            missing_items.append("Key terms from the expected answer are missing.")
    else:
        for crit in q.rubric:
            kws = [k.lower() for k in crit.keywords]
            if not kws:
                kws = [w for w in re.findall(r"[a-zA-Z0-9]+", crit.criterion.lower()) if len(w) > 3]
            matched = [k for k in kws if k in text_lower]
            if crit.match_mode == "any":
                ratio = 1.0 if matched else 0.0
            else:
                ratio = len(matched) / max(1, len(kws))
            if ratio >= 0.7:
                awarded = crit.marks
                reason = f"Covered ({', '.join(matched)})"
            elif ratio > 0:
                awarded = round(crit.marks * 0.5, 2)
                missing = [k for k in kws if k not in text_lower]
                reason = f"Partial: missing {', '.join(missing)}"
                missing_items.append(f"{crit.criterion}: missing {', '.join(missing)}")
            else:
                awarded = 0.0
                reason = f"Missing expected points ({', '.join(kws)})"
                missing_items.append(f"{crit.criterion}: not addressed")
            total += awarded
            criteria_scores.append(
                CriterionScore(
                    criterion=crit.criterion,
                    awarded=awarded,
                    max_marks=crit.marks,
                    reason=reason,
                )
            )

    total = round(min(q.max_marks, max(0.0, total)), 2)
    status = "CORRECT" if total >= q.max_marks else ("PARTIAL" if total > 0 else "WRONG")
    mistake = "; ".join(missing_items) if missing_items else ""
    fix = "Include all rubric concepts and show complete steps." if missing_items else ""

    return QuestionEval(
        q_no=q.q_no,
        q_type=q.q_type,
        status=status,
        awarded_marks=total,
        max_marks=q.max_marks,
        student_answer=ans.text.strip(),
        expected_answer=q.expected_answer,
        graded_by="dry_run_rubric",
        mistake_summary=mistake,
        fix_suggestion=fix,
        criteria_scores=criteria_scores,
        needs_human_review=ans.needs_review,
    )


def grade_descriptive_llm(
    q: QuestionKey,
    ans: AlignedAnswer,
    feedback_lang: str = "en",
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
) -> QuestionEval:
    """Lane 2: Call any OpenAI-compatible dynamic LLM with OCR typo tolerance."""
    rubric_payload = [c.model_dump() for c in q.rubric] if q.rubric else [
        {"criterion": "Correctness & completeness", "marks": q.max_marks}
    ]
    prompt = f"""You are an impartial, experienced exam grader. Grade the student's answer strictly against the rubric.

IMPORTANT — HANDWRITTEN OCR TOLERANCE:
The student answer below was extracted by OCR from a handwritten exam booklet, so it WILL contain
character-level OCR errors (examples: "toraff"/"torabt" -> "tariff", "kuA" -> "kVA", "pormises" -> "premises",
"stemand" -> "demand", "pouit" -> "part", "dectsreal" -> "electrical", "reartive" -> "reactive", "x02" -> "CO2").
Mentally reconstruct the intended technical word from context BEFORE grading.
- DO NOT deduct marks for OCR spelling mistakes or garbled characters.
- DO deduct marks if a required technical concept, formula, unit, or sub-part is genuinely missing or wrong.
- Set "needs_human_review": true ONLY if the OCR text is genuinely too corrupted to judge confidently.

Write mistake_summary and fix_suggestion in language code: {feedback_lang}.
Do NOT invent extra marks. Return ONLY valid JSON matching this schema:
{{
  "criteria_scores": [
    {{"criterion": "...", "awarded": 0.0, "max_marks": 0.0, "reason": "..."}}
  ],
  "mistake_summary": "short pinpoint of what was conceptually wrong or missing (empty if full marks)",
  "fix_suggestion": "brief tip to improve (empty if full marks)",
  "needs_human_review": false
}}

Question ({q.q_no}, max {q.max_marks} marks): {q.prompt}
Expected Answer: {q.expected_answer}
Rubric: {json.dumps(rubric_payload, ensure_ascii=False)}
Student Answer (raw OCR): {ans.text}
"""
    t0 = time.time()
    print(f"[grader] Calling dynamic LLM for {q.q_no}...", flush=True)
    try:
        data = chat_json(
            prompt=prompt,
            max_tokens=2048,
            timeout=60.0,
            base_url=llm_base_url,
            api_key=llm_api_key,
            model=llm_model,
        )
        print(f"[grader] {q.q_no} graded in {time.time() - t0:.1f}s", flush=True)
    except Exception as exc:
        print(f"[grader] {q.q_no} LLM failed ({exc}); using dry-run fallback.", flush=True)
        fallback = grade_descriptive_dry_run(q, ans)
        fallback.needs_human_review = True
        return fallback

    # Always cap & sum marks in Python—never trust an LLM to add totals!
    criteria_scores: List[CriterionScore] = []
    total = 0.0
    for item in data.get("criteria_scores", []):
        max_m = float(item.get("max_marks", 0.0))
        awd = max(0.0, min(max_m, float(item.get("awarded", 0.0))))
        total += awd
        criteria_scores.append(
            CriterionScore(
                criterion=str(item.get("criterion", "")),
                awarded=round(awd, 2),
                max_marks=round(max_m, 2),
                reason=str(item.get("reason", "")),
            )
        )

    total = round(min(q.max_marks, max(0.0, total)), 2)
    status = "CORRECT" if total >= q.max_marks else ("PARTIAL" if total > 0 else "WRONG")
    return QuestionEval(
        q_no=q.q_no,
        q_type=q.q_type,
        status=status,
        awarded_marks=total,
        max_marks=q.max_marks,
        student_answer=ans.text.strip(),
        expected_answer=q.expected_answer,
        graded_by="groq_llm",
        mistake_summary=str(data.get("mistake_summary", "")),
        fix_suggestion=str(data.get("fix_suggestion", "")),
        criteria_scores=criteria_scores,
        needs_human_review=bool(data.get("needs_human_review", False)) or ans.needs_review,
    )


def evaluate_aligned_sheet(
    exam_key: ExamKey,
    sheet: AlignedSheet,
    dry_run: bool = False,
    feedback_lang: str = "en",
    llm_base_url: Optional[str] = None,
    llm_api_key: Optional[str] = None,
    llm_model: Optional[str] = None,
    call_delay_seconds: float = 3.0,
) -> StudentReport:
    """Evaluate every question in Exam A's exact order and sum totals in Python."""
    evals: List[QuestionEval] = []
    llm_calls = 0
    python_count = 0

    for q in exam_key.questions:
        ans = sheet.aligned_answers.get(q.q_no)
        if not ans or ans.status == "NOT_ATTEMPTED" or not ans.text.strip():
            evals.append(
                QuestionEval(
                    q_no=q.q_no,
                    q_type=q.q_type,
                    status="NOT_ATTEMPTED",
                    awarded_marks=0.0,
                    max_marks=q.max_marks,
                    student_answer="",
                    expected_answer=q.expected_answer,
                    graded_by="system",
                    mistake_summary="No answer found in the submitted sheets.",
                    fix_suggestion="Attempt every question in the exam.",
                )
            )
            continue

        if q.q_type in ("mcq", "true_false", "numerical", "exact_match"):
            evals.append(grade_objective_python(q, ans))
            python_count += 1
        else:
            if dry_run:
                evals.append(grade_descriptive_dry_run(q, ans))
            else:
                if llm_calls > 0 and call_delay_seconds > 0:
                    time.sleep(call_delay_seconds)
                result = grade_descriptive_llm(
                    q,
                    ans,
                    feedback_lang=feedback_lang,
                    llm_base_url=llm_base_url,
                    llm_api_key=llm_api_key,
                    llm_model=llm_model,
                )
                evals.append(result)
                if result.graded_by == "groq_llm":
                    llm_calls += 1

    total_awarded = round(sum(e.awarded_marks for e in evals), 2)
    total_max = round(sum(e.max_marks for e in evals), 2)
    pct = round((total_awarded / total_max) * 100.0, 1) if total_max > 0 else 0.0
    wrong_or_partial = [e.q_no for e in evals if e.status in ("WRONG", "PARTIAL", "NOT_ATTEMPTED")]
    review_flags = [e.q_no for e in evals if e.needs_human_review]

    return StudentReport(
        exam_id=exam_key.exam_id,
        exam_title=exam_key.title,
        student_id=sheet.student_id,
        student_name=sheet.student_name,
        student_email=sheet.student_email,
        total_awarded=total_awarded,
        total_max=total_max,
        percentage=pct,
        wrong_or_partial_questions=wrong_or_partial,
        review_flags=review_flags,
        llm_calls_used=llm_calls,
        python_graded_count=python_count,
        question_evaluations=evals,
    )