"""Pydantic data models for Exam Keys, OCR extraction, alignment, and grading."""

from __future__ import annotations

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field


QuestionType = Literal["mcq", "true_false", "numerical", "exact_match", "short_answer", "descriptive"]
AnswerStatus = Literal["ATTEMPTED", "NOT_ATTEMPTED"]
EvalStatus = Literal["CORRECT", "PARTIAL", "WRONG", "NOT_ATTEMPTED", "NEEDS_REVIEW"]


class RubricCriterion(BaseModel):
    criterion: str
    marks: float = Field(gt=0)
    keywords: List[str] = Field(default_factory=list)
    match_mode: Literal["all", "any"] = "all"


class QuestionKey(BaseModel):
    q_no: str  # Canonical ID, e.g. "Q1", "Q2", "Q3"
    q_type: QuestionType
    max_marks: float = Field(gt=0)
    prompt: str
    expected_answer: str
    tolerance: float = 0.01  # Used for numerical questions
    rubric: List[RubricCriterion] = Field(default_factory=list)


class ExamKey(BaseModel):
    exam_id: str
    title: str
    language: str = "en"
    total_marks: float
    questions: List[QuestionKey]


class OCRLine(BaseModel):
    text: str
    confidence: float = Field(ge=0.0, le=1.0)
    bbox: List[List[float]] = Field(default_factory=list)
    page_no: int
    routed_to_vision: bool = False
    crop_path: Optional[str] = None


class ExtractedBlock(BaseModel):
    raw_label: Optional[str] = None
    canonical_q_no: Optional[str] = None
    text: str
    source_pages: List[int] = Field(default_factory=list)
    avg_confidence: float = 1.0
    needs_review: bool = False
    vision_crops: List[str] = Field(default_factory=list)


class AlignedAnswer(BaseModel):
    q_no: str
    status: AnswerStatus
    text: str = ""
    source_pages: List[int] = Field(default_factory=list)
    avg_confidence: float = 1.0
    needs_review: bool = False
    vision_crops: List[str] = Field(default_factory=list)


class AlignedSheet(BaseModel):
    exam_id: str
    student_id: str
    student_name: str
    student_email: str
    aligned_answers: Dict[str, AlignedAnswer]
    unmapped_blocks: List[ExtractedBlock] = Field(default_factory=list)


class CriterionScore(BaseModel):
    criterion: str
    awarded: float
    max_marks: float
    reason: str


class QuestionEval(BaseModel):
    q_no: str
    q_type: QuestionType
    status: EvalStatus
    awarded_marks: float
    max_marks: float
    student_answer: str
    expected_answer: str
    graded_by: Literal["python", "groq_llm", "dry_run_rubric", "system"]
    mistake_summary: str = ""
    fix_suggestion: str = ""
    criteria_scores: List[CriterionScore] = Field(default_factory=list)
    needs_human_review: bool = False


class StudentReport(BaseModel):
    exam_id: str
    exam_title: str
    student_id: str
    student_name: str
    student_email: str
    total_awarded: float
    total_max: float
    percentage: float
    wrong_or_partial_questions: List[str]
    review_flags: List[str]
    llm_calls_used: int
    python_graded_count: int
    question_evaluations: List[QuestionEval]
