"""Unit tests for multi-language alignment, objective Python grading, and HTML email rendering."""

import json
import unittest
from pathlib import Path

from backend.aligner import normalize_q_label, rearrange_to_exam_pattern
from backend.grader import evaluate_aligned_sheet
from backend.mailer import render_email_html
from backend.schemas import ExamKey, OCRLine


class TestExamEvaluatorPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        raw = Path("sample_data/exam_a_key.json").read_text(encoding="utf-8")
        cls.exam_key = ExamKey.model_validate_json(raw)

    def test_multilingual_label_normalization(self) -> None:
        valid = ["Q1", "Q2", "Q3", "Q4", "Q5"]
        self.assertEqual(normalize_q_label("Q1: B", valid), ("Q1", "B"))
        self.assertEqual(normalize_q_label("Ql:A", valid), ("Q1", "A"))
        self.assertEqual(normalize_q_label("வினா 2: False", valid), ("Q2", "False"))
        self.assertEqual(normalize_q_label("प्रश्न 3. 50 N", valid), ("Q3", "50 N"))
        self.assertEqual(normalize_q_label("4) Photosynthesis", valid), ("Q4", "Photosynthesis"))

    def test_out_of_order_and_multipage_merge(self) -> None:
        lines = [
            OCRLine(text="Name: Test Student", confidence=0.95, page_no=1),
            OCRLine(text="Q4: Plants take carbon dioxide and water", confidence=0.92, page_no=1),
            OCRLine(text="Q1: B", confidence=0.96, page_no=1),
            OCRLine(text="Q4: using sunlight, chlorophyll to make glucose and oxygen.", confidence=0.91, page_no=2),
            OCRLine(text="Q3: 50", confidence=0.93, page_no=2),
        ]
        sheet = rearrange_to_exam_pattern(
            lines, self.exam_key, "S1", "Test Student", "test@school.edu"
        )
        self.assertEqual(list(sheet.aligned_answers.keys()), ["Q1", "Q2", "Q3", "Q4", "Q5"])
        self.assertEqual(sheet.aligned_answers["Q1"].status, "ATTEMPTED")
        self.assertEqual(sheet.aligned_answers["Q2"].status, "NOT_ATTEMPTED")
        self.assertEqual(sheet.aligned_answers["Q4"].source_pages, [1, 2])

        report = evaluate_aligned_sheet(self.exam_key, sheet, dry_run=True)
        # Q1=2, Q2=0 (unattempted), Q3=3.5 (missing 'N'), Q4=6, Q5=0 (unattempted) -> 11.5
        self.assertEqual(report.total_awarded, 11.5)
        self.assertEqual(report.python_graded_count, 2)
        self.assertEqual(report.llm_calls_used, 0)

        html = render_email_html(report)
        self.assertIn("Pinpointed Mistakes to Review", html)
        self.assertIn("Q3", html)


if __name__ == "__main__":
    unittest.main()
