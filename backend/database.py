"""SQLite persistence layer for dynamic multi-exam keys, student submissions, and scores."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from .schemas import ExamKey, StudentReport

DB_PATH = Path("data/evaluator.db")


def _connect() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    with _connect() as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS exams (
                exam_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                language TEXT NOT NULL DEFAULT 'en',
                total_marks REAL NOT NULL,
                key_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS submissions (
                submission_id TEXT PRIMARY KEY,
                exam_id TEXT NOT NULL,
                student_id TEXT NOT NULL,
                student_name TEXT NOT NULL,
                student_email TEXT NOT NULL,
                total_awarded REAL NOT NULL,
                total_max REAL NOT NULL,
                percentage REAL NOT NULL,
                wrong_or_partial_json TEXT NOT NULL,
                review_flags_json TEXT NOT NULL,
                python_graded_count INTEGER NOT NULL,
                llm_calls_used INTEGER NOT NULL,
                aligned_json TEXT NOT NULL,
                report_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (exam_id) REFERENCES exams(exam_id) ON DELETE CASCADE
            );
            """
        )


def save_exam(exam_key: ExamKey) -> ExamKey:
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO exams (exam_id, title, language, total_marks, key_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(exam_id) DO UPDATE SET
                title = excluded.title,
                language = excluded.language,
                total_marks = excluded.total_marks,
                key_json = excluded.key_json
            """,
            (
                exam_key.exam_id,
                exam_key.title,
                exam_key.language,
                exam_key.total_marks,
                exam_key.model_dump_json(),
                now,
            ),
        )
    return exam_key


def list_exams() -> List[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        rows = conn.execute(
            """
            SELECT
                e.exam_id, e.title, e.language, e.total_marks, e.key_json, e.created_at,
                COUNT(s.submission_id) AS submission_count,
                ROUND(AVG(s.percentage), 1) AS avg_percentage
            FROM exams e
            LEFT JOIN submissions s ON e.exam_id = s.exam_id
            GROUP BY e.exam_id
            ORDER BY e.created_at DESC
            """
        ).fetchall()
    result = []
    for r in rows:
        key_data = json.loads(r["key_json"])
        result.append(
            {
                "exam_id": r["exam_id"],
                "title": r["title"],
                "language": r["language"],
                "total_marks": r["total_marks"],
                "question_count": len(key_data.get("questions", [])),
                "submission_count": r["submission_count"],
                "avg_percentage": r["avg_percentage"] if r["avg_percentage"] is not None else 0.0,
                "created_at": r["created_at"],
            }
        )
    return result


def get_exam(exam_id: str) -> Optional[ExamKey]:
    init_db()
    with _connect() as conn:
        row = conn.execute("SELECT key_json FROM exams WHERE exam_id = ?", (exam_id,)).fetchone()
    if not row:
        return None
    return ExamKey.model_validate_json(row["key_json"])


def delete_exam(exam_id: str) -> bool:
    init_db()
    with _connect() as conn:
        cur = conn.execute("DELETE FROM exams WHERE exam_id = ?", (exam_id,))
    return cur.rowcount > 0


def save_submission(report: StudentReport, aligned_json: str) -> str:
    init_db()
    sub_id = f"SUB_{uuid.uuid4().hex[:10].upper()}"
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        conn.execute(
            """
            INSERT INTO submissions (
                submission_id, exam_id, student_id, student_name, student_email,
                total_awarded, total_max, percentage,
                wrong_or_partial_json, review_flags_json,
                python_graded_count, llm_calls_used,
                aligned_json, report_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sub_id,
                report.exam_id,
                report.student_id,
                report.student_name,
                report.student_email,
                report.total_awarded,
                report.total_max,
                report.percentage,
                json.dumps(report.wrong_or_partial_questions),
                json.dumps(report.review_flags),
                report.python_graded_count,
                report.llm_calls_used,
                aligned_json,
                report.model_dump_json(),
                now,
            ),
        )
    return sub_id


def list_results(exam_id: Optional[str] = None) -> List[Dict[str, Any]]:
    init_db()
    with _connect() as conn:
        if exam_id:
            rows = conn.execute(
                """
                SELECT s.*, e.title AS exam_title
                FROM submissions s
                JOIN exams e ON s.exam_id = e.exam_id
                WHERE s.exam_id = ?
                ORDER BY s.created_at DESC
                """,
                (exam_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT s.*, e.title AS exam_title
                FROM submissions s
                JOIN exams e ON s.exam_id = e.exam_id
                ORDER BY s.created_at DESC
                """
            ).fetchall()
    return [
        {
            "submission_id": r["submission_id"],
            "exam_id": r["exam_id"],
            "exam_title": r["exam_title"],
            "student_id": r["student_id"],
            "student_name": r["student_name"],
            "student_email": r["student_email"],
            "total_awarded": r["total_awarded"],
            "total_max": r["total_max"],
            "percentage": r["percentage"],
            "wrong_or_partial_questions": json.loads(r["wrong_or_partial_json"]),
            "review_flags": json.loads(r["review_flags_json"]),
            "python_graded_count": r["python_graded_count"],
            "llm_calls_used": r["llm_calls_used"],
            "created_at": r["created_at"],
        }
        for r in rows
    ]


def get_submission_report(submission_id: str) -> Optional[StudentReport]:
    init_db()
    with _connect() as conn:
        row = conn.execute(
            "SELECT report_json FROM submissions WHERE submission_id = ?",
            (submission_id,),
        ).fetchone()
    if not row:
        return None
    return StudentReport.model_validate_json(row["report_json"])
