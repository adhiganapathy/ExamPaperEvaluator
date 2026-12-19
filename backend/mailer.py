"""UTF-8 HTML report builder & optional SMTP sender for student feedback emails."""

from __future__ import annotations

import os
import smtplib
from email.message import EmailMessage
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .schemas import StudentReport


def render_email_html(report: StudentReport, templates_dir: str = "templates") -> str:
    env = Environment(
        loader=FileSystemLoader(templates_dir),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("email_report.html")
    return template.render(report=report)


def save_html_report(report: StudentReport, output_dir: str = "reports", templates_dir: str = "templates") -> str:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    html = render_email_html(report, templates_dir=templates_dir)
    path = out_dir / f"{report.exam_id}_{report.student_id}_report.html"
    path.write_text(html, encoding="utf-8")
    return str(path)


def send_email_report(report: StudentReport, templates_dir: str = "templates") -> bool:
    """Send UTF-8 HTML evaluation email via SMTP if credentials are present in .env."""
    host = os.getenv("SMTP_HOST")
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER")
    password = os.getenv("SMTP_PASSWORD")
    sender = os.getenv("SMTP_FROM", user or "noreply@example.edu")

    if not (host and user and password):
        return False

    html_body = render_email_html(report, templates_dir=templates_dir)
    msg = EmailMessage()
    msg["Subject"] = f"{report.exam_title} Evaluation Report — {report.total_awarded} / {report.total_max}"
    msg["From"] = sender
    msg["To"] = report.student_email
    msg.set_content(
        f"Hi {report.student_name},\n\n"
        f"Your score for {report.exam_title} is {report.total_awarded} / {report.total_max} ({report.percentage}%).\n"
        f"Questions to review: {', '.join(report.wrong_or_partial_questions) or 'None — great job!'}\n\n"
        f"Please view this email in HTML mode for the full breakdown."
    )
    msg.add_alternative(html_body, subtype="html")

    with smtplib.SMTP(host, port) as smtp:
        smtp.starttls()
        smtp.login(user, password)
        smtp.send_message(msg)
    return True
