"""PDF/bundle splitter: detects QR separator pages and skips blank backsides."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np


def is_blank_page(image_path: str, ink_threshold: float = 0.004) -> bool:
    """Return True if a scanned page is essentially blank (saves OCR & LLM cost)."""
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        return True
    _, thresh = cv2.threshold(gray, 210, 255, cv2.THRESH_BINARY_INV)
    ink_ratio = float(np.count_nonzero(thresh)) / float(thresh.size)
    return ink_ratio < ink_threshold


def detect_qr_payload(image_path: str) -> Optional[str]:
    """Read a QR code payload (e.g. 'EXAM_A|STU_001') using pyzbar or OpenCV."""
    img = cv2.imread(image_path)
    if img is None:
        return None
    try:
        from pyzbar.pyzbar import decode as zbar_decode  # type: ignore

        decoded = zbar_decode(img)
        if decoded:
            return decoded[0].data.decode("utf-8").strip()
    except ImportError:
        pass

    detector = cv2.QRCodeDetector()
    data, _, _ = detector.detectAndDecode(img)
    return data.strip() if data else None


def split_bundle_pdf(pdf_path: str, output_dir: str, dpi: int = 200) -> Dict[str, List[str]]:
    """Split one massive scanned bundle PDF into per-student image lists using QR separators."""
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise RuntimeError("PyMuPDF is required for PDF splitting. Run: pip install pymupdf") from exc

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    doc = fitz.open(pdf_path)
    zoom = dpi / 72.0
    mat = fitz.Matrix(zoom, zoom)

    students: Dict[str, List[str]] = {}
    current_student = "STU_UNKNOWN"
    for page_idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
        img_path = out_root / f"raw_page_{page_idx:04d}.png"
        pix.save(str(img_path))

        if is_blank_page(str(img_path)):
            img_path.unlink(missing_ok=True)
            continue

        qr = detect_qr_payload(str(img_path))
        if qr:
            # Expect format like "EXAM_A|STU_001" or just "STU_001"
            current_student = qr.split("|")[-1].strip() or current_student

        students.setdefault(current_student, []).append(str(img_path))

    return students
