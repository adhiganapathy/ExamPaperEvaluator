"""OCR engine wrapper: PaddleOCR (3.x & 2.x compatible) with row-grouping and Vision fallback crops.

Falls back cleanly to Tesseract when running in environments without PaddlePaddle
installed so tests and local dry runs work out of the box.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .schemas import OCRLine


def preprocess_for_ocr(image_path: str) -> np.ndarray:
    """Load an exam page image for OCR."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return img


def _save_low_conf_crop(
    img: np.ndarray,
    bbox: List[List[float]],
    out_dir: Path,
    page_no: int,
    idx: int,
) -> Optional[str]:
    """Crop a low-confidence line region so ONLY that snippet goes to a Vision LLM."""
    if not bbox:
        return None
    out_dir.mkdir(parents=True, exist_ok=True)
    xs = [pt[0] for pt in bbox]
    ys = [pt[1] for pt in bbox]
    h, w = img.shape[:2]
    pad = 8
    x1, y1 = max(0, int(min(xs)) - pad), max(0, int(min(ys)) - pad)
    x2, y2 = min(w, int(max(xs)) + pad), min(h, int(max(ys)) + pad)
    if x2 <= x1 or y2 <= y1:
        return None
    crop_path = out_dir / f"page{page_no}_line{idx}_lowconf.png"
    cv2.imwrite(str(crop_path), img[y1:y2, x1:x2])
    return str(crop_path)


def _merge_boxes_into_rows(items: list) -> list:
    """Group OCR boxes lying on the same horizontal row and sort left-to-right.

    Prevents 2-column table rows (e.g. '6' | 'c) Mice and Rabbit') from shifting
    when the right cell sits a few pixels higher than the left cell.
    """
    if not items:
        return []

    enriched = []
    for bbox, text, conf_f in items:
        ys = [pt[1] for pt in bbox]
        xs = [pt[0] for pt in bbox]
        y_center = (min(ys) + max(ys)) / 2.0
        h = max(1.0, max(ys) - min(ys))
        enriched.append((y_center, min(xs), h, bbox, text, conf_f))

    enriched.sort(key=lambda t: t[0])

    rows = []
    for y_center, x_min, h, bbox, text, conf_f in enriched:
        placed = False
        for row in rows:
            tol = max(12.0, min(row["height"], h) * 0.6)
            if abs(y_center - row["y_center"]) <= tol:
                row["items"].append((x_min, bbox, text, conf_f))
                row["y_center"] = sum(
                    (min(p[1] for p in it[1]) + max(p[1] for p in it[1])) / 2.0
                    for it in row["items"]
                ) / len(row["items"])
                placed = True
                break
        if not placed:
            rows.append(
                {
                    "y_center": y_center,
                    "height": h,
                    "items": [(x_min, bbox, text, conf_f)],
                }
            )

    merged = []
    for row in sorted(rows, key=lambda r: r["y_center"]):
        row_items = sorted(row["items"], key=lambda it: it[0])
        text = " ".join(it[2].strip() for it in row_items if it[2].strip())
        if not text:
            continue
        min_conf = min(it[3] for it in row_items)
        all_xs = [pt[0] for it in row_items for pt in it[1]]
        all_ys = [pt[1] for it in row_items for pt in it[1]]
        merged_bbox = [
            [min(all_xs), min(all_ys)],
            [max(all_xs), min(all_ys)],
            [max(all_xs), max(all_ys)],
            [min(all_xs), max(all_ys)],
        ]
        merged.append((merged_bbox, text, min_conf))

    return merged


class HybridOCREngine:
    """Primary: PaddleOCR (100+ languages). Fallback: Tesseract if PaddleOCR isn't installed."""

    def __init__(
        self,
        lang: str = "en",
        confidence_threshold: float = 0.75,
        engine: str = "auto",
        crops_dir: str = "tmp_crops",
    ) -> None:
        self.lang = lang
        self.confidence_threshold = confidence_threshold
        self.crops_dir = Path(crops_dir)
        self._paddle_v3 = True
        self.active_engine = self._init_engine(engine)

    def _init_engine(self, engine: str) -> str:
        if engine in ("auto", "paddleocr"):
            try:
                from paddleocr import PaddleOCR  # type: ignore

                try:
                    # PaddleOCR 3.x API (no show_log, uses use_textline_orientation + predict())
                    self._paddle = PaddleOCR(
                        lang=self.lang,
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=True,
                        enable_mkldnn=False,  # fixes PIR/oneDNN CPU crash on PaddlePaddle 3.3.x
                    )
                    self._paddle_v3 = True
                except (TypeError, ValueError):
                    # Backwards compatibility for PaddleOCR 2.x
                    self._paddle = PaddleOCR(
                        use_angle_cls=True,
                        lang=self.lang,
                        show_log=False,
                    )
                    self._paddle_v3 = False
                return "paddleocr"
            except ImportError:
                if engine == "paddleocr":
                    raise RuntimeError(
                        "PaddleOCR is not installed. Run: pip install paddlepaddle paddleocr"
                    )
        try:
            import pytesseract  # noqa: F401

            return "tesseract_fallback"
        except ImportError as exc:
            raise RuntimeError(
                "Neither PaddleOCR nor pytesseract is installed."
            ) from exc

    def extract_page(self, image_path: str, page_no: int, student_id: str = "STU") -> List[OCRLine]:
        """Extract ordered lines with confidence scores from one page image."""
        img = preprocess_for_ocr(image_path)
        if self.active_engine == "paddleocr":
            return self._extract_with_paddle(img, page_no, student_id)
        return self._extract_with_tesseract(img, page_no, student_id)

    def _extract_with_paddle(self, img: np.ndarray, page_no: int, student_id: str) -> List[OCRLine]:
        items = []

        if self._paddle_v3 and hasattr(self._paddle, "predict"):
            # PaddleOCR 3.x structured result: rec_texts, rec_scores, rec_polys
            results = self._paddle.predict(img)
            for res in results or []:
                texts = res["rec_texts"] if "rec_texts" in res else []
                scores = res["rec_scores"] if "rec_scores" in res else [1.0] * len(texts)
                polys = res["rec_polys"] if "rec_polys" in res else res.get("dt_polys", [])
                for text, conf, poly in zip(texts, scores, polys):
                    pts = poly.tolist() if hasattr(poly, "tolist") else list(poly)
                    items.append((pts, str(text), float(conf)))
        else:
            # PaddleOCR 2.x nested list format
            raw = self._paddle.ocr(img, cls=True)
            if raw and raw[0]:
                for bbox, (text, conf) in raw[0]:
                    items.append((bbox, str(text), float(conf)))

        # Merge same-row boxes left-to-right so table columns stay aligned
        items = _merge_boxes_into_rows(items)

        lines: List[OCRLine] = []
        out_dir = self.crops_dir / student_id
        for idx, (bbox, text, conf_f) in enumerate(items):
            conf_f = max(0.0, min(1.0, conf_f))
            routed = conf_f < self.confidence_threshold
            crop_path = (
                _save_low_conf_crop(img, bbox, out_dir, page_no, idx) if routed else None
            )
            lines.append(
                OCRLine(
                    text=text.strip(),
                    confidence=round(conf_f, 3),
                    bbox=[[float(p[0]), float(p[1])] for p in bbox],
                    page_no=page_no,
                    routed_to_vision=routed,
                    crop_path=crop_path,
                )
            )
        return lines

    def _extract_with_tesseract(self, img: np.ndarray, page_no: int, student_id: str) -> List[OCRLine]:
        import pytesseract
        from pytesseract import Output

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        data = pytesseract.image_to_data(gray, output_type=Output.DICT, config="--psm 6")

        grouped: dict[tuple[int, int, int], dict] = {}
        n = len(data["text"])
        for i in range(n):
            word = (data["text"][i] or "").strip()
            if not word:
                continue
            conf_raw = float(data["conf"][i])
            conf = max(0.0, min(1.0, conf_raw / 100.0)) if conf_raw >= 0 else 0.5
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            if key not in grouped:
                grouped[key] = {
                    "words": [word],
                    "confs": [conf],
                    "x1": x,
                    "y1": y,
                    "x2": x + w,
                    "y2": y + h,
                }
            else:
                g = grouped[key]
                g["words"].append(word)
                g["confs"].append(conf)
                g["x1"] = min(g["x1"], x)
                g["y1"] = min(g["y1"], y)
                g["x2"] = max(g["x2"], x + w)
                g["y2"] = max(g["y2"], y + h)

        lines: List[OCRLine] = []
        out_dir = self.crops_dir / student_id
        for idx, g in enumerate(sorted(grouped.values(), key=lambda d: (d["y1"], d["x1"]))):
            text = " ".join(g["words"]).strip()
            avg_conf = sum(g["confs"]) / len(g["confs"])
            bbox = [
                [float(g["x1"]), float(g["y1"])],
                [float(g["x2"]), float(g["y1"])],
                [float(g["x2"]), float(g["y2"])],
                [float(g["x1"]), float(g["y2"])],
            ]
            routed = avg_conf < self.confidence_threshold
            crop_path = (
                _save_low_conf_crop(img, bbox, out_dir, page_no, idx) if routed else None
            )
            lines.append(
                OCRLine(
                    text=text,
                    confidence=round(avg_conf, 3),
                    bbox=bbox,
                    page_no=page_no,
                    routed_to_vision=routed,
                    crop_path=crop_path,
                )
            )
        return lines