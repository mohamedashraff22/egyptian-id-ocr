"""
Main extraction pipeline: detect card → crop → detect fields → recognize → output.

Architecture:
  Step 1: detect_id_card.pt  → find & crop the ID card from the photo
  Step 2: best.pt            → detect fields on the cropped card
  Step 3: detect_id.pt       → detect individual digits for national_id
  Step 4: EasyOCR             → read text for name, address, serial
  Step 5: Decode NID          → derive birth_date, governorate, gender
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import FIELD_CLASSES, settings
from src.core.entities import (
    BoundingBox,
    ConfidenceLevel,
    DetectedField,
    FieldName,
    IDCardResult,
    RecognizedField,
)
from src.detection.preprocessing import fix_exif_orientation, resize_to_target

logger = logging.getLogger(__name__)

# ── Paths ──
_MODELS_DIR = Path("models/yolo")
_CARD_MODEL = _MODELS_DIR / "detect_id_card.pt"
_FIELD_MODEL = _MODELS_DIR / "best.pt"
_DIGIT_MODEL = _MODELS_DIR / "detect_id.pt"

# Known OCR hallucinations for common names (especially "محمد")
from .corrections import ARABIC_NAME_CORRECTIONS


class IDExtractor:
    """
    End-to-end extraction pipeline for Egyptian National ID cards.

    3-stage YOLO architecture:
    1. ID card detection  → crop card from photo
    2. Field detection    → find name/address/nid/serial/birth_date regions
    3. Digit detection    → read national_id digits individually
    + EasyOCR for text fields (grayscale, paragraph mode)
    + Birth date derived from national_id (not OCR)
    """

    def __init__(self, **kwargs) -> None:
        # Accept but ignore legacy detector/recognizer args for compatibility
        self._card_detector: YOLO | None = None
        self._digit_detector: YOLO | None = None
        self._ocr_reader_ar = None
        self._ocr_reader_en = None
        # Debug: store preprocessed images for UI visualization
        self._debug_images: dict[str, np.ndarray] = {}

    def load_models(self) -> None:
        """Load all models."""
        import easyocr

        # Stage 1: ID card detector
        if _CARD_MODEL.exists():
            logger.info(f"Loading card detector: {_CARD_MODEL}")
            self._card_detector = YOLO(str(_CARD_MODEL))
        else:
            logger.warning(f"Card detector not found: {_CARD_MODEL}")

        # Stage 2: Field detector
        logger.info(f"Loading field detector: {_FIELD_MODEL}")
        self._field_detector = YOLO(str(_FIELD_MODEL))

        # Stage 3: Digit detector
        if _DIGIT_MODEL.exists():
            logger.info(f"Loading digit detector: {_DIGIT_MODEL}")
            self._digit_detector = YOLO(str(_DIGIT_MODEL))

        # EasyOCR: Arabic for names/addresses, English for serial
        logger.info("Loading EasyOCR readers...")
        self._ocr_reader_ar = easyocr.Reader(["ar"], gpu=False, verbose=False)
        self._ocr_reader_en = easyocr.Reader(["en"], gpu=False, verbose=False)

        logger.info("All models loaded and ready.")

    def is_ready(self) -> bool:
        return self._field_detector is not None and self._ocr_reader_ar is not None

    # ── Public API ──────────────────────────────────────────────────────────

    def extract(self, image_path: str) -> IDCardResult:
        """Extract all fields from an Egyptian National ID card image."""
        if not self.is_ready():
            raise RuntimeError("Models not loaded. Call load_models() first.")

        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")

        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        image = fix_exif_orientation(image, str(path))
        return self._process_image(image)

    def extract_from_array(self, image: np.ndarray) -> IDCardResult:
        """Extract fields from an already-loaded image array."""
        if not self.is_ready():
            raise RuntimeError("Models not loaded. Call load_models() first.")
        return self._process_image(image)

    # ── Core Pipeline ───────────────────────────────────────────────────────

    def _process_image(self, image: np.ndarray) -> IDCardResult:
        """The full 3-stage pipeline."""
        logger.info(f"Processing image: {image.shape}")
        self._debug_images.clear()  # Reset debug images for this run

        # ① Detect and crop the ID card from the photo
        card_image = self._detect_and_crop_card(image)
        self._debug_images["card_crop"] = card_image.copy()

        # ② Detect field regions on the cropped card
        field_bboxes = self._detect_fields(card_image)

        if not field_bboxes:
            logger.warning("No fields detected.")
            return IDCardResult(
                needs_review=["ALL"],
                validation_errors=["No fields detected in image."],
            )

        # ③ Extract text/digits from each field
        result = self._extract_all_fields(card_image, field_bboxes)

        logger.info(
            f"Extraction complete: confidence={result.overall_confidence:.3f}, "
            f"review_needed={result.needs_review}"
        )
        return result

    def _detect_and_crop_card(self, image: np.ndarray) -> np.ndarray:
        """
        Stage 1: Detect the ID card in the photo and crop it.
        Classes include 'front-bottom', 'front-left', etc.
        We look for any 'front-*' detection.
        """
        if self._card_detector is None:
            logger.info("No card detector — using full image as card.")
            return image

        results = self._card_detector(image, conf=0.25, verbose=False)

        best_box = None
        best_conf = 0.0

        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = r.names[cls_id]
                conf = float(box.conf[0].item())

                # Only accept front-side detections
                if cls_name.startswith("front") and conf > best_conf:
                    best_conf = conf
                    best_box = box.xyxy[0]

        if best_box is not None:
            x1, y1, x2, y2 = map(int, best_box.tolist())
            cropped = image[y1:y2, x1:x2]
            # No card-level upscaling! Lanczos upscaling was proven to destroy digit
            # detection accuracy (Arabic ٢ flips to ٣). Each field's _detect_digits
            # and _ocr_text handle their own resolution needs independently.
            logger.info(
                f"Card detected ({best_conf:.2f}): "
                f"cropped to {cropped.shape[1]}x{cropped.shape[0]}"
            )
            return cropped

        logger.warning("No front-side card detected — using full image.")
        return image

    def _detect_fields(
        self, card_image: np.ndarray
    ) -> list[tuple[str, int, int, int, int, float]]:
        """
        Stage 2: Detect field regions on the cropped card.
        Returns list of (field_name, x1, y1, x2, y2, confidence).
        """
        results = self._field_detector(
            card_image,
            conf=settings.yolo_confidence_threshold,
            verbose=False,
        )

        fields = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                cls_name = r.names[cls_id]
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                fields.append((cls_name, x1, y1, x2, y2, conf))

        field_names = [f[0] for f in fields]
        logger.info(f"Detected {len(fields)} fields: {field_names}")
        return fields

    def _extract_all_fields(
        self,
        card_image: np.ndarray,
        field_bboxes: list[tuple[str, int, int, int, int, float]],
    ) -> IDCardResult:
        """
        Stage 3+4: For each detected field, extract text or digits.
        Then build the structured result.
        """
        recognized_fields: list[RecognizedField] = []
        result = IDCardResult()

        for field_name, x1, y1, x2, y2, det_conf in field_bboxes:
            crop = card_image[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            # Map string to FieldName enum
            try:
                fn = FieldName(field_name)
            except ValueError:
                logger.warning(f"Unknown field: {field_name}")
                continue

            # ── National ID: use YOLO digit detector ──
            if field_name == "national_id" and self._digit_detector is not None:
                text = self._detect_digits(card_image, x1, y1, x2, y2)
                conf = 0.90 if len(text) == 14 else 0.30
            # ── Birth Date: Ignore OCR ──
            elif field_name == "birth_date":
                # We rely entirely on mathematical derivation from the National ID.
                continue
            # ── Text fields: EasyOCR ──
            else:
                # ── Synthetic Padding & Upscaling ──
                px1 = max(0, x1 - 2)
                py1 = max(0, y1 - 2)
                px2 = min(card_image.shape[1], x2 + 2)
                py2 = min(card_image.shape[0], y2 + 2)
                strict_crop = card_image[py1:py2, px1:px2]

                # Upscale low-resolution/small crops to reconstruct character curves
                # This fixes the severe degradation (e.g. خليل -> حليل) seen on small images
                crop_w = strict_crop.shape[1]
                min_w = 400
                if crop_w > 0 and crop_w < min_w:
                    scale = min_w / crop_w
                    new_h = int(strict_crop.shape[0] * scale)
                    strict_crop = cv2.resize(strict_crop, (min_w, new_h), interpolation=cv2.INTER_CUBIC)

                # Add a 5% artificial border around the crop
                pad_y = max(10, int(strict_crop.shape[0] * 0.15))
                pad_x = max(10, int(strict_crop.shape[1] * 0.05))
                
                # BORDER_REPLICATE elegantly extends the background color without creating an edge
                padded_crop = cv2.copyMakeBorder(
                    strict_crop, pad_y, pad_y, pad_x, pad_x, 
                    cv2.BORDER_REPLICATE
                )

                lang = "en" if field_name == "serial" else "ar"
                text = self._ocr_text(padded_crop, lang=lang, field_name=field_name)
                conf = 0.80 if text else 0.0

            # Clean the text based on field type
            cleaned = self._clean_field(field_name, text)

            # Confidence level
            combined = 0.3 * det_conf + 0.7 * conf
            if combined >= 0.85:
                level = ConfidenceLevel.HIGH
            elif combined >= 0.60:
                level = ConfidenceLevel.MEDIUM
            else:
                level = ConfidenceLevel.LOW

            rf = RecognizedField(
                field_name=fn,
                raw_text=text,
                cleaned_text=cleaned,
                bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                detection_confidence=det_conf,
                ocr_confidence=conf,
                confidence_level=level,
            )
            recognized_fields.append(rf)

            # Populate result fields
            if field_name == "name":
                result.full_name = cleaned
            elif field_name == "address":
                result.address_line1 = cleaned
            elif field_name == "national_id":
                result.national_id = cleaned
            elif field_name == "serial":
                result.serial_number = cleaned
            elif field_name == "birth_date":
                result.birth_date = cleaned

            # Flag low confidence
            if level in (ConfidenceLevel.LOW, ConfidenceLevel.MEDIUM):
                result.needs_review.append(field_name)

        result.fields = recognized_fields

        # ── Derive birth_date from national_id ──
        if result.national_id and len(result.national_id) == 14:
            nid = result.national_id
            century = "19" if nid[0] == "2" else "20"
            if nid[1:3].isdigit() and nid[3:5].isdigit() and nid[5:7].isdigit():
                result.birth_date = f"{century}{nid[1:3]}/{nid[3:5]}/{nid[5:7]}"

        # ── Overall confidence ──
        if recognized_fields:
            weights = {
                FieldName.NATIONAL_ID: 3.0,
                FieldName.NAME: 2.0,
                FieldName.BIRTH_DATE: 2.0,
                FieldName.ADDRESS: 1.5,
                FieldName.SERIAL: 1.0,
            }
            total_w = sum(weights.get(f.field_name, 1.0) for f in recognized_fields)
            weighted = sum(
                weights.get(f.field_name, 1.0) * f.combined_confidence
                for f in recognized_fields
            )
            result.overall_confidence = weighted / total_w if total_w > 0 else 0.0

        result.needs_review = list(dict.fromkeys(result.needs_review))
        return result

    # ── Digit Detection ───────────────────────────

    def _detect_digits(
        self, card_image: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
    ) -> str:
        """
        Detect individual digits on the national ID.
        
        Uses very low confidence (0.05) to capture ALL competing predictions
        (e.g. both '2' at 0.266 and '3' at 0.251 at the same position),
        then resolves overlaps with tight 1D NMS keeping the higher-confidence digit.
        """
        # Expand height by 1.5x
        h = y2 - y1
        center_y = y1 + h // 2
        new_h = int(h * 1.5)
        ey1 = max(0, center_y - new_h // 2)
        ey2 = min(card_image.shape[0], center_y + new_h // 2)

        nid_crop = card_image[ey1:ey2, x1:x2]

        # ── NID-level upscaling for small crops ──
        # If the NID crop is tiny (width < 300px), gently upscale it.
        # Critical: use INTER_CUBIC, NOT INTER_LANCZOS4!
        # Lanczos creates oscillation/ringing artifacts near edges that turn
        # Arabic ٢ dots into ٣ dots. Cubic is smoother and preserves dot count.
        nid_w = nid_crop.shape[1]
        if nid_w > 0 and nid_w < 300:
            nid_scale = 300 / nid_w
            nid_new_h = int(nid_crop.shape[0] * nid_scale)
            nid_crop = cv2.resize(nid_crop, (300, nid_new_h), interpolation=cv2.INTER_CUBIC)
            logger.info(f"NID crop upscaled from {nid_w}px to 300px (CUBIC).")

        # Store debug image
        self._debug_images["nid_crop"] = nid_crop.copy()

        # Run with very low confidence to capture ALL competing class predictions.
        # Critical: do NOT use agnostic_nms — we need both '2' and '3' boxes to survive
        # so our NMS below can pick the winner by confidence.
        results = self._digit_detector(nid_crop, conf=0.05, verbose=False)

        raw_detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0].item())
                digit = r.names[cls_id]
                bx1 = int(box.xyxy[0][0].item())
                bx2 = int(box.xyxy[0][2].item())
                conf = float(box.conf[0].item())
                b_center = (bx1 + bx2) / 2.0
                raw_detections.append({"center": b_center, "digit": digit, "conf": conf, "width": bx2 - bx1})

        if not raw_detections:
            return ""

        # Sort by x-center left-to-right
        raw_detections.sort(key=lambda d: d["center"])

        # ── Tight 1D NMS ──
        # Use 30% of average width as the overlap threshold.
        # This is tight enough to preserve adjacent zeros (which have distinct centers)
        # but catches true duplicates like '2' and '3' stacked at the exact same center.
        avg_width = sum(d["width"] for d in raw_detections) / len(raw_detections)
        min_distance = avg_width * 0.3

        filtered = [raw_detections[0]]
        for curr in raw_detections[1:]:
            prev = filtered[-1]
            if abs(curr["center"] - prev["center"]) < min_distance:
                # True overlap — keep higher confidence
                if curr["conf"] > prev["conf"]:
                    filtered[-1] = curr
            else:
                filtered.append(curr)

        id_number = "".join(d["digit"] for d in filtered)

        logger.info(
            f"Digit detection: {len(filtered)} digits → '{id_number}' "
            f"(from {len(raw_detections)} raw detections)"
        )
        return id_number

    # ── OCR ───────────────────────────────────────

    def _ocr_text(self, crop: np.ndarray, lang: str = "ar", field_name: str = "") -> str:
        """
        Extract text using EasyOCR.
        """
        # ── Grayscale conversion ──
        if len(crop.shape) == 3:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        else:
            gray = crop

        reader = self._ocr_reader_en if lang == "en" else self._ocr_reader_ar

        try:
            if lang == "en":
                self._debug_images["ocr_binary"] = gray.copy()
                results = reader.readtext(gray, detail=0, paragraph=True)
                text = " ".join(results) if isinstance(results, list) else str(results)
                return text.strip()
            else:
                # ── Technique 3: Optimal Text Height Normalization ──
                # Upscale the image using high-quality INTER_CUBIC. 
                h, w = gray.shape
                # If crop is too small (e.g., single line name), scale it up to give filters pixels
                target_h = max(h, 64) 
                scale = target_h / float(h)
                if scale > 1.0:
                    gray = cv2.resize(gray, (int(w * scale), target_h), interpolation=cv2.INTER_CUBIC)

                # ── Moderate Contrast & Sharpening ──
                # Reverted back from aggressive blur which caused horizontal artifacts
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                gray = clahe.apply(gray)
                blurred = cv2.GaussianBlur(gray, (5, 5), 1.0)
                gray = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

                # ── White Padding ──
                # Add 15px of white around the crop so edge characters aren't clipped by the model
                gray = cv2.copyMakeBorder(
                    gray, 15, 15, 15, 15, cv2.BORDER_CONSTANT, value=255
                )

                # Store preprocessed image as debug image for the UI gallery
                if field_name in ("name", "address"):
                    self._debug_images[f"ocr_{field_name}"] = gray.copy()

                # ── EasyOCR Arabic Pass (Manual RTL Joining) ──
                raw_results = reader.readtext(
                    gray, 
                    detail=1, 
                    paragraph=False, 
                    mag_ratio=2.5,
                    contrast_ths=0.5,
                    adjust_contrast=0.8,
                    text_threshold=0.4,
                    low_text=0.2,
                    link_threshold=0.5,
                    min_size=10
                )
                
                if not raw_results:
                    return ""
                
                # Filter: keep only words with confidence >= 0.15
                filtered = [(bbox, txt, prob) for bbox, txt, prob in raw_results if prob >= 0.15 and txt.strip()]
                
                if not filtered:
                    return ""
                
                # Build items with Y/X centers for spatial sorting
                items = []
                for bbox, txt, prob in filtered:
                    # bbox = [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]
                    y_center = (bbox[0][1] + bbox[2][1]) / 2.0
                    x_center = (bbox[0][0] + bbox[2][0]) / 2.0
                    items.append({"text": txt.strip(), "yc": y_center, "xc": x_center})
                
                # Group into lines by Y proximity
                items.sort(key=lambda b: b["yc"])
                lines = [[items[0]]]
                for item in items[1:]:
                    avg_yc = sum(b["yc"] for b in lines[-1]) / len(lines[-1])
                    # If within 15px of the line's average vertical center, it belongs to this line
                    if abs(item["yc"] - avg_yc) < 15:
                        lines[-1].append(item)
                    else:
                        lines.append([item])
                
                # Sort each line right-to-left (Arabic reading order), then join
                final_parts = []
                for line in lines:
                    line.sort(key=lambda b: b["xc"], reverse=True)
                    line_text = " ".join(b["text"] for b in line)
                    final_parts.append(line_text)
                
                text = " ".join(final_parts)
                return text.strip()

        except Exception as e:
            logger.error(f"OCR error: {e}")
            return ""

    # ── Text Cleaning ───────────────────────────────────────────────────────

    def _clean_field(self, field_name: str, text: str) -> str:
        """Clean extracted text based on field type."""
        if not text:
            return ""

        if field_name == "national_id":
            # Keep only digits
            import re
            # Convert Arabic-Indic to Western
            arabic_map = {'٠':'0','١':'1','٢':'2','٣':'3','٤':'4',
                          '٥':'5','٦':'6','٧':'7','٨':'8','٩':'9'}
            for ar, en in arabic_map.items():
                text = text.replace(ar, en)
            return re.sub(r'\D', '', text)

        elif field_name == "serial":
            text = text.replace(" ", "").upper()
            if len(text) >= 2:
                # Common OCR mistakes mapping
                to_letters = {'0': 'O', '1': 'I', '2': 'Z', '5': 'S', '8': 'B', '6': 'G'}
                to_digits = {'O': '0', 'Q': '0', 'I': '1', 'L': '1', 'T': '1', 'Z': '2', 'S': '5', 'B': '8', 'G': '6'}
                
                # First two chars must be letters
                part1 = "".join([to_letters.get(c, c) for c in text[:2]])
                # Remaining chars must be digits
                part2 = "".join([to_digits.get(c, c) for c in text[2:]])
                
                # Strictly enforce regex boundaries
                import re
                part1 = re.sub(r'[^A-Z]', '', part1)
                part2 = re.sub(r'[^0-9]', '', part2)
                
                return part1 + part2
            else:
                return text

        elif field_name in ("name", "address"):
            import re
            # Keep Arabic characters, spaces, digits (for addresses)
            cleaned = re.sub(
                r'[^\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF'
                r'\u0660-\u06690-9\s\-/]',
                '', text
            )
            cleaned = re.sub(r'\s+', ' ', cleaned).strip()

            if field_name == "name":
                parts = cleaned.split()
                # Post-process hallucinated tokens with standard dictionary correction
                parts = [ARABIC_NAME_CORRECTIONS.get(p, p) for p in parts]
                cleaned = " ".join(parts)
            elif field_name == "address":
                parts = cleaned.split()
                parts = [ARABIC_NAME_CORRECTIONS.get(p, p) for p in parts]
                cleaned = " ".join(parts)

            return cleaned

        elif field_name == "birth_date":
            # Convert Arabic-Indic to Western, keep digits and separators
            import re
            arabic_map = {'٠':'0','١':'1','٢':'2','٣':'3','٤':'4',
                          '٥':'5','٦':'6','٧':'7','٨':'8','٩':'9'}
            for ar, en in arabic_map.items():
                text = text.replace(ar, en)
            text = re.sub(r'[^\d/\-.]', '', text)
            return text

        return text