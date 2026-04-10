"""Arabic text recognizer using EasyOCR and specialized YOLO digit model."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from src.core.interfaces import BaseRecognizer
from src.detection.preprocessing import add_padding

logger = logging.getLogger(__name__)

ARABIC_DIGITS_ALLOWLIST = '\u0660\u0661\u0662\u0663\u0664\u0665\u0666\u0667\u0668\u0669' + '0123456789/.-'


class ArabicTextRecognizer(BaseRecognizer):
    """
    OCR recognizer wrapping EasyOCR and a specialized YOLO model for Arabic digits.

    Architecture:
    - Text fields (name, address): Grayscale → EasyOCR paragraph mode
    - national_id: Expand crop height 1.5x → YOLO digit detection (detect_id.pt)
    - birth_date: Derived from national_id (digits 2-7 = YYMMDD)
    - Serial number: EasyOCR English-only reader
    """

    def __init__(self) -> None:
        self._arabic_reader = None
        self._latin_reader = None
        self._digit_yolo = None

    def load_model(self) -> None:
        """Load EasyOCR models and YOLO digit model."""
        import easyocr
        from ultralytics import YOLO

        logger.info("Loading EasyOCR Arabic model...")
        self._arabic_reader = easyocr.Reader(
            ["ar", "en"],
            gpu=False,
            verbose=False,
        )
        logger.info("Loading EasyOCR Latin model...")
        self._latin_reader = easyocr.Reader(
            ["en"],
            gpu=False,
            verbose=False,
        )
        
        yolo_path = Path("models/yolo/detect_id.pt")
        if yolo_path.exists():
            logger.info("Loading specialized YOLO digit model...")
            self._digit_yolo = YOLO(str(yolo_path))
        else:
            logger.warning(
                f"Could not find {yolo_path}. "
                "National ID detection will fallback to EasyOCR."
            )
            
        logger.info("Recognition models loaded successfully.")

    def is_loaded(self) -> bool:
        """Check if central models are loaded."""
        return self._arabic_reader is not None and self._latin_reader is not None

    def _recognize_national_id_yolo(self, image_crop: np.ndarray) -> tuple[str, float]:
        """
        Use the specialized YOLO model to detect individual digits.
        
        Approach:
        - Raw crop (NO preprocessing / CLAHE)
        - Expand bounding box height for better edge-digit detection
        - Sort digits left-to-right and concatenate
        - 1D NMS to remove overlapping duplicate detections
        """
        if self._digit_yolo is None:
            return ("", 0.0)
        
        # Expand crop height by 1.5x
        h, w = image_crop.shape[:2]
        expand = int(h * 0.25)  # 25% padding on each side = ~1.5x total
        padded = cv2.copyMakeBorder(
            image_crop, expand, expand, 0, 0,
            cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
            
        # Use low confidence threshold — we filter duplicates via NMS
        results = self._digit_yolo(padded, conf=0.15, verbose=False)
        
        digit_boxes = []
        for r in results:
            for box in r.boxes:
                c = int(box.cls[0].item())
                name = r.names[c]
                conf = float(box.conf[0].item())
                x1 = box.xyxy[0][0].item()
                x2 = box.xyxy[0][2].item()
                x_center = (x1 + x2) / 2.0
                box_width = x2 - x1
                digit_boxes.append((x_center, name, conf, box_width))
                
        if not digit_boxes:
            return ("", 0.0)
            
        # Sort left to right
        digit_boxes.sort(key=lambda b: b[0])
        
        # 1D Non-Maximum Suppression: if two box centers are closer
        # than half the median box width, they are duplicates
        if len(digit_boxes) > 1:
            median_width = sorted([b[3] for b in digit_boxes])[len(digit_boxes) // 2]
            min_distance = median_width * 0.5
        else:
            min_distance = 10
        
        filtered_boxes = []
        for curr in digit_boxes:
            if not filtered_boxes:
                filtered_boxes.append(curr)
                continue
                
            prev = filtered_boxes[-1]
            dist = curr[0] - prev[0]
            
            if dist < min_distance:
                # Overlapping — keep higher confidence
                if curr[2] > prev[2]:
                    filtered_boxes[-1] = curr
            else:
                filtered_boxes.append(curr)
        
        digits = [name for _, name, _, _ in filtered_boxes]
        confs = [conf for _, _, conf, _ in filtered_boxes]
        
        full_text = "".join(digits)
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        
        logger.debug(
            f"YOLO digit detection: found {len(filtered_boxes)} digits "
            f"(raw: {len(digit_boxes)}), text='{full_text}'"
        )
        
        return full_text, avg_conf

    def recognize(
        self,
        image_crop: np.ndarray,
        field_type: str,
    ) -> tuple[str, float]:
        """
        Recognize text in a cropped field image.
        
        The image_crop should be the RAW crop from YOLO detection
        with NO preprocessing applied.
        """
        if not self.is_loaded():
            raise RuntimeError("Models not loaded. Call load_model() first.")

        # ── National ID: specialized YOLO digit model ──
        if field_type == "national_id" and self._digit_yolo is not None:
            text, conf = self._recognize_national_id_yolo(image_crop)
            logger.debug(f"Field 'national_id' (YOLO): text='{text}', conf={conf:.3f}")
            return text, conf

        # ── Select reader ──
        if field_type == "serial":
            reader = self._latin_reader
        else:
            reader = self._arabic_reader

        # ── Preprocessing: grayscale only ──
        if len(image_crop.shape) == 3:
            processed = cv2.cvtColor(image_crop, cv2.COLOR_BGR2GRAY)
        else:
            processed = image_crop.copy()
            
        # Upscale small crops
        h, w = processed.shape[:2]
        if h < 60 or w < 150:
            scale = max(60 / h, 150 / w, 2.0)
            processed = cv2.resize(
                processed, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_CUBIC
            )

        try:
            # detail=0 returns just text strings, paragraph groups lines
            results = reader.readtext(processed, detail=0, paragraph=True)
        except Exception as e:
            logger.error(f"EasyOCR failed on {field_type}: {e}")
            return ("", 0.0)

        if not results:
            logger.warning(f"No text detected for field: {field_type}")
            return ("", 0.0)

        # detail=0 returns list of strings
        full_text = " ".join(r.strip() for r in results if r.strip())
        
        # EasyOCR drops confidence with paragraph=True + detail=0
        # Use 0.80 baseline — paragraph mode is reliable when it returns text
        avg_confidence = 0.80

        logger.debug(
            f"Field '{field_type}': text='{full_text}', "
            f"confidence={avg_confidence:.3f}"
        )
        return (full_text, avg_confidence)
