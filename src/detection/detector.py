"""YOLO-based field detector for Egyptian National ID cards."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from src.config import FIELD_CLASSES, settings
from src.core.entities import BoundingBox, DetectedField, FieldName
from src.core.interfaces import BaseDetector
from src.detection.preprocessing import fix_exif_orientation, resize_to_target

logger = logging.getLogger(__name__)


class YOLOFieldDetector(BaseDetector):
    """
    Detects field regions on Egyptian National ID cards using a
    fine-tuned YOLOv8-nano model.

    The model detects 5 field classes:
        0: name, 1: address, 2: birth_date, 3: national_id, 4: serial
    """

    def __init__(self, model_path: str | None = None) -> None:
        self._model_path = model_path or settings.yolo_model_path
        self._model: YOLO | None = None

    def load_model(self) -> None:
        """Load the YOLO model from disk."""
        model_file = Path(self._model_path)
        if not model_file.exists():
            raise FileNotFoundError(
                f"YOLO model not found at {model_file}. "
                "Please train the model first (see training/README.md)."
            )

        self._model = YOLO(str(model_file), task="detect")
        logger.info(f"Loaded YOLO model from {model_file}")

    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._model is not None

    def detect(
        self,
        image: np.ndarray,
        image_path: str | None = None,
    ) -> list[DetectedField]:
        """
        Detect field regions in an ID card image.

        Args:
            image: BGR image as numpy array.
            image_path: Optional original file path for EXIF orientation fix.

        Returns:
            List of DetectedField objects sorted by field type.
        """
        if not self.is_loaded():
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Fix EXIF rotation from phone cameras
        image = fix_exif_orientation(image, image_path)

        # Resize for consistent YOLO input
        image = resize_to_target(image, settings.preprocessing_target_width)

        # Run YOLO inference
        results = self._model.predict(
            source=image,
            conf=settings.yolo_confidence_threshold,
            iou=settings.yolo_iou_threshold,
            imgsz=settings.yolo_image_size,
            verbose=False,
            device="cpu",
        )

        detected_fields: list[DetectedField] = []

        if not results or len(results) == 0:
            logger.warning("No fields detected in the image.")
            return detected_fields

        result = results[0]

        if result.boxes is None or len(result.boxes) == 0:
            logger.warning("No bounding boxes found.")
            return detected_fields

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = box.xyxy[0].tolist()

            field_name_str = FIELD_CLASSES.get(cls_id)
            if field_name_str is None:
                logger.warning(f"Unknown class ID: {cls_id}")
                continue

            try:
                field_name = FieldName(field_name_str)
            except ValueError:
                logger.warning(f"Unknown field name: {field_name_str}")
                continue

            detected_fields.append(
                DetectedField(
                    field_name=field_name,
                    bbox=BoundingBox(
                        x1=int(x1), y1=int(y1), x2=int(x2), y2=int(y2)
                    ),
                    detection_confidence=confidence,
                )
            )

        # Sort by field type for consistent ordering
        field_order = list(FieldName)
        detected_fields.sort(key=lambda f: field_order.index(f.field_name))

        logger.info(
            f"Detected {len(detected_fields)} fields: "
            f"{[f.field_name.value for f in detected_fields]}"
        )
        return detected_fields

    def detect_from_path(self, image_path: str) -> tuple[np.ndarray, list[DetectedField]]:
        """
        Convenience method: load image from path, detect fields, return both.

        Returns:
            Tuple of (preprocessed_image, detected_fields).
        """
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")

        image = fix_exif_orientation(image, image_path)
        image = resize_to_target(image, settings.preprocessing_target_width)
        fields = self.detect(image)
        return image, fields
