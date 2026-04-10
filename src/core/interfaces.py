"""Abstract interfaces for the detection and recognition layers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from src.core.entities import DetectedField


class BaseDetector(ABC):
    """Abstract base class for field detection models."""

    @abstractmethod
    def load_model(self) -> None:
        """Load the detection model into memory."""
        ...

    @abstractmethod
    def detect(self, image: np.ndarray) -> list[DetectedField]:
        """
        Detect field regions in the input image.

        Args:
            image: BGR image as numpy array (OpenCV format).

        Returns:
            List of detected fields with bounding boxes and confidence scores.
        """
        ...

    @abstractmethod
    def is_loaded(self) -> bool:
        """Check if the model is loaded and ready for inference."""
        ...


class BaseRecognizer(ABC):
    """Abstract base class for text recognition (OCR) models."""

    @abstractmethod
    def load_model(self) -> None:
        """Load the OCR model into memory."""
        ...

    @abstractmethod
    def recognize(
        self, image_crop: np.ndarray, field_type: str
    ) -> tuple[str, float]:
        """
        Recognize text in a cropped field image.

        Args:
            image_crop: Cropped field region as BGR numpy array.
            field_type: Type of field (e.g., "name", "national_id") to
                        select appropriate recognition strategy.

        Returns:
            Tuple of (recognized_text, confidence_score).
        """
        ...

    @abstractmethod
    def is_loaded(self) -> bool:
        """Check if the model is loaded and ready for inference."""
        ...
