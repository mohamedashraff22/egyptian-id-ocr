"""Domain entities for the Egyptian ID OCR system."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class FieldName(str, Enum):
    """Identifiers for each extractable field on the ID card front side."""

    NAME = "name"
    ADDRESS = "address"
    BIRTH_DATE = "birth_date"
    NATIONAL_ID = "national_id"
    SERIAL = "serial"


class ConfidenceLevel(str, Enum):
    """Confidence level categories for review flagging."""

    HIGH = "high"        # ≥ 85% — auto-accepted
    MEDIUM = "medium"    # 60-84% — yellow warning
    LOW = "low"          # < 60% — red flag, needs human review


@dataclass
class BoundingBox:
    """Pixel-coordinate bounding box (x1, y1, x2, y2)."""

    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    def to_tuple(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


@dataclass
class DetectedField:
    """A field region detected by the YOLO model."""

    field_name: FieldName
    bbox: BoundingBox
    detection_confidence: float  # YOLO detection confidence


@dataclass
class RecognizedField:
    """A field after OCR recognition."""

    field_name: FieldName
    raw_text: str                # Raw OCR output
    cleaned_text: str            # After post-processing
    bbox: BoundingBox
    detection_confidence: float  # From YOLO
    ocr_confidence: float        # From PaddleOCR
    confidence_level: ConfidenceLevel = ConfidenceLevel.LOW

    @property
    def combined_confidence(self) -> float:
        """Weighted average of detection and OCR confidence."""
        return 0.3 * self.detection_confidence + 0.7 * self.ocr_confidence


@dataclass
class IDCardResult:
    """Final structured extraction result for one Egyptian National ID card."""

    # ── Extracted Fields ───────────────────────────────────────────────────
    full_name: str = ""          # Complete quad name (4 parts)
    address_line1: str = ""      # Complete Address
    birth_date: str = ""         # Formatted: YYYY/MM/DD (Derived from NID)
    national_id: str = ""        # 14 Western digits
    serial_number: str = ""      # e.g. "LH3653713"

    # ── Metadata ───────────────────────────────────────────────────────────
    fields: list[RecognizedField] = field(default_factory=list)
    needs_review: list[str] = field(default_factory=list)
    validation_errors: list[str] = field(default_factory=list)
    overall_confidence: float = 0.0

    def to_dict(self) -> dict:
        """Convert to a clean dictionary containing ONLY the main classes."""
        return {
            "full_name": self.full_name,
            "address_line1": self.address_line1,
            "birth_date": self.birth_date,
            "national_id": self.national_id,
            "serial_number": self.serial_number
        }
