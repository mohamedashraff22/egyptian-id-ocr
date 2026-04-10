"""Configuration management for the Egyptian ID OCR system."""

from pathlib import Path

from pydantic_settings import BaseSettings


# ── Project Paths ──────────────────────────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
YOLO_MODEL_DIR = MODELS_DIR / "yolo"
PADDLEOCR_MODEL_DIR = MODELS_DIR / "paddleocr"
DATA_DIR = ROOT_DIR / "data"
EG_ID_DIR = DATA_DIR / "EG-ID"


# ── YOLO Field Classes ────────────────────────────────────────────────────────
FIELD_CLASSES = {
    0: "address",
    1: "birth_date",
    2: "name",
    3: "national_id",
    4: "serial",
}

FIELD_CLASSES_INV = {v: k for k, v in FIELD_CLASSES.items()}


# ── Arabic-Indic Numeral Mapping ──────────────────────────────────────────────
ARABIC_INDIC_TO_WESTERN = {
    "٠": "0",
    "١": "1",
    "٢": "2",
    "٣": "3",
    "٤": "4",
    "٥": "5",
    "٦": "6",
    "٧": "7",
    "٨": "8",
    "٩": "9",
}


class Settings(BaseSettings):
    """Application settings with environment variable override support."""

    # ── Server ─────────────────────────────────────────────────────────────
    host: str = "0.0.0.0"
    port: int = 8000

    # ── YOLO Detection ─────────────────────────────────────────────────────
    yolo_model_path: str = str(YOLO_MODEL_DIR / "best.pt")
    yolo_confidence_threshold: float = 0.25
    yolo_iou_threshold: float = 0.45
    yolo_image_size: int = 640

    # ── PaddleOCR ──────────────────────────────────────────────────────────
    paddleocr_lang: str = "ar"
    paddleocr_use_angle_cls: bool = True
    paddleocr_use_gpu: bool = False

    # ── Post-Processing ────────────────────────────────────────────────────
    confidence_threshold_high: float = 0.85
    confidence_threshold_medium: float = 0.60
    national_id_length: int = 14
    serial_pattern: str = r"^[A-Z]{1,2}\d{6,8}$"

    # ── Preprocessing ──────────────────────────────────────────────────────
    preprocessing_target_width: int = 1280
    preprocessing_clahe_clip_limit: float = 2.0
    preprocessing_clahe_tile_size: int = 8

    model_config = {"env_prefix": "EGID_"}


settings = Settings()
