"""
Train YOLOv8-nano for Egyptian ID field detection.

This script fine-tunes a pre-trained YOLOv8n model on the annotated
Egyptian ID dataset to detect 5 field classes:
    0: name, 1: address, 2: birth_date, 3: national_id, 4: serial

Usage:
    python -m training.train_yolo

Prerequisites:
    1. Annotate images using Roboflow (5 classes)
    2. Export in YOLOv8 format
    3. Run: python -m training.prepare_dataset --source <export_dir>
"""

from __future__ import annotations

import logging
from pathlib import Path

from ultralytics import YOLO

from src.config import ROOT_DIR, YOLO_MODEL_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── Training Configuration ─────────────────────────────────────────────────
DATASET_YAML = ROOT_DIR / "data" / "dataset" / "dataset.yaml"
OUTPUT_DIR = ROOT_DIR / "runs"


def train(
    epochs: int = 150,
    batch_size: int = 16,
    image_size: int = 640,
    model_variant: str = "yolov8n.pt",
    resume: bool = False,
) -> Path:
    """
    Train YOLOv8-nano on the Egyptian ID field detection dataset.

    Args:
        epochs: Number of training epochs.
        batch_size: Batch size (16 fits comfortably in 4GB VRAM).
        image_size: Input image size for YOLO.
        model_variant: Pre-trained model to fine-tune.
        resume: Whether to resume from a previous training run.

    Returns:
        Path to the best model weights.
    """
    if not DATASET_YAML.exists():
        raise FileNotFoundError(
            f"Dataset config not found at {DATASET_YAML}. "
            "Run `python -m training.prepare_dataset --source <export_dir>` first."
        )

    logger.info("=" * 60)
    logger.info("  Egyptian ID OCR — YOLO Training")
    logger.info("=" * 60)
    logger.info(f"  Model:      {model_variant}")
    logger.info(f"  Dataset:    {DATASET_YAML}")
    logger.info(f"  Epochs:     {epochs}")
    logger.info(f"  Batch size: {batch_size}")
    logger.info(f"  Image size: {image_size}")
    logger.info("=" * 60)

    # Load pre-trained model
    model = YOLO(model_variant)

    # Train
    results = model.train(
        data=str(DATASET_YAML),
        epochs=epochs,
        batch=batch_size,
        imgsz=image_size,
        project=str(OUTPUT_DIR),
        name="id_field_detector",
        exist_ok=True,
        amp=False,          # Disable mixed precision to avoid CUBLAS error on RTX 3050
        # ── Optimizer ──────────────────────────────────────────────────
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        warmup_epochs=5,
        # ── Augmentation ───────────────────────────────────────────────
        hsv_h=0.015,        # Color jitter (handles different lighting)
        hsv_s=0.3,
        hsv_v=0.3,
        degrees=15.0,       # Rotation (handles tilted photos)
        translate=0.1,
        scale=0.3,
        perspective=0.001,  # Perspective warp (angled photos)
        flipud=0.0,         # NO vertical flip (text must be readable)
        fliplr=0.0,         # NO horizontal flip (Arabic text direction)
        mosaic=0.5,
        mixup=0.1,
        # ── Device ─────────────────────────────────────────────────────
        device=0,           
        workers=0,          
        # ── Other ──────────────────────────────────────────────────────
        patience=30,        # Early stopping patience
        save_period=25,     # Save checkpoint every 25 epochs
        verbose=True,
        plots=True,
    )

    # Copy best weights to models directory
    best_weights = OUTPUT_DIR / "id_field_detector" / "weights" / "best.pt"
    if best_weights.exists():
        YOLO_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        target = YOLO_MODEL_DIR / "best.pt"

        import shutil
        shutil.copy2(best_weights, target)
        logger.info(f"✓ Best model saved to {target}")

        # Validate on val set
        logger.info("Running validation...")
        val_model = YOLO(str(target))
        val_results = val_model.val(data=str(DATASET_YAML), device=0)
        logger.info(f"  mAP@50:    {val_results.box.map50:.4f}")
        logger.info(f"  mAP@50-95: {val_results.box.map:.4f}")

        return target
    else:
        logger.error("Training completed but best.pt not found!")
        raise FileNotFoundError("best.pt not found after training")


def export_onnx(model_path: str | None = None) -> Path:
    """
    Export the trained model to ONNX format for optimized CPU inference.

    Args:
        model_path: Path to the .pt model. Defaults to models/yolo/best.pt.

    Returns:
        Path to the exported ONNX model.
    """
    if model_path is None:
        model_path = str(YOLO_MODEL_DIR / "best.pt")

    model = YOLO(model_path)

    logger.info(f"Exporting {model_path} to ONNX...")
    onnx_path = model.export(
        format="onnx",
        imgsz=640,
        simplify=True,
        opset=17,
    )

    logger.info(f"✓ ONNX model saved to {onnx_path}")
    return Path(onnx_path)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train YOLO for Egyptian ID field detection")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--export-onnx", action="store_true", help="Export to ONNX after training")

    args = parser.parse_args()

    model_path = train(
        epochs=args.epochs,
        batch_size=args.batch,
        image_size=args.imgsz,
    )

    if args.export_onnx:
        export_onnx(str(model_path))
