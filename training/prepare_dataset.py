"""
Prepare dataset for YOLO training.

This script helps organize annotated data from Roboflow/CVAT into
the YOLO training format. It also creates the dataset.yaml config
needed by Ultralytics.

Usage:
    python -m training.prepare_dataset --source <roboflow_export_dir>
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import yaml

from src.config import FIELD_CLASSES, ROOT_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Target directory structure for YOLO training
DATASET_DIR = ROOT_DIR / "data" / "dataset"
TRAIN_IMAGES = DATASET_DIR / "train" / "images"
TRAIN_LABELS = DATASET_DIR / "train" / "labels"
VAL_IMAGES = DATASET_DIR / "val" / "images"
VAL_LABELS = DATASET_DIR / "val" / "labels"


def create_dataset_yaml() -> Path:
    """
    Create the dataset.yaml configuration file for YOLO training.

    This file tells Ultralytics where to find images/labels and
    what classes to detect.
    """
    dataset_config = {
        "path": str(DATASET_DIR),
        "train": "train/images",
        "val": "val/images",
        "names": FIELD_CLASSES,
    }

    yaml_path = DATASET_DIR / "dataset.yaml"
    yaml_path.parent.mkdir(parents=True, exist_ok=True)

    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(dataset_config, f, default_flow_style=False, allow_unicode=True)

    logger.info(f"Created dataset.yaml at {yaml_path}")
    return yaml_path


def organize_roboflow_export(source_dir: str) -> None:
    """
    Organize a Roboflow YOLO export into the expected directory structure.

    Roboflow exports typically have:
        source_dir/
        ├── train/
        │   ├── images/
        │   └── labels/
        ├── valid/
        │   ├── images/
        │   └── labels/
        └── data.yaml

    This function copies them to our standardized structure.
    """
    source = Path(source_dir)
    if not source.exists():
        raise FileNotFoundError(f"Source directory not found: {source}")

    # Create target directories
    for d in [TRAIN_IMAGES, TRAIN_LABELS, VAL_IMAGES, VAL_LABELS]:
        d.mkdir(parents=True, exist_ok=True)

    # Copy training data
    src_train_imgs = source / "train" / "images"
    src_train_lbls = source / "train" / "labels"

    if src_train_imgs.exists():
        for img in src_train_imgs.glob("*"):
            if img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                shutil.copy2(img, TRAIN_IMAGES / img.name)
        logger.info(
            f"Copied {len(list(TRAIN_IMAGES.glob('*')))} training images"
        )

    if src_train_lbls.exists():
        for lbl in src_train_lbls.glob("*.txt"):
            shutil.copy2(lbl, TRAIN_LABELS / lbl.name)
        logger.info(
            f"Copied {len(list(TRAIN_LABELS.glob('*')))} training labels"
        )

    # Copy validation data
    # Roboflow uses 'valid' not 'val'
    src_val_imgs = source / "valid" / "images"
    if not src_val_imgs.exists():
        src_val_imgs = source / "val" / "images"

    src_val_lbls = source / "valid" / "labels"
    if not src_val_lbls.exists():
        src_val_lbls = source / "val" / "labels"

    if src_val_imgs.exists():
        for img in src_val_imgs.glob("*"):
            if img.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp"):
                shutil.copy2(img, VAL_IMAGES / img.name)
        logger.info(
            f"Copied {len(list(VAL_IMAGES.glob('*')))} validation images"
        )

    if src_val_lbls.exists():
        for lbl in src_val_lbls.glob("*.txt"):
            shutil.copy2(lbl, VAL_LABELS / lbl.name)
        logger.info(
            f"Copied {len(list(VAL_LABELS.glob('*')))} validation labels"
        )

    # Create dataset.yaml
    create_dataset_yaml()

    logger.info("✓ Dataset prepared successfully!")
    logger.info(f"  Train: {len(list(TRAIN_IMAGES.glob('*')))} images")
    logger.info(f"  Val:   {len(list(VAL_IMAGES.glob('*')))} images")
    logger.info(f"  Config: {DATASET_DIR / 'dataset.yaml'}")


def verify_dataset() -> dict:
    """Verify the dataset structure and report statistics."""
    stats = {
        "train_images": len(list(TRAIN_IMAGES.glob("*"))) if TRAIN_IMAGES.exists() else 0,
        "train_labels": len(list(TRAIN_LABELS.glob("*.txt"))) if TRAIN_LABELS.exists() else 0,
        "val_images": len(list(VAL_IMAGES.glob("*"))) if VAL_IMAGES.exists() else 0,
        "val_labels": len(list(VAL_LABELS.glob("*.txt"))) if VAL_LABELS.exists() else 0,
        "yaml_exists": (DATASET_DIR / "dataset.yaml").exists(),
    }

    logger.info("Dataset verification:")
    for k, v in stats.items():
        status = "✓" if v else "✗"
        logger.info(f"  {status} {k}: {v}")

    # Check for mismatches
    if stats["train_images"] != stats["train_labels"]:
        logger.warning(
            f"  ⚠ Training images ({stats['train_images']}) != "
            f"labels ({stats['train_labels']})"
        )

    if stats["val_images"] != stats["val_labels"]:
        logger.warning(
            f"  ⚠ Validation images ({stats['val_images']}) != "
            f"labels ({stats['val_labels']})"
        )

    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare dataset for YOLO training"
    )
    parser.add_argument(
        "--source",
        type=str,
        required=True,
        help="Path to Roboflow/CVAT YOLO export directory",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify the existing dataset, don't copy files",
    )

    args = parser.parse_args()

    if args.verify_only:
        verify_dataset()
    else:
        organize_roboflow_export(args.source)
        verify_dataset()
