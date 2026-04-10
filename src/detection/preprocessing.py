"""Image preprocessing utilities for the detection pipeline."""

from __future__ import annotations

import logging

import cv2
import numpy as np
from PIL import Image, ExifTags

logger = logging.getLogger(__name__)


def fix_exif_orientation(image: np.ndarray, image_path: str | None = None) -> np.ndarray:
    """
    Fix image orientation based on EXIF data.

    Phone cameras embed rotation info in EXIF tags rather than rotating
    the actual pixel data. This ensures the image is displayed correctly.
    """
    if image_path is None:
        return image

    try:
        pil_image = Image.open(image_path)
        exif = pil_image._getexif()
        if exif is None:
            return image

        # Find the orientation tag
        orientation_key = None
        for tag, name in ExifTags.TAGS.items():
            if name == "Orientation":
                orientation_key = tag
                break

        if orientation_key is None or orientation_key not in exif:
            return image

        orientation = exif[orientation_key]

        if orientation == 3:
            image = cv2.rotate(image, cv2.ROTATE_180)
        elif orientation == 6:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        elif orientation == 8:
            image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)

        logger.debug(f"Applied EXIF orientation fix: {orientation}")
    except Exception as e:
        logger.warning(f"Could not read EXIF orientation: {e}")

    return image


def resize_to_target(
    image: np.ndarray,
    target_width: int = 1280,
) -> np.ndarray:
    """
    Resize image so that the longest side matches target_width,
    preserving aspect ratio.
    """
    h, w = image.shape[:2]
    if max(h, w) <= target_width:
        return image

    if w >= h:
        new_w = target_width
        new_h = int(h * (target_width / w))
    else:
        new_h = target_width
        new_w = int(w * (target_width / h))

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    logger.debug(f"Resized image from ({w}, {h}) to ({new_w}, {new_h})")
    return resized


def enhance_contrast(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_size: int = 8,
) -> np.ndarray:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to improve readability of washed-out or unevenly lit ID photos.
    """
    if len(image.shape) == 2:
        # Grayscale
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit, tileGridSize=(tile_size, tile_size)
        )
        return clahe.apply(image)

    # Convert to LAB color space, apply CLAHE to L channel
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit, tileGridSize=(tile_size, tile_size)
    )
    l_enhanced = clahe.apply(l_channel)

    lab_enhanced = cv2.merge([l_enhanced, a_channel, b_channel])
    result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    return result


def sharpen_image(image: np.ndarray) -> np.ndarray:
    """Apply mild sharpening to help OCR on slightly blurry images."""
    kernel = np.array([
        [0, -0.5, 0],
        [-0.5, 3, -0.5],
        [0, -0.5, 0],
    ])
    return cv2.filter2D(image, -1, kernel)


def preprocess_for_ocr(
    image_crop: np.ndarray,
    apply_contrast: bool = True,
    apply_sharpen: bool = False,
    binarize: bool = False,
) -> np.ndarray:
    """
    Preprocess a cropped field image for optimal OCR recognition.

    This is applied to individual field crops AFTER YOLO detection,
    not to the full image.
    """
    processed = image_crop.copy()

    # Upscale small crops for better OCR
    h, w = processed.shape[:2]
    if h < 50 or w < 100:
        scale = max(50 / h, 100 / w, 2.0)
        processed = cv2.resize(
            processed,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_CUBIC,
        )

    if apply_contrast:
        processed = enhance_contrast(processed)

    if apply_sharpen:
        processed = sharpen_image(processed)

    if binarize:
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        processed = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 8
        )
        # Convert back to 3-channel for PaddleOCR
        processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

    return processed


def add_padding(
    image: np.ndarray,
    padding_percent: float = 0.05,
    color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Add percentage-based padding around a crop to give OCR more context."""
    h, w = image.shape[:2]
    pad_h = int(h * padding_percent)
    pad_w = int(w * padding_percent)

    padded = cv2.copyMakeBorder(
        image, pad_h, pad_h, pad_w, pad_w, cv2.BORDER_CONSTANT, value=color
    )
    return padded
