"""Post-processing and validation for OCR results."""

from __future__ import annotations

import logging
import re

from src.config import ARABIC_INDIC_TO_WESTERN, settings
from src.core.entities import ConfidenceLevel

logger = logging.getLogger(__name__)

# Reverse mapping: Western → Arabic-Indic (for display if needed)
WESTERN_TO_ARABIC_INDIC = {v: k for k, v in ARABIC_INDIC_TO_WESTERN.items()}


def arabic_indic_to_western(text: str) -> str:
    """Convert Arabic-Indic numerals (٠١٢٣٤٥٦٧٨٩) to Western (0123456789)."""
    result = []
    for char in text:
        if char in ARABIC_INDIC_TO_WESTERN:
            result.append(ARABIC_INDIC_TO_WESTERN[char])
        else:
            result.append(char)
    return "".join(result)


def clean_text(text: str) -> str:
    """Basic text cleaning: normalize whitespace, strip noise characters."""
    if not text:
        return ""
    # Remove common OCR noise characters
    noise_chars = ["|", "\\", "{", "}", "[", "]", "<", ">", "~", "`", "^"]
    for char in noise_chars:
        text = text.replace(char, "")
    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def clean_arabic_name(text: str) -> str:
    """
    Clean Arabic name text from OCR output.
    Removes non-Arabic characters except whitespace and newlines.
    """
    if not text:
        return ""
    text = clean_text(text)
    # Keep Arabic chars, spaces, newlines, and common Arabic punctuation
    cleaned = re.sub(r"[^\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF\s\n\-]", "", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def clean_national_id(text: str) -> str:
    """
    Clean and validate the 14-digit National ID number.

    The National ID structure:
    - Digit 1: Century (2 = 1900s, 3 = 2000s)
    - Digits 2-7: Birth date (YYMMDD)
    - Digits 8-9: Governorate code
    - Digits 10-13: Sequential number
    - Digit 14: Check digit
    """
    # Convert Arabic-Indic to Western
    text = arabic_indic_to_western(text)
    # Keep only digits
    digits = re.sub(r"\D", "", text)

    if len(digits) == settings.national_id_length:
        return digits
    elif len(digits) > settings.national_id_length:
        # Try to extract the 14-digit sequence
        match = re.search(r"\d{14}", digits)
        if match:
            return match.group()
        # Take first 14 digits
        return digits[: settings.national_id_length]
    else:
        # Not enough digits — return what we have, flag for review
        logger.warning(
            f"National ID has {len(digits)} digits instead of "
            f"{settings.national_id_length}: '{digits}'"
        )
        return digits


def clean_birth_date(text: str) -> str:
    """
    Clean and format the birth date.
    Expected input formats: ١٩٧٠/١١/١٤ or 1970/11/14
    Output format: YYYY/MM/DD
    """
    # Convert Arabic-Indic to Western
    text = arabic_indic_to_western(text)
    # Keep digits and separators
    text = re.sub(r"[^\d/\-.]", "", text)
    # Normalize separators to /
    text = text.replace("-", "/").replace(".", "/")

    # Try to parse YYYY/MM/DD
    match = re.search(r"(\d{4})[/](\d{1,2})[/](\d{1,2})", text)
    if match:
        year, month, day = match.groups()
        return f"{year}/{month.zfill(2)}/{day.zfill(2)}"

    # Try to parse reversed or other formats
    match = re.search(r"(\d{1,2})[/](\d{1,2})[/](\d{4})", text)
    if match:
        part1, part2, year = match.groups()
        # Egyptian IDs use YYYY/MM/DD natively
        return f"{year}/{part1.zfill(2)}/{part2.zfill(2)}"

    logger.warning(f"Could not parse birth date: '{text}'")
    return text


def clean_serial_number(text: str) -> str:
    """
    Clean the serial number (Latin letters + digits).
    Expected format: 2 uppercase letters + 7 digits (e.g., LH3653713).
    """
    text = clean_text(text)
    # Keep only alphanumeric
    text = re.sub(r"[^A-Za-z0-9]", "", text).upper()

    # Try to match the expected pattern
    match = re.search(r"([A-Z]{1,3}\d{5,9})", text)
    if match:
        return match.group(1)

    return text


def clean_address(text: str) -> str:
    """Clean Arabic address text."""
    if not text:
        return ""
    text = clean_text(text)
    # Keep Arabic chars, digits (both Western and Arabic-Indic), spaces, dashes
    # Addresses can contain numbers (street numbers)
    cleaned = re.sub(
        r"[^\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF"
        r"\u0660-\u0669"  # Arabic-Indic digits
        r"0-9\s\n\-/]",
        "",
        text,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def get_confidence_level(confidence: float) -> ConfidenceLevel:
    """Categorize confidence score into HIGH/MEDIUM/LOW."""
    if confidence >= settings.confidence_threshold_high:
        return ConfidenceLevel.HIGH
    elif confidence >= settings.confidence_threshold_medium:
        return ConfidenceLevel.MEDIUM
    else:
        return ConfidenceLevel.LOW


def validate_national_id_birth_date(
    national_id: str, birth_date: str
) -> list[str]:
    """
    Cross-validate National ID against birth date.

    National ID digits 2-7 encode the birth date as YYMMDD.
    Digit 1 encodes the century: 2 = 1900s, 3 = 2000s.

    Returns list of validation error messages (empty if valid).
    """
    errors = []

    if len(national_id) != 14:
        errors.append(
            f"National ID must be 14 digits, got {len(national_id)}"
        )
        return errors

    if not national_id.isdigit():
        errors.append("National ID contains non-digit characters")
        return errors

    # Extract birth date from National ID
    century_digit = national_id[0]
    id_birth_str = national_id[1:7]  # YYMMDD

    if century_digit == "2":
        century = "19"
    elif century_digit == "3":
        century = "20"
    else:
        errors.append(
            f"National ID century digit '{century_digit}' is invalid "
            "(expected 2 or 3)"
        )
        return errors

    id_year = century + id_birth_str[0:2]
    id_month = id_birth_str[2:4]
    id_day = id_birth_str[4:6]
    id_date = f"{id_year}/{id_month}/{id_day}"

    # Compare with OCR birth date
    if birth_date and birth_date != id_date:
        errors.append(
            f"Birth date mismatch: OCR='{birth_date}' vs "
            f"National ID encodes='{id_date}'"
        )

    # Basic date validation
    try:
        month = int(id_month)
        day = int(id_day)
        if not (1 <= month <= 12):
            errors.append(f"Invalid month in National ID: {id_month}")
        if not (1 <= day <= 31):
            errors.append(f"Invalid day in National ID: {id_day}")
    except ValueError:
        errors.append(f"Non-numeric date in National ID: {id_birth_str}")

    return errors


# ── Egyptian Governorate Codes ─────────────────────────────────────────────
# National ID digits 8-9 encode the governorate of birth
GOVERNORATE_CODES = {
    "01": "القاهرة",
    "02": "الإسكندرية",
    "03": "بورسعيد",
    "04": "السويس",
    "11": "دمياط",
    "12": "الدقهلية",
    "13": "الشرقية",
    "14": "القليوبية",
    "15": "كفر الشيخ",
    "16": "الغربية",
    "17": "المنوفية",
    "18": "البحيرة",
    "19": "الإسماعيلية",
    "21": "الجيزة",
    "22": "بني سويف",
    "23": "الفيوم",
    "24": "المنيا",
    "25": "أسيوط",
    "26": "سوهاج",
    "27": "قنا",
    "28": "أسوان",
    "29": "الأقصر",
    "31": "البحر الأحمر",
    "32": "الوادي الجديد",
    "33": "مطروح",
    "34": "شمال سيناء",
    "35": "جنوب سيناء",
    "88": "خارج الجمهورية",
}


def get_governorate_from_national_id(national_id: str) -> str | None:
    """Extract the governorate name from the National ID (digits 8-9)."""
    if len(national_id) < 9:
        return None
    gov_code = national_id[7:9]
    return GOVERNORATE_CODES.get(gov_code)


# ── Field Cleaners Registry ───────────────────────────────────────────────
FIELD_CLEANERS = {
    "name": clean_arabic_name,
    "address": clean_address,
    "birth_date": clean_birth_date,
    "national_id": clean_national_id,
    "serial": clean_serial_number,
}


def clean_field(field_type: str, raw_text: str) -> str:
    """Route to the appropriate cleaner for a given field type."""
    cleaner = FIELD_CLEANERS.get(field_type, clean_text)
    return cleaner(raw_text)
