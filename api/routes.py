"""FastAPI route definitions."""

from __future__ import annotations

import logging
import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.schemas import (
    ExtractionResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1", tags=["extraction"])

# This will be injected by the app factory
_extractor = None


def set_extractor(extractor) -> None:
    """Inject the IDExtractor instance (called by app factory)."""
    global _extractor
    _extractor = extractor


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Check API and model readiness."""
    return HealthResponse(
        status="ok",
        models_loaded=_extractor is not None and _extractor.is_ready(),
    )


@router.post("/extract", response_model=ExtractionResponse)
async def extract_id(
    file: UploadFile = File(..., description="Egyptian National ID card image"),
):
    """
    Extract structured data from an Egyptian National ID card image.

    Accepts JPEG, PNG, or WebP images. Returns JSON with all
    extracted fields, confidence scores, and validation results.
    """
    if _extractor is None or not _extractor.is_ready():
        raise HTTPException(
            status_code=503,
            detail="Models not loaded yet. Please wait for startup to complete.",
        )

    # Validate file type
    allowed_types = {"image/jpeg", "image/png", "image/webp", "image/jpg"}
    if file.content_type and file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file.content_type}. "
            f"Allowed: {', '.join(allowed_types)}",
        )

    # Save uploaded file temporarily
    try:
        suffix = Path(file.filename).suffix if file.filename else ".jpg"
        with tempfile.NamedTemporaryFile(
            delete=False, suffix=suffix
        ) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name

        logger.info(f"Processing uploaded file: {file.filename}")

        # Run extraction pipeline
        result = _extractor.extract(tmp_path)

        # Build response
        return ExtractionResponse(
            success=True,
            full_name=result.full_name,
            address_line1=result.address_line1,
            birth_date=result.birth_date,
            national_id=result.national_id,
            serial_number=result.serial_number,
        )

    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception(f"Extraction failed: {e}")
        return ExtractionResponse(
            success=False,
            error=f"Extraction failed: {str(e)}",
        )
    finally:
        # Cleanup temp file
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass
