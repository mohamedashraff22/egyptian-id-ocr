"""Pydantic schemas for API request/response models."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ExtractionResponse(BaseModel):
    """Response schema for the /extract endpoint."""

    success: bool = True
    full_name: str = ""
    address_line1: str = ""
    birth_date: str = ""
    national_id: str = ""
    serial_number: str = ""
    error: str | None = None


class HealthResponse(BaseModel):
    """Response schema for the /health endpoint."""

    status: str = "ok"
    models_loaded: bool = False
    version: str = "0.1.0"
