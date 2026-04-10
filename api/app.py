"""FastAPI application factory with Gradio mounting."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from api.routes import router, set_extractor
from src.config import settings
from src.pipeline.extractor import IDExtractor

logger = logging.getLogger(__name__)

# ── Global extractor instance (shared between FastAPI and Gradio) ──────────
_extractor: IDExtractor | None = None


def get_extractor() -> IDExtractor:
    """Get the global extractor instance."""
    if _extractor is None:
        raise RuntimeError("Extractor not initialized.")
    return _extractor


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup, cleanup on shutdown."""
    global _extractor

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    )

    logger.info("=" * 60)
    logger.info("  Egyptian ID OCR — Starting Up")
    logger.info("=" * 60)

    # Initialize components
    _extractor = IDExtractor()

    try:
        _extractor.load_models()
        logger.info("✓ All models loaded successfully")
    except FileNotFoundError as e:
        logger.warning(f"⚠ Model not found: {e}")
        logger.warning(
            "  The YOLO model has not been trained yet. "
            "The API will start but /extract will fail until a model is available."
        )
    except Exception as e:
        logger.error(f"✗ Failed to load models: {e}")
        logger.warning("  The API will start but extraction will not work.")

    # Inject extractor into routes
    set_extractor(_extractor)

    yield

    logger.info("Shutting down Egyptian ID OCR...")
    _extractor = None


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Egyptian ID OCR",
        description=(
            "Offline, CPU-only OCR system for Egyptian National ID cards. "
            "Extracts name, address, birth date, national ID, and serial number."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    # Register API routes
    app.include_router(router)

    # Mount Gradio UI
    try:
        from ui.app import create_gradio_app

        gradio_app = create_gradio_app(get_extractor)
        app = gr_mount(app, gradio_app)
    except Exception as e:
        logger.warning(f"Could not mount Gradio UI: {e}")
        logger.warning("API will run without the web UI.")

    return app


def gr_mount(fastapi_app: FastAPI, gradio_app) -> FastAPI:
    """Mount a Gradio app onto a FastAPI app."""
    import gradio as gr

    app = gr.mount_gradio_app(fastapi_app, gradio_app, path="/")
    return app
