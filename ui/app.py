"""Gradio UI for Egyptian National ID OCR."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path
from typing import Callable

import gradio as gr
import numpy as np

logger = logging.getLogger(__name__)


def create_gradio_app(get_extractor: Callable) -> gr.Blocks:
    """
    Create the Gradio web interface for ID card OCR.

    Args:
        get_extractor: Callable that returns the IDExtractor instance.

    Returns:
        Configured Gradio Blocks app.
    """

    def process_image(image: np.ndarray | None):
        """Process an uploaded ID card image and extract fields."""
        if image is None:
            return (
                "",  # full_name
                "",  # address_line1
                "",  # birth_date
                "",  # national_id
                "",  # serial
                "",  # json output
            )

        try:
            extractor = get_extractor()
        except RuntimeError:
            return ("", "", "", "", "", "")

        if not extractor.is_ready():
            return ("", "", "", "", "", "")

        # Save numpy array to temp file for the pipeline
        try:
            import cv2

            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".png"
            ) as tmp:
                cv2.imwrite(tmp.name, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
                tmp_path = tmp.name

            result = extractor.extract(tmp_path)

            json_output = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)

            return (
                result.full_name,
                result.address_line1,
                result.birth_date,
                result.national_id,
                result.serial_number,
                json_output,
            )

        except Exception as e:
            logger.exception(f"Processing failed: {e}")
            return ("", "", "", "", "", "")
        finally:
            try:
                Path(tmp_path).unlink(missing_ok=True)
            except Exception:
                pass

    # ── Build the Gradio Interface ─────────────────────────────────────────
    custom_css = """
    .rtl-text textarea, .rtl-text input {
        direction: rtl !important;
        text-align: right !important;
        font-family: 'Noto Sans Arabic', 'Segoe UI', sans-serif !important;
        font-size: 16px !important;
    }
    .ltr-text textarea, .ltr-text input {
        direction: ltr !important;
        text-align: left !important;
        font-family: 'Roboto Mono', monospace !important;
        font-size: 16px !important;
    }
    .status-box textarea {
        font-size: 14px !important;
        line-height: 1.6 !important;
    }
    .json-output textarea {
        font-family: 'Roboto Mono', monospace !important;
        font-size: 13px !important;
        direction: ltr !important;
    }
    """

    with gr.Blocks(
        title="Egyptian ID OCR | نظام قراءة البطاقة المصرية",
        theme=gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="gray",
        ),
        css=custom_css,
    ) as app:
        gr.Markdown(
            """
            # 🪪 Egyptian National ID OCR
            ### نظام قراءة البطاقة الشخصية المصرية — يعمل بدون إنترنت
            Upload a photo of an Egyptian National ID card (front side) to extract all fields.

            ---
            """,
        )

        with gr.Row():
            # ── Left Column: Image Upload ──────────────────────────────────
            with gr.Column(scale=1):
                image_input = gr.Image(
                    label="📷 Upload ID Card Image | رفع صورة البطاقة",
                    type="numpy",
                    height=400,
                    sources=["upload", "clipboard"],
                )

                extract_btn = gr.Button(
                    "🔍 Extract Data | استخراج البيانات",
                    variant="primary",
                    size="lg",
                )

            # ── Right Column: Extracted Fields ─────────────────────────────
            with gr.Column(scale=1):
                gr.Markdown("### 📋 Extracted Fields | البيانات المستخرجة")

                full_name = gr.Textbox(
                    label="الاسم الرباعي | Full Name",
                    interactive=True,
                    elem_classes=["rtl-text"],
                )
                address_line1 = gr.Textbox(
                    label="العنوان | Address",
                    interactive=True,
                    elem_classes=["rtl-text"],
                )
                birth_date = gr.Textbox(
                    label="تاريخ الميلاد | Birth Date",
                    interactive=True,
                    elem_classes=["ltr-text"],
                )
                national_id = gr.Textbox(
                    label="الرقم القومي | National ID (14 digits)",
                    interactive=True,
                    elem_classes=["ltr-text"],
                )
                serial_number = gr.Textbox(
                    label="الرقم التسلسلي | Serial Number",
                    interactive=True,
                    elem_classes=["ltr-text"],
                )

        # ── JSON Output ────────────────────────────────────────────────────
        with gr.Accordion("🗂️ JSON Output", open=False):
            json_output = gr.Textbox(
                label="Structured JSON",
                lines=15,
                interactive=False,
                elem_classes=["json-output"],
            )

        # ── Event Handlers ─────────────────────────────────────────────────
        outputs = [
            full_name,
            address_line1,
            birth_date,
            national_id,
            serial_number,
            json_output,
        ]

        extract_btn.click(
            fn=process_image,
            inputs=[image_input],
            outputs=outputs,
        )

        # Also trigger on image upload
        image_input.change(
            fn=process_image,
            inputs=[image_input],
            outputs=outputs,
        )

    return app