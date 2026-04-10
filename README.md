<div align="center">
  
# 🪪 Egyptian National ID OCR

**A highly robust, fully offline, CPU-optimized OCR pipeline designed specifically to extract structured data from Egyptian National Identity Cards (بطاقة تحقيق الشخصية) photographed by mobile phones.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-00a393.svg)](https://fastapi.tiangolo.com)
[![Ultralytics YOLOv8](https://img.shields.io/badge/YOLOv8-Nano-yellow.svg)](https://github.com/ultralytics/ultralytics)
[![EasyOCR](https://img.shields.io/badge/EasyOCR-Arabic%20&%20English-green.svg)](https://github.com/JaidedAI/EasyOCR)

</div>

---

## 📖 Table of Contents
1. [The Architecture](#-the-architecture)
2. [Post-Processing](#-post-processing)
3. [System Requirements](#-system-requirements)
4. [Installation & Setup](#-installation--setup)
5. [Usage & UI](#-usage--ui)
6. [API Integration](#-api-integration)
7. [Project Structure](#-project-structure)

---

## 🧠 The Architecture

To combat the challenges of real-world mobile photography (glare, shadows, complex background watermarks), this project utilizes a highly refined **3-Stage YOLOv8 Pipeline** paired with localized **EasyOCR** instances.

### Stage 1: Card Isolation
The pipeline runs `detect_id_card.pt` to locate the physical ID card in the photo and strictly crop it, eliminating background noise.

### Stage 2: Field Detection
The custom `best.pt` model analyzes the cropped card to extract the strict bounding boxes for 4 distinct regions: `name`, `address`, `national_id`, and `serial_number`.

### Stage 3: Specific Extraction
* **Text Fields (Name & Address):** Bounding boxes are processed dynamically to ensure Arabic edges are not lost, then fed to an Arabic-tuned EasyOCR model.
* **Serial Field:** Fed exclusively to an English-tuned EasyOCR to prioritize alphanumeric characters.
* **National ID:** Bypasses standard OCR. The crop is fed into a specialized YOLO digit-reader (`detect_id.pt`) utilizing Agnostic Non-Maximum Suppression (NMS) to perfectly resolve the 14-digit block.

---

## 🛡️ Post-Processing

Because OCR naturally struggles with complex backgrounds, we enforce strict software validation:

* **Serial Number Regularization:** Automatically enforces the standard Egyptian serial format (two letters followed by digits) to resolve common visual ambiguities.
* **Lossless Pipeline:** Native handling of image buffers in lossless formats to prevent JPEG compression from degrading text quality.
* **Birth Date Derivation:** Completely bypasses OCR for the `birth_date` field, extracting the exact date reliably from the validated National ID syntax.

---

## 💻 System Requirements

* **OS:** Windows / Linux / macOS
* **Hardware:** Any modern CPU is sufficient for inference. 
* **Python:** `3.11` or higher.
* **Package Manager:** `uv` (recommended) or `pip`.

Ensure `best.pt`, `detect_id_card.pt`, and `detect_id.pt` are all located securely inside your local `models/yolo/` directory before running the system.

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mohamedashraff22/egyptian-id-ocr.git
   cd egyptian-id-ocr
   ```

2. **Install dependencies:**

   **Using `uv` (Recommended):**
   ```bash
   uv sync
   ```
   
   **OR Using `pip`**
   ```bash
   pip install .
   ```

3. **Check the Directory Structure:**
   Ensure your PyTorch weights are placed properly:
   ```text
   models/
   ├── yolo/
   │   ├── best.pt              <-- Stage 2: Your trained Field detector
   │   ├── detect_id_card.pt    <-- Stage 1: Card detector
   │   └── detect_id.pt         <-- Stage 3: Digit detector
   ```

---

## 🖥️ Usage & UI

To test the system visually, launch the Gradio interface server:

**Using `uv`:**
```bash
uv run python main.py
```

**Using basic Python:**
```bash
python main.py
```

* Open your browser to `http://localhost:8000`.

### UI Features:
* **Image Upload:** Supports drag-and-drop or clipboard.
* **Arabic Layouts:** Right-to-Left formatting automatically.
* **Data Payload:** Displays the raw, structured JSON output securely.

---

## 🔌 API Integration

The system is fully API-ready via FastAPI for headless backend operation.

### `POST /api/v1/extract`
Send an image file directly to the endpoint to receive the JSON payload. 

**cURL Example:**
```bash
curl -X POST "http://localhost:8000/api/v1/extract" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/path/to/test_id_image.jpg"
```

**Response Payload Example:**
```json
{
  "full_name": "...",
  "address_line1": "...",
  "birth_date": "...",
  "national_id": "...",
  "serial_number": "..."
}
```

---

## 📁 Project Structure

```text
egyptian-id-ocr/
├── api/                   # FastAPI routes and Handlers
├── models/                # Local offline weights for PyTorch
├── src/                   # AI Processing Pipeline
├── ui/                    # Gradio frontend interface
├── main.py                # Server entry point
└── pyproject.toml         # Dependency configurations
```

---
*Built to bring reliable, private, edge-computing AI to Egyptian administrative workflows.*
