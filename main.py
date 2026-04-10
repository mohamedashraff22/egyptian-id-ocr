"""Egyptian ID OCR — Application Entry Point."""

import uvicorn

from api.app import create_app

app = create_app()


def run():
    """Run the application server."""
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )


if __name__ == "__main__":
    run()
