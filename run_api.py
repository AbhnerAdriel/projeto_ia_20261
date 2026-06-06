"""Ponto de entrada para iniciar a API FastAPI do projeto."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

import uvicorn  # noqa: E402


if __name__ == "__main__":
    uvicorn.run(
        "sms_spam_ai.api:app",
        host="127.0.0.1",
        port=8000,
        reload=False,
    )
