"""Ponto de entrada para a interface Streamlit do projeto.

Execute com:
    streamlit run run_frontend.py
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from sms_spam_ai.frontend import main  # noqa: E402


if __name__ == "__main__":
    main()
