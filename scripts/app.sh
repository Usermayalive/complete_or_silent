#!/bin/bash
# Start the Complete or Silent test app on http://127.0.0.1:8501 (this machine only).
# Needs uv (https://docs.astral.sh/uv/) and GEMINI_API_KEY in the environment.
cd "$(dirname "$0")/.."
PYTHONPATH=src exec uv run --no-project --python 3.11 --with streamlit --with numpy --with scipy \
  --with scikit-learn --with "pymupdf>=1.24,<2" --with openai --with anthropic --with python-docx --with pyarrow \
  streamlit run app/streamlit_app.py --server.address 127.0.0.1 "$@"
