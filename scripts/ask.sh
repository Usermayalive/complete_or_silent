#!/bin/bash
# Ask questions about a document from the terminal:  scripts/ask.sh FILE ["question"] [--json]
cd "$(dirname "$0")/.."
PYTHONPATH=src exec uv run --no-project --python 3.11 --with numpy --with scipy --with scikit-learn \
  --with "pymupdf>=1.24,<2" --with openai --with anthropic --with python-docx --with pyarrow \
  python -m gnn_pruner.certify.ask "$@"
