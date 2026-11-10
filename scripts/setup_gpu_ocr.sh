#!/usr/bin/env bash
# Run in WSL Ubuntu from this project's directory.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ ! -e .venv-ocr ]; then
  uv venv --python 3.12 .venv-ocr
fi
if [ ! -x .venv-ocr/bin/python ]; then
  echo 'Existing OCR environment is incomplete; inspect it before continuing.' >&2
  exit 1
fi
uv pip install --python .venv-ocr/bin/python paddleocr==3.7.0
uv pip install --python .venv-ocr/bin/python paddlepaddle-gpu==3.3.1 \
  --index https://www.paddlepaddle.org.cn/packages/stable/cu126/ \
  --index-strategy unsafe-best-match
