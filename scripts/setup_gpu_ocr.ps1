$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path -LiteralPath '.venv-ocr-win')) {
    uv venv --python 3.12 .venv-ocr-win
    if ($LASTEXITCODE -ne 0) { throw 'OCR environment creation failed' }
}
if (-not (Test-Path -LiteralPath '.venv-ocr-win\Scripts\python.exe')) {
    throw 'Existing OCR environment is incomplete; inspect it before continuing.'
}
uv pip install --python .venv-ocr-win\Scripts\python.exe paddleocr==3.7.0 'https://paddle-whl.cdn.bcebos.com/stable/cu126/paddlepaddle-gpu/paddlepaddle_gpu-3.3.1-cp312-cp312-win_amd64.whl'
if ($LASTEXITCODE -ne 0) { throw 'GPU OCR installation failed' }
