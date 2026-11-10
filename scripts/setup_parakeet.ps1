$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Test-Path -LiteralPath '.venv-parakeet-win')) {
    uv venv --python 3.12 .venv-parakeet-win
    if ($LASTEXITCODE -ne 0) { throw 'Parakeet environment creation failed' }
}
if (-not (Test-Path -LiteralPath '.venv-parakeet-win\Scripts\python.exe')) {
    throw 'Existing Parakeet environment is incomplete; inspect it before continuing.'
}
uv pip install --python .venv-parakeet-win\Scripts\python.exe 'nemo_toolkit[asr]==2.7.0' 'torch==2.11.0+cu128' 'torchaudio==2.11.0+cu128' --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
if ($LASTEXITCODE -ne 0) { throw 'NeMo ASR installation failed' }
