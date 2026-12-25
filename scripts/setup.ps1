# Creates .venv and installs the pinned dependencies. Run once from any folder.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

if (-not (Test-Path .venv)) { py -3.12 -m venv .venv }
$python = '.venv\Scripts\python.exe'

# The default Windows build of PyTorch has no GPU support.
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    & $python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
    if ($LASTEXITCODE) { throw 'PyTorch installation failed' }
}
& $python -m pip install -r requirements.txt
if ($LASTEXITCODE) { throw 'Dependency installation failed' }
& $python -m pip install --no-deps -e .
if ($LASTEXITCODE) { throw 'Project installation failed' }

if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host 'Created .env: fill in the Zilliz and LLM settings.'
}
