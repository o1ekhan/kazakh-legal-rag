# Downloads the codes (only what is not cached), builds the corpus and syncs Zilliz.
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)

foreach ($step in 'fetch', 'corpus', 'index') {
    & .venv\Scripts\python.exe -X utf8 -m "legal_rag.$step"
    if ($LASTEXITCODE) { throw "legal_rag.$step failed" }
}
