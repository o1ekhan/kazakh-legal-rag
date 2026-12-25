# Opens the chat interface at http://localhost:8501
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
& .venv\Scripts\python.exe -X utf8 -m streamlit run streamlit_app.py
