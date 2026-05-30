@echo off

cd /d %~dp0\..

set "PYTHONPATH=%CD%\src;%PYTHONPATH%"

if exist .venv\Scripts\python.exe (
    .venv\Scripts\python.exe -m mille_euros_transcript %*
) else (
    python -m mille_euros_transcript %*
)
