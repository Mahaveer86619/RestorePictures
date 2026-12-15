@echo off
setlocal
cd /d "%~dp0"
title RestorePictures

if not exist ".venv\Scripts\python.exe" (
  echo Setting up for the first time. This takes a few minutes.
  python -m venv .venv || goto :nopython
  ".venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
  ".venv\Scripts\python.exe" -m pip install --quiet -r requirements.txt || goto :badinstall
  echo Done.
  echo.
)

echo RestorePictures is starting on http://127.0.0.1:8765
echo Leave this window open. Close it or press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m restorepictures ui
goto :eof

:nopython
echo.
echo Python was not found. Install Python 3.11 or newer, then run this again.
pause
goto :eof

:badinstall
echo.
echo Could not install the requirements. Check your internet connection.
pause
