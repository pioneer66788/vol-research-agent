@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\volagent.exe" (
 echo Install the project first. See README.md
 pause
 exit /b 1
)
echo Open http://127.0.0.1:8000/ in your browser. Press Ctrl+C to stop.
".venv\Scripts\volagent.exe" serve --model offline
pause
