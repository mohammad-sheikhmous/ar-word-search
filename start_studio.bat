@echo off
rem A double click starts the application. The virtual environment is used when there is one.
cd /d "%~dp0"
set PY=python
if exist ".venv\Scripts\python.exe" set PY=".venv\Scripts\python.exe"
%PY% -c "import PySide6, cv2, numpy, PIL" 2>nul
if errorlevel 1 (
    echo The first start installs the needed packages ...
    %PY% -m pip install -r requirements-studio.txt
    if errorlevel 1 ( pause & exit /b 1 )
)
%PY% -m studio %*
if errorlevel 1 pause
