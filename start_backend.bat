@echo off
cd /d "%~dp0backend"

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
    echo Creating Python 3.13 virtual environment...
    py -3.13 -m venv --system-site-packages .venv 2>nul
    if not exist "%PYTHON_EXE%" (
        python -m venv --system-site-packages .venv
    )
)

"%PYTHON_EXE%" -c "import fastapi, uvicorn, multipart, PIL, numpy" 2>nul
if errorlevel 1 (
    echo Installing Python dependencies...
    "%PYTHON_EXE%" -m pip install -r requirements.txt
)

echo Initializing MobileNetV2 and EfficientNetB0 models...
"%PYTHON_EXE%" setup_models.py
echo Starting FastAPI Server on http://localhost:8001 ...
"%PYTHON_EXE%" app.py
pause
 