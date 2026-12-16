@echo off
if not exist "venv\Scripts\activate.bat" (
    python -m venv venv
)
call venv\Scripts\activate.bat
pip install -q -r requirements.txt
echo Backend: http://localhost:8000  ^|  API docs: http://localhost:8000/docs
python -m uvicorn app.api:app --reload --port 8000
pause
