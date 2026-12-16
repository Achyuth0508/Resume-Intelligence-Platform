#!/bin/bash
set -e
if [ ! -d "venv" ]; then
    python3 -m venv venv
fi
source venv/bin/activate
pip install -q -r requirements.txt
echo "Backend: http://localhost:8000  |  API docs: http://localhost:8000/docs"
uvicorn app.api:app --reload --port 8000
