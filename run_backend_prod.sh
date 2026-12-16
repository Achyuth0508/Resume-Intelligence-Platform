#!/bin/sh
set -e
exec uvicorn app.api:app --host 0.0.0.0 --port "${PORT:-8000}" --workers 1 --proxy-headers
