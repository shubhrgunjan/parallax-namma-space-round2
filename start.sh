#!/bin/bash
# start.sh — build the web app (if needed) and run the Parallax server.
#   ./start.sh            → http://localhost:8000
#   PORT=9000 ./start.sh
set -euo pipefail
cd "$(dirname "$0")"

PY=python3
if [ -x .venv/bin/python ]; then PY=.venv/bin/python; fi
if ! "$PY" -c "import fastapi, uvicorn, requests, numpy" 2>/dev/null; then
    echo "Installing backend dependencies into .venv …"
    python3 -m venv .venv
    PY=.venv/bin/python
    "$PY" -m pip install -q -r server/requirements.txt
fi

if [ ! -f web/dist/index.html ] || [ -n "$(find web/app web/components web/engine web/lib web/package.json web/next.config.ts -newer web/dist/index.html 2>/dev/null | head -1)" ]; then
    echo "Building web app …"
    (cd web && { [ -d node_modules ] || npm install --no-audit --no-fund; } && npm run build >/dev/null)
fi

echo "Parallax → http://localhost:${PORT:-8000}"
exec "$PY" -m uvicorn server.app:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
