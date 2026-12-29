#!/usr/bin/env bash
set -euo pipefail

BACKEND_HOST="${BACKEND_HOST:-127.0.0.1}"
BACKEND_PORT="${BACKEND_PORT:-8000}"
PUBLIC_PORT="${PORT:-7860}"
export API_BASE_URL="${API_BASE_URL:-http://${BACKEND_HOST}:${BACKEND_PORT}}"

echo "[start.sh] Starting FastAPI backend on ${BACKEND_HOST}:${BACKEND_PORT}..."
uvicorn backend.main:app \
  --host "${BACKEND_HOST}" \
  --port "${BACKEND_PORT}" \
  --workers 1 &
BACKEND_PID=$!

cleanup() {
  echo "[start.sh] Stopping backend (PID ${BACKEND_PID})..."
  kill "${BACKEND_PID}" 2>/dev/null || true
  wait "${BACKEND_PID}" 2>/dev/null || true
}
trap cleanup SIGINT SIGTERM EXIT

# Wait up to 60s for FastAPI health endpoint
for i in $(seq 1 60); do
  if curl -fsS "http://${BACKEND_HOST}:${BACKEND_PORT}/health" >/dev/null 2>&1; then
    echo "[start.sh] FastAPI backend is ready."
    break
  fi
  if ! kill -0 "${BACKEND_PID}" 2>/dev/null; then
    echo "[start.sh] ERROR: FastAPI backend exited unexpectedly."
    exit 1
  fi
  sleep 1
done

echo "[start.sh] Starting Streamlit frontend on 0.0.0.0:${PUBLIC_PORT}..."
exec streamlit run frontend/app.py \
  --server.address 0.0.0.0 \
  --server.port "${PUBLIC_PORT}" \
  --server.headless true \
  --server.fileWatcherType none \
  --browser.gatherUsageStats false
