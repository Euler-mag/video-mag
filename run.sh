#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -x .runtime/tools/scrcpy-linux-x86_64-v5.0.1/scrcpy ]]; then
  export PATH="$PWD/.runtime/tools/scrcpy-linux-x86_64-v5.0.1:$PATH"
fi
if [[ -x backend/.venv-gpu/bin/python && -z "${VIDEO_MAG_PYTHON:-}" ]]; then
  export VIDEO_MAG_PYTHON=backend/.venv-gpu/bin/python
fi
if [[ ! -x "${VIDEO_MAG_PYTHON:-backend/.venv/bin/python}" || ! -d frontend/node_modules ]]; then
  echo 'Install dependencies first; see README.md.' >&2
  exit 1
fi
for port in 8000 5173; do
  if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
    echo "Port $port is already in use. Stop the existing server first." >&2
    exit 1
  fi
done
mkdir -p .runtime
${VIDEO_MAG_PYTHON:-backend/.venv/bin/python} -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --no-access-log --timeout-graceful-shutdown 3 > .runtime/backend.log 2>&1 &
backend_pid=$!
(cd frontend && exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 --strictPort) > .runtime/frontend.log 2>&1 &
frontend_pid=$!
cleanup() {
  kill "$frontend_pid" "$backend_pid" 2>/dev/null || true
  wait "$frontend_pid" "$backend_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM
printf 'Starting Video Mag…\n'
ready=false
for ((attempt = 0; attempt < 120; attempt++)); do
  if ! kill -0 "$backend_pid" 2>/dev/null || ! kill -0 "$frontend_pid" 2>/dev/null; then
    echo 'Startup failed. Server logs:' >&2
    tail -n 30 .runtime/backend.log .runtime/frontend.log >&2
    exit 1
  fi
  if curl --noproxy '*' -fsS --max-time 1 http://127.0.0.1:8000/openapi.json >/dev/null 2>&1 &&
     curl --noproxy '*' -fsS --max-time 1 http://127.0.0.1:5173/ >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 0.5
done
if [[ "$ready" != true ]]; then
  echo 'Startup timed out. See .runtime/backend.log and .runtime/frontend.log.' >&2
  exit 1
fi
printf 'Video Amplification: http://127.0.0.1:5173\nLogs: .runtime/backend.log and .runtime/frontend.log\nPress Ctrl+C to stop.\n'
wait -n "$backend_pid" "$frontend_pid"
