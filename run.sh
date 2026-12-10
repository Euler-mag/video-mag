#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

UI_MODE="rust"
case "${1:-}" in
  "")
    ;;
  --web)
    UI_MODE="web"
    ;;
  --backend|--backend-only)
    UI_MODE="backend"
    ;;
  -h|--help)
    cat <<'EOF'
Usage: ./run.sh [--web | --backend]
  (default)        Build/launch the GPU backend (:8000) and native Rust desktop UI
  --web            Launch the GPU backend (:8000) and Vite React UI (:5173)
  --backend        Launch only the GPU FastAPI backend (:8000)
EOF
    exit 0
    ;;
  *)
    echo "Unknown option: $1 (try --help)" >&2
    exit 2
    ;;
esac

if [[ -x .runtime/tools/scrcpy-linux-x86_64-v5.0.1/scrcpy ]]; then
  export PATH="$PWD/.runtime/tools/scrcpy-linux-x86_64-v5.0.1:$PATH"
fi
if [[ -x backend/.venv-gpu/bin/python && -z "${VIDEO_MAG_PYTHON:-}" ]]; then
  export VIDEO_MAG_PYTHON=backend/.venv-gpu/bin/python
fi
if [[ ! -x "${VIDEO_MAG_PYTHON:-backend/.venv/bin/python}" ]]; then
  echo 'Install backend dependencies first; see README.md.' >&2
  exit 1
fi

if [[ -n "$(ss -H -ltn "sport = :8000")" ]]; then
  echo "Port 8000 is already in use. Stop the existing server first." >&2
  exit 1
fi

if [[ "$UI_MODE" == "web" ]]; then
  if [[ ! -d frontend/node_modules ]]; then
    echo 'Install frontend dependencies first; see README.md.' >&2
    exit 1
  fi
  if [[ -n "$(ss -H -ltn "sport = :5173")" ]]; then
    echo "Port 5173 is already in use. Stop the existing server first." >&2
    exit 1
  fi
elif [[ "$UI_MODE" == "rust" ]]; then
  if command -v cargo >/dev/null 2>&1; then
    printf 'Building VideoMag Rust desktop UI (release)…\n'
    cargo build --release --manifest-path desktop/Cargo.toml
  elif [[ ! -x desktop/target/release/videomag-desktop ]]; then
    echo 'Rust toolchain (cargo) not found and no prebuilt desktop binary exists. Install Rust or run with --web.' >&2
    exit 1
  fi
fi

mkdir -p .runtime
${VIDEO_MAG_PYTHON:-backend/.venv/bin/python} -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --no-access-log --timeout-graceful-shutdown 3 > .runtime/backend.log 2>&1 &
backend_pid=$!

frontend_pid=""
cleanup() {
  if [[ -n "$frontend_pid" ]]; then
    kill "$frontend_pid" 2>/dev/null || true
    wait "$frontend_pid" 2>/dev/null || true
  fi
  kill "$backend_pid" 2>/dev/null || true
  wait "$backend_pid" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM

printf 'Starting VideoMag backend…\n'
ready=false
for ((attempt = 0; attempt < 120; attempt++)); do
  if ! kill -0 "$backend_pid" 2>/dev/null; then
    echo 'Backend startup failed. Logs:' >&2
    tail -n 30 .runtime/backend.log >&2
    exit 1
  fi
  if curl --noproxy '*' -fsS --max-time 1 http://127.0.0.1:8000/openapi.json >/dev/null 2>&1; then
    ready=true
    break
  fi
  sleep 0.3
done

if [[ "$ready" != true ]]; then
  echo 'Backend startup timed out. See .runtime/backend.log.' >&2
  exit 1
fi

if [[ "$UI_MODE" == "web" ]]; then
  (cd frontend && exec node node_modules/vite/bin/vite.js --host 127.0.0.1 --port 5173 --strictPort) > .runtime/frontend.log 2>&1 &
  frontend_pid=$!
  printf 'Video Amplification (Web UI): http://127.0.0.1:5173\nLogs: .runtime/backend.log and .runtime/frontend.log\nPress Ctrl+C to stop.\n'
  wait -n "$backend_pid" "$frontend_pid"
elif [[ "$UI_MODE" == "backend" ]]; then
  printf 'Backend ready on http://127.0.0.1:8000 (log: .runtime/backend.log)\nPress Ctrl+C to stop.\n'
  wait "$backend_pid"
else
  printf 'Backend ready on http://127.0.0.1:8000 (log: .runtime/backend.log)\nLaunching VideoMag Native Rust UI…\n'
  VIDEO_MAG_BACKEND=http://127.0.0.1:8000 desktop/target/release/videomag-desktop
fi
