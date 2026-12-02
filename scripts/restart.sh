#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/root/soi-chi-city"
SERVICE="threads-extract-web.service"
HEALTH_URL="http://127.0.0.1:8080/"

DO_PULL=false
DO_SYNC=false
DO_LOGS=false

for arg in "$@"; do
  case "$arg" in
    --pull) DO_PULL=true; DO_SYNC=true ;;
    --sync) DO_SYNC=true ;;
    --logs) DO_LOGS=true ;;
    -h|--help)
      cat <<'EOF'
Usage: restart-threads [--sync] [--pull] [--logs]
  (no flags)  Restart threads-extract-web and verify it responds on 127.0.0.1:8080
  --sync      Run `uv sync` before restarting (use after changing dependencies)
  --pull      Run `git pull --ff-only` and `uv sync` before restarting
  --logs      Tail live logs after restart (or run alone with `journalctl -u threads-extract-web -f`)
EOF
      exit 0
      ;;
    *)
      echo "Unknown option: $arg (use --help)" >&2
      exit 1
      ;;
  esac
done

cd "$APP_DIR"

if $DO_PULL; then
  echo "==> Pulling latest code..."
  git pull --ff-only
fi

if $DO_SYNC; then
  echo "==> Syncing Python dependencies (uv sync)..."
  uv sync
fi

echo "==> Restarting $SERVICE..."
systemctl restart "$SERVICE"

echo -n "==> Waiting for server to be ready"
for _ in $(seq 1 30); do
  if ! systemctl is-active --quiet "$SERVICE"; then
    echo " FAILED"
    echo "Service crashed during startup. Recent logs:" >&2
    journalctl -u "$SERVICE" -n 40 --no-pager >&2
    exit 1
  fi
  if curl -fs -o /dev/null "$HEALTH_URL"; then
    echo " OK"
    systemctl status "$SERVICE" --no-pager --lines=5
    if $DO_LOGS; then
      exec journalctl -u "$SERVICE" -f
    fi
    exit 0
  fi
  echo -n "."
  sleep 1
done

echo " TIMEOUT"
echo "Server did not respond at $HEALTH_URL within 30s. Recent logs:" >&2
journalctl -u "$SERVICE" -n 40 --no-pager >&2
exit 1
