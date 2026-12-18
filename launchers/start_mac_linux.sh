#!/usr/bin/env bash
# Open Voice Bank 1-Click Local Launcher (macOS / Linux)
# Apache-2.0 AS-IS free software; not a medical device.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

if [ ! -d ".venv" ]; then
  echo "Setting up local Python environment (first run only)..."
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e ".[gpu]"
fi

BANK_DIR="${1:-$ROOT/my_voice_bank}"
if [ ! -f "$BANK_DIR/voice_bank.json" ]; then
  echo "No trained voice bank found at $BANK_DIR yet."
  echo "Run: .venv/bin/ovb prepare --input-dir ./recordings --work-dir ./ds && .venv/bin/ovb train --manifest ./ds/dataset_manifest.json --out-dir \"$BANK_DIR\""
  exit 1
fi

URL="http://127.0.0.1:8788"
(sleep 2 && (xdg-open "$URL" >/dev/null 2>&1 || open "$URL" >/dev/null 2>&1 || true)) &
exec .venv/bin/ovb serve --bank "$BANK_DIR" --port 8788
