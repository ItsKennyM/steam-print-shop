#!/usr/bin/env bash
# One-time setup: creates .venv and installs the CAD libraries.
# Previews also need Node.js + Playwright (optional: use --no-render without them).
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
echo "Ready. Try:  .venv/bin/python models/name_plaque.py --name \"Ms. Rivera\""
