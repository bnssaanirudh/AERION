#!/usr/bin/env bash
set -euo pipefail
echo "[AERION] Installing Python dependencies..."
python3 -m pip install --upgrade pip
python3 -m pip install -r requirements.txt
echo "[AERION] Running unit & security regression tests..."
python3 -m unittest discover -s tests
echo "[AERION] Running secret scan..."
python3 -c "from aerion.security_v09 import scan_for_secrets; hits=scan_for_secrets('.'); assert not hits, hits; print('secret_scan_ok')"
echo "[AERION] Done. Launch dashboard with: python3 -m aerion.dashboard"
