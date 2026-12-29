# Reproducible AERION v0.7 installation, verification & demo workflow (Windows PowerShell).
$ErrorActionPreference = "Stop"

python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python firmware/export.py
python firmware/export.py --model orient_robust_uci_clean --full-prefixes --output firmware/weights_orient_robust.h
python -m aerion.v2_transport --model orient_robust_uci_clean --windows 16 --offset-ms 12345
python -m aerion.net_bench_v073 --model orient_robust_uci_clean --output "$env:TEMP\aerion_net_bench.json"

Write-Host "Starting AERION ops dashboard at http://127.0.0.1:9126 ..."
python -m aerion.dashboard --port 9126
