$ErrorActionPreference = "Stop"
Write-Host "[AERION] Installing Python dependencies..."
python -m pip install -r requirements.txt
Write-Host "[AERION] Running unit & security regression tests..."
python -m unittest discover -s tests
Write-Host "[AERION] Running secret scan..."
python -c "from aerion.security_v09 import scan_for_secrets; hits=scan_for_secrets('.'); assert not hits, hits; print('secret_scan_ok')"
Write-Host "[AERION] Done. Launch dashboard with: python -m aerion.dashboard"
