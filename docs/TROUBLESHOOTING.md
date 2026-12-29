# AERION Unified Troubleshooting Guide

For physical ESP32 + MPU6050 wiring, `WHO_AM_I`, I2C, calibration, and Wi-Fi issues, see **[`docs/HARDWARE_TROUBLESHOOTING.md`](HARDWARE_TROUBLESHOOTING.md)**.

## Software, Tests, Dashboard & Docker

| Symptom | Cause | Fix |
| :--- | :--- | :--- |
| `ModuleNotFoundError: numpy` | Dependencies not installed | Run `python -m pip install -r requirements.txt` (or `scripts/install.sh` / `scripts/install.ps1`). |
| `uci_har.zip` unavailable in dashboard/bench | Raw datasets are gitignored | Fetch via `python -m aerion.fetch_data uci_har.zip` (verifies SHA-256). Without it, `net_bench_v08` explicitly tags `raw_fallback_no_archive`. |
| `POST /run/...` returns `403` | CSRF `Host`/`Origin` mismatch | Open `http://127.0.0.1:9126` (exact match with server bind host/port). |
| Port `9126` already in use | Previous dashboard running | Pass `--port 9127` or stop the previous process. |
| `GET /readyz` returns `503` | Server shutting down or model failed to load | Confirm `evidence/encoder.npz` exists and inspect startup logs. |
| `scripts/run_netem_matrix.sh` fails on Windows | Requires Linux `tc netem` + `CAP_NET_ADMIN` | Run inside WSL Ubuntu or Linux with `sudo` / `CAP_NET_ADMIN`. |
| `scripts/*.sh` fails with `\r: command not found` | CRLF checkout on Windows | Strip CR via `sed -i 's/\r$//' scripts/<name>.sh` before running under bash. |
| `ERR_BAD_MAC` / `ERR_REPLAY_DETECTED` in v0.9 | Tampered envelope, mismatched PSK, or reused sequence | Re-establish session via `create_device_session()` with a fresh CSPRNG nonce. |
| `Docker` build fails or `/healthz` unhealthy | Wrong port or stale image | Run `docker compose up --build` and check `docker compose logs aerion-gateway`. |
| `g++` parity scripts fail | No C++ compiler installed on Windows host | Run inside WSL Ubuntu or Linux (`sudo apt install g++`). |
