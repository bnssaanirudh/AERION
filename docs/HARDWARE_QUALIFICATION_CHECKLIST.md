# AERION Physical Hardware Qualification Checklist

> **Scope update:** This is historical/optional reference material. The current integrated RC2 is a hardware-free software research project; physical qualification is outside scope (0/15 executed), no hardware purchase or use is planned. For current acceptance and TLS status see [software release scope](SOFTWARE_RELEASE_SCOPE.md).

Mark each stage `PASS` only after running against a **physically attached ESP32 + MPU6050** and saving the resulting JSON bundle under `evidence/v0.8/`.

| # | Stage | Command / Probe | Pass Criterion | Status (This Host) |
| :--- | :--- | :--- | :--- | :--- |
| 1 | ESP32 serial port discovery | `python -m aerion.hil_qualify --check-only` | USB-UART VID in `{10C4, 1A86, 0403, 303A}` detected | `PENDING_HARDWARE` |
| 2 | Firmware flash & startup | `hil_qualify.py --port <PORT> --flash` | Upload exit `0`; `AERION` banner & self-test match | `PENDING_HARDWARE` |
| 3 | MPU6050 `WHO_AM_I` detection | Serial `I` | `who=0x68` (or documented clone; never `0x00`/`0xFF`) | `PENDING_HARDWARE` |
| 4 | Stationary sensor calibration | Serial `C` | `CAL ok=1` flat face-up (`+Z` up) | `PENDING_HARDWARE` |
| 5 | Sensor-unit verification | Serial `U` | Finite values; `\|amag - 1.0\| <= 0.15 g`; `gmag <= 0.15 rad/s` | `PENDING_HARDWARE` |
| 6 | Continuous 50 Hz sampling | Serial `D` (≥10 s) | `48.5 <= Hz <= 51.5`; `jitter_p99 <= 5,000 us` | `PENDING_HARDWARE` |
| 7 | Ring-buffer diagnostics | Serial `S` | `drop=0`, `resets=0`, `mpu_err=0` during clean window | `PENDING_HARDWARE` |
| 8 | Recorded window replay vs Python | Serial `R` × 64+ real windows | `max_q_abs_error <= 2`; `100%` class agreement on `8/24/48 B` | `PENDING_HARDWARE` |
| 9 | Onboard feature latency | `REPLAY` `feat_us` | Real ESP32 `p50/p95/p99` recorded (`p95 < 20,000 us` preferred) | `PENDING_HARDWARE` |
| 10 | Encode & classify latency | `REPLAY` `enc_us`, `cls_us` | Real ESP32 `p50/p95/p99` recorded | `PENDING_HARDWARE` |
| 11 | Runtime memory monitoring | `INFO` / `STATS` | `heap_drop_bytes <= 2,048`; `min_free_heap` stable | `PENDING_HARDWARE` |
| 12 | Wi-Fi assoc & clock sync | Serial `W` | `connected=1`, `ok=1`, real RSSI/offset/RTT recorded | `PENDING_HARDWARE` |
| 13 | Real UDP gateway exchange | Live `GatewayV2` + ESP32 | Accepted ACKs, zero CRC failures, model-code match | `PENDING_HARDWARE` |
| 14 | Disconnect & recovery test | Pause/restore gateway | `LOCAL_FALLBACK` emitted during outage; reconnects after | `PENDING_HARDWARE` |
| 15 | Long-duration soak (≥10 min) | `--soak-seconds 600` | No crash/WDT reset, no heap leak, recovery verified | `PENDING_HARDWARE` |

## Sign-off Rules
- Never copy host Python, discrete-event simulation, or Linux `netem` numbers into this table.
- Commit only redacted evidence JSONs (no `wifi_secrets.h`, no raw datasets).

## RC2 secure transport addendum

The above 15 historical qualification gates remain unchanged, including the legacy UDP exchange. In addition, test TLS with the secure Wi-Fi build using [secure transport setup](SECURE_TRANSPORT.md): validate certificate and challenge/PSK rejection, accepted authenticated latent frames, measured ACK latency, disconnect and reconnect, 50 Hz stability and heap/flash overhead. Collect real device evidence before secure deployment.
