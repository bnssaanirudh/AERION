# AERION Physical Hardware Troubleshooting Guide

> **Scope update:** This is historical/optional reference material. The current integrated RC2 is a hardware-free software research project; physical qualification is outside scope (0/15 executed), no hardware purchase or use is planned. For current acceptance and TLS status see [software release scope](SOFTWARE_RELEASE_SCOPE.md).

| Symptom | Likely Cause | Fix / Diagnostic Command |
| :--- | :--- | :--- |
| No ESP32 port found by `hil_qualify.py` | Missing USB-UART driver (CP210x / CH340) or charge-only USB cable | Swap to a data-capable USB cable; install Silicon Labs CP210x or WCH CH340 driver; verify Device Manager / `ls /dev/ttyUSB* /dev/ttyACM*`. Bluetooth `COM` ports are ignored automatically. |
| `pio run -t upload` fails with `Failed to connect` | ESP32 not entering bootloader | Hold `BOOT` while pressing `EN`/`RST`, release `EN`, then release `BOOT` when `Connecting...` appears. |
| `INFO` shows `who=0x00` or `who=0xFF` | Wiring error, swapped `SDA`/`SCL`, wrong `AD0`, or unpowered breakout | Verify `3V3`/`GND` continuity, `GPIO21→SDA`, `GPIO22→SCL`, `AD0→GND` (`0x68`) or `3V3` (`0x69`). Check pull-up resistors. |
| `INFO` shows `who=0x70`, `0x72`, or `0x98` | MPU6500 or clone silicon | Driver accepts non-`0x00`/`0xFF` IDs, warns in `hil_qualify.py`, and verifies units via stage 5 (`U`). Confirm stationary `amag ≈ 1.00 g`. |
| `UNIT` fails (`amag` far from `1.00 g` or `gmag > 0.15 rad/s`) | Board moved during calibration or upside-down | Lay flat with `+Z` facing up, hold completely still, send `C` again, re-check `U`. |
| High 50 Hz jitter (`p99 > 5,000 us`) or `miss > 0` | Heavy serial printing (`D` stream at 115200 baud) or long I2C stalls | Ensure wires < 10 cm; raise baud only if needed; check `STATS` without `D` raw stream active for baseline jitter. |
| `REPLAY` reports `ERR incomplete_window` | USB serial timeout or baud mismatch | Confirm `115200` baud, no competing serial monitor open, and full 3,072-byte row-major `float32[6][128]` payload. |
| `REPLAY` class/latent mismatch vs Python | Wrong model header flashed | Verify `INFO` output matches `--model` (`v0.6_baseline` vs `orient_robust_uci_clean`, `feat=258` vs `feat=331`). Re-export header with `firmware/export.py`. |
| `WIFI_STAT ok=0 disabled=1` | Built with `esp32dev` or `esp32dev_orient_robust` | Flash `esp32dev_wifi_tls` for TLS or `esp32dev_wifi_orient_robust` for authenticated UDP with gitignored `firmware/wifi_secrets.h` populated. |
| `WIFI_STAT connected=1 ok=0` | Firewall, certificate, clock, PSK or wrong `AERION_GW_HOST` | For TLS check [secure transport setup](SECURE_TRANSPORT.md) and TCP port 9140; legacy UDP requires explicit legacy build and UDP port 9130. Ensure ESP32 and host share the same 2.4 GHz subnet (ESP32 does not support 5 GHz Wi-Fi). |
| `min_heap` drops continuously during soak | Unintended dynamic allocation or Wi-Fi buffer leak | Stop and inspect `STATS` snapshots; AERION loop must remain zero-heap-allocation. |
