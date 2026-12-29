# AERION ESP32 Firmware (v0.6 baseline + v0.7.2 `orient_robust_v1` prototype)

> **Hardware status:** **PENDING PHYSICAL VERIFICATION.** Firmware compiles in CI
> and passes host C++ parity checks, but live MPU6050 acquisition timing, energy
> consumption, and Wi-Fi transport have **not** been measured on a physical
> ESP32 + MPU6050 yet.

## Build Environments

- **`esp32dev`** (default): v0.6 baseline (`baseline_v0.6`, 258 features, 8-byte head).
- **`esp32dev_orient_robust`**: v0.7.2 candidate (`orient_robust_uci_clean`, 331
  SO(3)-invariant features, full 8/24/48-byte heads).

All runtime buffers (`ImuRingBuffer<128>`, feature scratch, latent buffer) are
statically allocated with **zero heap allocation** in the acquisition and
inference loop. Large feature extraction temporaries are placed in `static`
storage to avoid overflowing the 8 KB ESP32 Arduino `loopTask` stack.

## Wiring (ESP32 DevKit ↔ MPU6050)

| MPU6050 Pin | ESP32 Default Pin | Notes |
|---|---|---|
| VCC | 3.3V | Do **not** power GY-521 raw 3.3V logic from 5V without regulator |
| GND | GND | Common ground |
| SDA | GPIO 21 | Override with `-DAERION_I2C_SDA=<pin>` |
| SCL | GPIO 22 | Override with `-DAERION_I2C_SCL=<pin>` |
| AD0 | GND | Selects I2C address `0x68` (override with `-DAERION_MPU_ADDR=0x69`) |

## Export, Verify & Flash

```sh
# 1. Export baseline v0.6 header + run host parity
python firmware/export.py
python -m firmware.verify

# 2. Export v0.7.2 orient_robust_v1 header (full 8/24/48-byte heads) + run host parity
python firmware/export.py --model orient_robust_uci_clean --full-prefixes --output firmware/weights_orient_robust.h
python -m firmware.verify --model orient_robust_uci_clean --uci-har uci_har.zip --output evidence/v0.7/firmware_parity_orient_robust.json

# 3. Compile & inspect flash/RAM usage for both environments
python -m platformio run -d firmware -e esp32dev
python -m platformio run -d firmware -e esp32dev_orient_robust
python -m platformio run -d firmware -e esp32dev -t size
python -m platformio run -d firmware -e esp32dev_orient_robust -t size

# 4. Flash (with ESP32 connected over USB)
python -m platformio run -d firmware -e esp32dev_orient_robust -t upload
python -m platformio device monitor -d firmware -b 115200
```

## Calibration Procedure

1. Place the ESP32 + MPU6050 stationary on a flat horizontal surface with **+Z facing up**.
2. Send serial command `C` at 115200 baud.
3. The driver averages 100 samples at 50 Hz (~2 s), removes mean gyroscope bias,
   and removes accelerometer bias while preserving `+1.0 g` on the Z axis.
4. Firmware replies `CAL ok=1 who=0x68` (or `ok=0` on I2C failure).

## Serial Modes (115200 baud)

- **`R` + 3,072 bytes (`float32[6][128]`, row-major):** Host-replay mode. Runs
  onboard feature extraction → normalization → 8/24/48-byte encoding and prints:
  `REPLAY win=... c8=... c24=... c48=... feat_us=... enc_us=... miss=... drop=... jitter_max=... resets=...`
  followed by `Q <comma-separated int8 latent>`.
- **`F` + `AERION_N_FEATURES * 4` bytes (`float32`):** Explicit feature-frame mode.
- **`C`:** Stationary flat MPU6050 recalibration.
- **Unprefixed legacy frame:** Preserved for v0.6 backward compatibility (prefer
  `'F'` for unambiguous framing when the first float byte could equal `'R'`, `'F'`,
  or `'C'`).

## Physical Validation Checklist (Pending Hardware)

- [ ] Confirm `WHO_AM_I` detection over I2C (`GPIO21`/`GPIO22`, 400 kHz).
- [ ] Run stationary calibration (`C`) and verify `acc_mag ≈ 1.00 g`, `gyro_mag < 0.05 rad/s`.
- [ ] Verify 50 Hz sampling stability (`max_jitter_us`, `missing_samples`, `window_resets`) over 10+ minutes.
- [ ] Replay 100+ recorded UCI HAR windows via `'R'` and confirm `Q` and `c8/c24/c48` match `firmware/verify.py`.
- [ ] Measure `feat_us` and `enc_us` on actual ESP32 silicon (never extrapolate from host CPU timings).
- [ ] Measure active/idle current draw with external power instrumentation before claiming energy numbers.

## Secure Wi-Fi (RC2 development)

The separate `esp32dev_wifi_tls` environment uses TLS and ASV9; the default Wi-Fi environment remains authenticated UDP; see [provisioning and validation](../docs/SECURE_TRANSPORT.md). For historical UDP testing explicitly use `esp32dev_wifi_legacy_udp`. The secure transport requires a trusted CA and locally provisioned PSK; missing configuration leaves local inference active.
