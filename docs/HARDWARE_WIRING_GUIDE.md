# AERION Physical Wiring Guide (ESP32 DevKit ↔ MPU6050)

> **Scope update:** This is historical/optional reference material. The current integrated RC2 is a hardware-free software research project; physical qualification is outside scope (0/15 executed), no hardware purchase or use is planned. For current acceptance and TLS status see [software release scope](SOFTWARE_RELEASE_SCOPE.md).

## Default Pin Assignment

| MPU6050 / GY-521 Pin | ESP32 DevKit Pin | Signal | Notes |
| :--- | :--- | :--- | :--- |
| `VCC` | `3V3` | Power | Use **3.3 V** rail. Verify your breakout has a regulator if using 5 V; bare MPU6050 chips are 3.3 V max. |
| `GND` | `GND` | Ground | Common reference ground required. |
| `SDA` | `GPIO 21` | I2C Data | Default; override via `-DAERION_I2C_SDA=<pin>`. |
| `SCL` | `GPIO 22` | I2C Clock | Default; override via `-DAERION_I2C_SCL=<pin>`. |
| `AD0` | `GND` | Address | Selects I2C address `0x68` (`3V3` selects `0x69`; override via `-DAERION_MPU_ADDR=0x69`). |
| `INT` | *(unconnected)* | Interrupt | Optional; current firmware polls deterministically at 50 Hz (`20,000 us`). |
| `XDA` / `XCL` | *(unconnected)* | Aux I2C | Unused. |

## Electrical & Mechanical Guidelines

1. **Pull-up resistors:** GY-521 boards typically include 4.7 kΩ pull-ups to 3.3 V on `SDA` and `SCL`. If using a bare module or wires longer than ~15 cm, add external 4.7 kΩ pull-ups to `3V3`.
2. **Decoupling:** Keep jumpers short (< 10 cm) to preserve clean 400 kHz I2C edges. For soak testing, mount the MPU6050 rigidly to the breadboard/enclosure to avoid vibration-induced false motion.
3. **Orientation convention for calibration (`C`):** Mount the breakout flat on a level surface with the **silkscreen facing up (+Z pointing upward against gravity)** so stationary calibration produces `acc ≈ (0, 0, +1.0 g)` and `gyro ≈ (0, 0, 0) rad/s`.
4. **Wi-Fi credentials (optional `esp32dev_wifi_tls`):** Copy [`firmware/wifi_secrets.example.h`](../firmware/wifi_secrets.example.h) to `firmware/wifi_secrets.h` (gitignored!) and fill in `AERION_WIFI_SSID`, `AERION_WIFI_PASS`, `AERION_GW_HOST`, and the TLS certificate trust anchor, provisioned PSK and `AERION_TLS_PORT` (`9140`); see [secure transport setup](SECURE_TRANSPORT.md). For authenticated UDP use the existing RC2 default Wi-Fi environment and PSK. For historical UDP-only qualification explicitly build `esp32dev_wifi_legacy_udp` and set `AERION_GW_PORT` (`9130`). Never commit `wifi_secrets.h`.
5. **Power measurement (optional):** Never claim energy numbers without an inline INA219/Nordic PPK2/oscilloscope shunt measurement on the 3.3 V or USB rail.
