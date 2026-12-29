# Binary Protocols & HTTP API Reference (`v1.0.0-rc1`)

## 1. AERION v2 Binary Protocol (`aerion/protocol_v2.py`, `firmware/protocol_v2.h`)

Big-endian (network byte order) UDP frame. Total wire overhead including IPv4 (20 B) + UDP (8 B) = **`60 B`**.

| Offset | Size | Field | Type | Description |
| :--- | :--- | :--- | :--- | :--- |
| 0 | 4 | `magic` | `char[4]` | ASCII `"AERN"` |
| 4 | 1 | `version` | `uint8` | Protocol version (`2`) |
| 5 | 1 | `msg_type` | `uint8` | `1=DATA_LATENT`, `2=ACK`, `3=SYNC_REQ`, `4=SYNC_RESP`, `5=TELEMETRY`, `6=DATA_RAW` |
| 6 | 1 | `model_code` | `uint8` | Explicit model ID (see table below) |
| 7 | 1 | `flags` | `uint8` | `0x01=RETRY`, `0x02=LOCAL_FALLBACK`, `0x04=FRAGMENTED` |
| 8 | 4 | `stream` | `uint32` | Random/MAC-derived stream identifier |
| 12 | 4 | `window` | `uint32` | Monotonic window sequence ID |
| 16 | 8 | `deadline_ms` | `uint64` | Gateway-frame deadline (ms) |
| 24 | 2 | `layer_or_frag` | `uint16` | Layer or fragment index |
| 26 | 2 | `payload_len` | `uint16` | Payload bytes (`0..1200`) |
| 28 | `N` | `payload` | `bytes` | Message body |
| `28+N` | 4 | `crc32` | `uint32` | IEEE CRC32 over bytes `[0..28+N)` |

### Control Payloads
- **`ACK2` (17 B, `!4sQBHBB`):** tag `"ACK2"`, `rx_gw_ms`, `class_id`, `prefix_bytes`, `status` (`0=ACCEPTED`, `1=DUPLICATE`, `2=EXPIRED`, `3=MODEL_MISMATCH`), `model_code`.
- **`SYNQ` (12 B, `!4sQ`):** tag `"SYNQ"`, `t1_client_ms`.
- **`SYNR` (28 B, `!4sQQQ`):** tag `"SYNR"`, `t1`, `t2_gw_rx`, `t3_gw_tx`.
- **`TLM2` (20 B, `!4sIIIHH`):** tag `"TLM2"`, `windows_total`, `retries`, `reconnects`, `local_fallbacks`, `heap_free_kb`.

### Model Codes
| Code | `model_id` | Preprocess | Features |
| :--- | :--- | :--- | :--- |
| `0` | `v0.6_baseline` *(default)* | `baseline_v0.6` | 258 |
| `1` | `orient_robust_uci_clean` | `orient_robust_v1` | 331 |
| `2` | `hybrid_uci_clean` | `hybrid_v1` | 589 |
| `3` | `orient_robust_uci_aug` | `orient_robust_v1` | 331 |
| `4` | `hybrid_uci_aug` | `hybrid_v1` | 589 |
| `5` | `orient_robust_combined` | `orient_robust_v1` | 331 |
| `6` | `hybrid_combined` | `hybrid_v1` | 589 |
| `7` | `orient_robust_hhar_device_holdout` | `orient_robust_v1` | 331 |

## 2. Authenticated Session Envelope (`ASV9` + `ASH9`/`ASO9`, `aerion/security_v09.py` & `firmware/security_v09.h`)

Uses **mbedTLS** (`mbedtls_md_hmac` SHA-256) on ESP32 and stdlib `hmac`/`hashlib` in Python. Provides **integrity, authenticity, and replay protection** (NOT payload encryption on the wire). Legacy unauthenticated `PacketV2` is **rejected by default** and requires explicit opt-in (`require_auth=False` on Python gateway; `-DAERION_ALLOW_LEGACY_V2_DEV=1` on ESP32).

### Session Handshake Frames (PSK-Authenticated)
- **`ASH9` Hello (Client → Gateway, `22 + dev_len + 16 B`):** `magic="ASH9"`, `ver=9`, `dev_len(1)`, `client_nonce(16)`, `device_id(N)`, `tag(16) = HMAC-SHA256(psk, body)[:16]`.
- **`ASO9` OK (Gateway → Client, `65 B`):** `magic="ASO9"`, `ver=9`, `session_id(8)`, `client_nonce(16)`, `server_nonce(16)`, `ttl_s(4)`, `tag(16) = HMAC-SHA256(psk, body)[:16]`.
- **Key derivation:** `session_key = HKDF-SHA256(psk, salt=client_nonce||server_nonce, info="AERION-V09-SESS:"||device_id, len=32)`.

### `ASV9` Data/ACK Envelope (`39 + M B`)

| Offset | Size | Field | Description |
| :--- | :--- | :--- | :--- |
| 0 | 4 | `magic` | ASCII `"ASV9"` |
| 4 | 1 | `version` | `9` |
| 5 | 8 | `session_id` | CSPRNG 64-bit session ID |
| 13 | 8 | `seq` | Monotonic per-session sequence (checked via 64-pkt RFC 6479 bitmask) |
| 21 | 2 | `inner_len` | Wrapped `PacketV2` length (`1..1232`) |
| 23 | `M` | `inner` | Raw `PacketV2` bytes |
| `23+M` | 16 | `tag` | Truncated **HMAC-SHA256** (128-bit) verified constant-time |

## 3. ESP32 Serial HIL Commands (115200 baud, `firmware/firmware.ino`)

| Cmd | Payload | Response | Purpose |
| :--- | :--- | :--- | :--- |
| `I` | *(none)* | `INFO chip=... rev=... mac=... model=... heap=... who=0x..` | Board, firmware & sensor ID |
| `S` | *(none)* | `STATS win=... pushed=... miss=... drop=... irreg=... jitter_max=... resets=...` | Ring-buffer, heap & Wi-Fi diagnostics |
| `U` | *(none)* | `UNIT ok=... who=0x.. ax=... amag=... gx=... gmag=...` | Single calibrated IMU unit check |
| `C` | *(none)* | `CAL ok=... who=0x..` | Stationary flat calibration (`+Z` up) |
| `D` | *(none)* | `STREAM_RAW on=0\|1` + `SAMPLE dt_us=...` | Toggle 50 Hz timing-delta stream |
| `W` | *(none)* | `WIFI_STAT ok=... connected=... rssi=... ip=... offset_ms=... rtt_ms=...` | Wi-Fi & clock-sync diagnostic |
| `R` | `3072 B float32[6][128]` | `REPLAY win=... c8=... c24=... c48=... feat_us=... enc_us=... cls_us=... heap=...` + `Q ...` | Recorded window replay & latency |
| `F` | `N_FEAT * 4 B float32` | `<class_id>` | Explicit feature-frame inference |

## 4. Dashboard HTTP API (`aerion/dashboard.py`, default `127.0.0.1:9126`)

All JSON responses set `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Cache-Control: no-store`.

| Method & Path | Status | Description |
| :--- | :--- | :--- |
| `GET /` | `200` | Dark edge-ops dashboard HTML (`monitor.html`) |
| `GET /healthz` | `200` | Liveness probe (`{"status": "ok", "version": "0.9", "uptime_s": ..., "history_count": ...}`) |
| `GET /readyz` | `200` / `503` | Readiness probe (`503` when shutting down or model unloaded) |
| `GET /api/overview` | `200` | Combined status, dataset availability & model summary |
| `GET /api/models` | `200` | Registry manifest with pinned SHA-256 hashes |
| `GET /api/history` | `200` | In-session UDP loopback experiment history |
| `GET /api/export/history.json` | `200` | Downloadable JSON history |
| `GET /api/export/history.csv` | `200` | Downloadable CSV history |
| `GET /api/sensors/sample?index=0` | `200` | Real UCI HAR test window (explicitly reports `unavailable` if `uci_har.zip` absent) |
| `GET /api/evidence/<key>` | `200` / `404` | Keys: `frozen`, `combined`, `holdout`, `network`, `loopback`, `parity`, `parity_v06`, `status` |
| `POST /run/<fault>/<retry>?model=<id>` | `200` / `400` / `403` | Streams NDJSON live UDP loopback trial (`fault` ∈ `{clean, drop_first_data, drop_first_ack, disconnect}`, `retry` ∈ `{0, 1}`). Requires matching `Host` and `Origin` headers. |
