# AERION System Architecture (`v1.0.0-rc1`)

AERION is a deadline-aware edge-inference and adaptive transport framework designed around **nested quantized latent representations** (`8 / 24 / 48` int8 bytes), **embedded zero-heap C++17 firmware**, **strict evidence separation**, and **reproducible cross-device benchmarking**.

## End-to-End Architecture

```mermaid
flowchart LR
  subgraph Edge["Edge Node (ESP32 + MPU6050 / Virtual Sender)"]
    IMU["MPU6050 50 Hz IMU\n(3-axis acc g, gyro rad/s)"] --> RB["Static Ring Buffer\n128 samples (2.56 s)"]
    RB --> FE["Feature Extractor\nbaseline_v0.6 (258)\norient_robust_v1 (331)\nhybrid_v1 (589)"]
    FE --> ENC["Tanh MLP Encoder\n96 hidden -> 48-D int8\nQAT / STE"]
    ENC --> POL["Policy Executor\npolicy_v082.h\n8 / 24 / 48 B + retry + fallback"]
    ENC -. "local fallback" .-> LCLS["On-device Heads\n8 / 24 / 48 B"]
  end

  subgraph Wire["Transport & Hardening Layer"]
    POL --> P2["PacketV2 (AERN v2)\n28 B hdr + payload + 4 B CRC32"]
    P2 --> AUTH["ASV9 AuthEnvelope (Python v0.9)\nHKDF-SHA256 + 16 B HMAC-SHA256\n64-pkt Replay Window"]
  end

  subgraph Gateway["Gateway & Ops Plane"]
    AUTH --> GW["HardenedGatewayV09\nLRU dedup + rate limit\natomic checkpoint + /healthz /readyz"]
    GW --> CLS["Prefix Heads\n8 / 24 / 48 B classifiers"]
    GW --> DASH["Dark Ops Dashboard\n127.0.0.1:9126\nNDJSON live stream + CSV/JSON export"]
  end

  CLS -- "ACK2 (rx_ms, cls, prefix, status)" --> POL
  Edge -- "SYNQ / SYNR (NTP offset) + TLM2" --> GW
```

## Module Map

| Layer | Key Files | Responsibility |
| :--- | :--- | :--- |
| Data & Splits | `aerion/data.py`, `aerion/hhar.py`, `aerion/splits.py`, `aerion/augment.py` | Official SHA-256 verified UCI HAR & HHAR loaders, subject-disjoint & device-holdout manifests, deterministic SO(3)/noise/rate augmentation (train only). |
| Preprocessing & Models | `aerion/preprocess.py`, `aerion/model.py`, `aerion/train.py`, `aerion/train_v07.py`, `aerion/registry.py` | `baseline_v0.6` (258), `orient_robust_v1` (331), `hybrid_v1` (589); QAT/STE 48-D int8 encoder; pinned SHA-256 model registry (`v0.6_baseline` default). |
| Embedded Firmware | `firmware/firmware.ino`, `firmware/aerion_features.h`, `firmware/inference.h`, `firmware/mpu6050_driver.h`, `firmware/ring_buffer.h`, `firmware/protocol_v2.h`, `firmware/wifi_transport.h`, `firmware/policy_v082.h` | Zero-heap-allocation ESP32 firmware supporting 3 PlatformIO build environments + HIL serial diagnostics (`I/S/U/D/W/C/R/F`). |
| Transport & Policy | `aerion/protocol.py`, `aerion/protocol_v2.py`, `aerion/v2_transport.py`, `aerion/adaptive.py`, `aerion/policy_v082.py` | v1/v2 binary framing, NTP-style clock sync, validation-only temperature calibration, expected-utility routing, hysteresis, reconnect probing. |
| Security & Reliability | `aerion/security_v09.py`, `aerion/gateway_v09.py`, `aerion/config.py` | `ASV9` HKDF/HMAC-SHA256 sessions, 64-pkt replay window, `uint32` rollover handling, LRU bounded state, rate limiting, atomic checkpoints, `SystemConfig`. |
| Benchmarks & HIL | `aerion/benchmark_v07.py`, `aerion/net_bench_v08.py`, `aerion/eval_v082.py`, `aerion/hil_qualify.py`, `aerion/reliability_bench_v09.py`, `scripts/run_netem_matrix.sh` | Manifest-bound model evaluation, 8-strategy network benchmark, Linux `tc netem` runner, 15-stage HIL suite, 10k-pkt soak harness. |
| Monitoring UI | `aerion/dashboard.py`, `aerion/monitor.html` | Local edge-ops dashboard with live UDP loopback replay, `/healthz`, `/readyz`, security headers, graceful shutdown, and CSV/JSON export. |

## Trust Boundaries & Evidence Tiers

```mermaid
flowchart TB
  T1["1. Physical Silicon (ESP32 + MPU6050 + Wi-Fi AP)\nStatus: PENDING_HARDWARE"]
  T2["2. Linux Kernel Loopback (tc qdisc netem on lo)\nStatus: VERIFIED (evidence/v0.8/kernel_netem_v08.json)"]
  T3["3. Host C++ Parity & PlatformIO Builds\nStatus: VERIFIED (CI esp32 + GCC parity)"]
  T4["4. Host Virtual-Device UDP Loopback & Reliability Soak\nStatus: VERIFIED (evidence/v0.7/, evidence/v0.9/)"]
  T5["5. Trace-Driven Discrete-Event Simulation\nStatus: VERIFIED (evidence/v0.8/, evidence/v0.8.2/)"]
  T1 -. "never substituted by" .- T2
  T2 -. "never substituted by" .- T4
  T4 -. "never substituted by" .- T5
```

## Key Invariants
1. **Default model preservation:** `v0.6_baseline` (`evidence/encoder.npz`) remains default until explicit approval and hardware parity sign-off.
2. **Zero heap allocation in firmware loop:** All ESP32 ring, window, feature, latent, and policy buffers are statically sized.
3. **Hard budget & bounded retries:** `policy_v082` caps retries at `MAX_RETRY_CAP = 2` and enforces `delivery_ucb_ms <= budget_ms` (`0` violations across v0.8.2 evaluation).
4. **Zero train/val/test leakage:** Split manifests verify zero subject overlap and bind evaluation windows by SHA-256 fingerprint.
