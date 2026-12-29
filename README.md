# AERION — Deadline-Aware Edge Inference (integrated RC2)

> **Software-only research and portfolio scope.** AERION runs on a standard computer using recorded public sensor data, virtual devices, simulation and localhost network experiments. **No ESP32, MPU6050, additional equipment, or hardware purchase is required or planned.** Physical qualification is outside the software release scope; its historical status remains `PENDING_HARDWARE` (0/15 executed), not a passing result. The integrated RC2 source is not the older immutable `v1.0.0-rc2` tag. The default model remains `v0.6_baseline`. See [software release scope](docs/SOFTWARE_RELEASE_SCOPE.md).

**AERION** compresses 50 Hz 6-axis IMU windows (`3,072 B` raw) into a **single nested `48`-byte `int8` latent vector** whose **`8 / 24 / 48`-byte prefixes** classify independently — reducing latent payload by up to **98%** before protocol and transport overhead, with SO(3) orientation robustness, host-verified C++17 embedded inference, authenticated sessions, replay protection, and reproducible software evidence.

---

## Authenticated and encrypted transport

A separate TLS + ASV9 Wi-Fi build and listener have been added. See [secure transport setup](docs/SECURE_TRANSPORT.md). The authenticated UDP RC2 path and historical evidence remain intact; TLS is verified on localhost and compiled in CI, not measured on physical silicon.

## System Overview

```mermaid
flowchart LR
  IMU["Recorded IMU windows / virtual sensor\n(50 Hz dataset)"] --> RB["Static Ring Buffer\n128 samples (2.56 s)"]
  RB --> FE["SO(3)-Invariant Features\n258 / 331 / 589 dims"]
  FE --> ENC["QAT/STE Tanh MLP\n48-D int8 latent"]
  ENC --> POL["policy_v082\n8 / 24 / 48 B + ARQ + fallback"]
  POL -- "PacketV2 + ASV9\n(HMAC-SHA256)" --> GW["HardenedGatewayV09\nLRU dedup + rate limit\n/healthz /readyz"]
  GW --> DASH["Dark Ops Dashboard\n127.0.0.1:9126"]
  GW -- "ACK2 + SYNQ/SYNR" --> POL
```

## Verification & Evidence-Tier Status

| Capability | Evidence Tier | Status | Primary Evidence |
| :--- | :--- | :--- | :--- |
| Cross-device ML transfer (`orient_robust_uci_clean` vs `v0.6`) | Real UCI HAR + HHAR | **Verified (`+16.61 pp` HHAR @ 8 B)** | [`V0.7_REPORT.md`](V0.7_REPORT.md) |
| 8-strategy network benchmark (25 scenarios × 5 seeds) | `discrete_event_simulation` | **Verified** | [`V0.8_NETWORK_REPORT.md`](V0.8_NETWORK_REPORT.md) |
| Linux kernel `tc netem` shaping (`lo`, 6 scenarios) | `linux_kernel_netem` | **Verified** | [`evidence/v0.8/kernel_netem_v08.json`](evidence/v0.8/kernel_netem_v08.json) |
| Adaptive quality–deadline–bandwidth policy & calibration | `discrete_event_simulation` + `host_cpp_parity` | **Verified (`0` budget violations, `14/14` C++ parity)** | [`V0.8.2_ADAPTIVE_POLICY_REPORT.md`](V0.8.2_ADAPTIVE_POLICY_REPORT.md) |
| Security hardening, fuzzing (2k inputs), 10k-pkt soak | `host_reliability_soak` | **Verified (`1,842.8 pkt/s`, Bandit `0` Med/High)** | [`V0.9_RELIABILITY_REPORT.md`](V0.9_RELIABILITY_REPORT.md) |
| ESP32 firmware compilation (5 PlatformIO envs) & artifacts | CI cross-compilation only | **Software build gate** | [`.github/workflows/ci.yml`](.github/workflows/ci.yml) |
| Edge-ops dashboard & responsive layout | Playwright headless Chromium | **Verified in CI** | [`tests/browser_check.py`](tests/browser_check.py) |
| TLS confidentiality/authentication | Host localhost TLS + C++ vectors | **Software verification** | [`docs/SECURE_TRANSPORT.md`](docs/SECURE_TRANSPORT.md) |
| Physical ESP32 + MPU6050 + Wi-Fi AP measurements | `physical_hardware` | **Not in scope; 0/15 executed** | [`V0.8_HARDWARE_REPORT.md`](V0.8_HARDWARE_REPORT.md) |

---

## Verified Headline Metrics

### 1. Cross-Device Orientation Robustness (Frozen Transfer, 8 / 24 / 48 B)
| Model | UCI HAR Macro-F1 | Frozen HHAR Macro-F1 | HHAR Gain vs v0.6 |
| :--- | :--- | :--- | :--- |
| `v0.6_baseline` *(default)* | `0.9177 / 0.9177 / 0.9166` | `0.2289 / 0.2246 / 0.2271` | — |
| `orient_robust_uci_clean` | `0.9039 / 0.8991 / 0.9000` | **`0.3950 / 0.3787 / 0.3939`** | **`+16.61 / +15.40 / +16.68 pp`** |
| `hybrid_uci_aug` | `0.7359 / 0.8279 / 0.8512` | **`0.5305 / 0.5892 / 0.5938`** | **`+30.16 / +36.46 / +36.67 pp`** |

### 2. Comparative Network Benchmarks (`discrete_event_simulation`, 2,947 real UCI HAR windows × 5 seeds)
![Packet loss sweep](evidence/v0.8/loss_sweep.svg)

![Calibration reliability](evidence/v0.8.2/calibration_reliability.svg)

- **Real `zlib` level-6 baseline:** `3,072.0 B → 2,887.8 B` (`6.0%` reduction); both `raw_sensor` and `lossless_compressed_sensor` miss **100%** of 150 ms deadlines at ≤128 kbps.
- **15% random loss @ 128 kbps:** `adaptive_retry` reaches **`0.9780`** deadline success vs `0.8548` for `fixed_8b` (**`+5.77 pp` macro-F1**, 5/5 matched seeds).
- **Honest negative finding (v0.8.2):** `expected_utility` achieves `0` budget violations and **79% fewer switches** than without hysteresis (`0.2227 → 0.0455`), and slashes `orient_robust_uci_clean` test ECE by **39–60%** — but trails `confidence_threshold` on `hybrid_uci_aug` macro-F1 (`0.8162` vs `0.8525`), so existing baselines remain preserved.

---

## Quickstart

### Hardware-free Python quickstart

Install Python 3.11+ and run in a virtual environment (using the appropriate activation command for your OS):

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

The committed model checkpoints and latent traces are sufficient for the demo. No sensor, serial port, PlatformIO, GPU, or Docker installation is required to launch the Python dashboard. Full development tests additionally require a C++ compiler and OpenSSL development tools; CI supplies these.

### Launch Live Ops Dashboard
```sh
python -m aerion.dashboard --host 127.0.0.1 --port 9126
# Open http://127.0.0.1:9126  |  Health: /healthz  |  Ready: /readyz
```

### Docker Deployment
```sh
cp .env.example .env
docker compose up --build
```

### Reproducible Benchmarks & Verification
```sh
python -m unittest discover -s tests -v
python -m aerion.net_bench_v08 --manifest configs/net_bench_v08_initial.json --out-dir evidence/v0.8
python -m aerion.eval_v082
python -m aerion.reliability_bench_v09 --packets 10000 --devices 8 --output evidence/v0.9/reliability_v09.json
python scripts/check_links.py
python scripts/verify_release.py
```

---

## Complete Documentation Index

| Category | Document |
| :--- | :--- |
| Architecture & System Design | [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) |
| Binary Protocol & HTTP API | [`docs/PROTOCOL_AND_API.md`](docs/PROTOCOL_AND_API.md) |
| Neural Net, Datasets & Methodology | [`docs/MODEL_AND_METHODOLOGY.md`](docs/MODEL_AND_METHODOLOGY.md) |
| Dashboard Walkthrough | [`docs/DASHBOARD_DEMO.md`](docs/DASHBOARD_DEMO.md) |
| Firmware & Hardware Wiring | [`firmware/README.md`](firmware/README.md) · [`docs/HARDWARE_WIRING_GUIDE.md`](docs/HARDWARE_WIRING_GUIDE.md) |
| Qualification Checklist | [`docs/HARDWARE_QUALIFICATION_CHECKLIST.md`](docs/HARDWARE_QUALIFICATION_CHECKLIST.md) |
| Troubleshooting | [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md) · [`docs/HARDWARE_TROUBLESHOOTING.md`](docs/HARDWARE_TROUBLESHOOTING.md) |
| Live 3–5 Min Demo Script | [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) |
| Interview Prep (30 Q&A) | [`docs/INTERVIEW_PREP.md`](docs/INTERVIEW_PREP.md) |
| Verified Resume Bullets | [`docs/RESUME_BULLETS.md`](docs/RESUME_BULLETS.md) |
| Release History & Manifest | [`CHANGELOG.md`](CHANGELOG.md) · [`RELEASE_MANIFEST_v1.0.0-rc2.json`](RELEASE_MANIFEST_v1.0.0-rc2.json) · [`V1.0.0_RC2_AUDIT_REPORT.md`](V1.0.0_RC2_AUDIT_REPORT.md) · [`V1.0_FINAL_HARDWARE_AND_READINESS_REPORT.md`](V1.0_FINAL_HARDWARE_AND_READINESS_REPORT.md) |
| Versioned Technical Reports | [`V0.6_REPORT.md`](V0.6_REPORT.md) · [`V0.7_REPORT.md`](V0.7_REPORT.md) · [`V0.7_QUALIFICATION_REPORT.md`](V0.7_QUALIFICATION_REPORT.md) · [`V0.8_NETWORK_REPORT.md`](V0.8_NETWORK_REPORT.md) · [`V0.8.2_ADAPTIVE_POLICY_REPORT.md`](V0.8.2_ADAPTIVE_POLICY_REPORT.md) · [`V0.8_HARDWARE_REPORT.md`](V0.8_HARDWARE_REPORT.md) · [`V0.9_RELIABILITY_REPORT.md`](V0.9_RELIABILITY_REPORT.md) |

---

## Software release acceptance

- Run the unified CI test, monitor, ESP32 cross-compilation and Docker jobs.
- Verify manifest hashes, model preservation, security regression and documentation.
- Keep physical qualification **outside scope**, with no claim of measured device timing, radio performance, power, or production readiness.
- Do not move the prior RC tags or promote the model implicitly. Integration into main is a software research milestone, not a certified hardware product.
