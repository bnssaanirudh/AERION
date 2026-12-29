# AERION `v1.0.0-rc2` — Cross-Device Robustness, Embedded `mbedTLS` Security, Network/Policy Benchmarking & Release Audit

> **Scope update:** This is historical/optional reference material. The current integrated RC2 is a hardware-free software research project; physical qualification is outside scope (0/15 executed), no hardware purchase or use is planned. For current acceptance and TLS status see [software release scope](docs/SOFTWARE_RELEASE_SCOPE.md).

> **Status:** Release Candidate (`v1.0.0-rc2`) — **do NOT merge or publish final `v1.0.0` without approval.**
> **Default model:** `v0.6_baseline` (`evidence/encoder.npz`) is **preserved unchanged**.
> **PR creation URL:** https://github.com/bnssaanirudh/AERION/pull/new/feature/v0.7-cross-device-generalization

## Summary of Changes (`v0.6` → `v1.0.0-rc2`)
- **v0.7.1:** SO(3) orientation-robust 331-feature pipeline (`orient_robust_v1`), manifest-bound leak-free evaluation, explicit SHA-256 model registry, and real UCI HAR / HHAR experiments.
- **v0.7.2:** Zero-heap ESP32 firmware (`aerion_features.h`, MPU6050 50 Hz driver, 128-sample ring buffer) with host-replay parity.
- **v0.7.3:** Binary `PacketV2` (`AERN`) UDP protocol, NTP-style clock sync, virtual ESP32 sender, and network impairment bench.
- **v0.7.4:** Dark edge-intelligence & network operations dashboard with Playwright CI tests and unified `SystemConfig`.
- **v0.8.1:** 8-strategy network benchmark (25 scenarios × 5 matched seeds × 2,947 real UCI HAR windows, real `zlib` level-6 baseline) + real WSL Linux kernel `tc netem` loopback matrix.
- **v0.8.2:** Causal `LinkEstimator`, validation-only temperature scaling, `ExpectedUtilityPolicy` (hard budget enforcement, bounded retries, hysteresis, uncertainty conservatism, reconnect probe recovery), and C++17 GCC parity (`14/14` cases, max error `5.00e-06`).
- **v0.8 Hardware Suite:** 15-stage HIL qualification suite (`aerion/hil_qualify.py`), zero-heap serial commands (`I/S/U/D/W`), wiring/troubleshooting/checklist docs.
- **v0.9 Hardening:** `ASV9` authenticated sessions (HKDF-SHA256 + 128-bit HMAC-SHA256), 64-pkt replay window, `uint32_t` rollover, bounded LRU state, rate limiting, atomic restart checkpoints, `/healthz` + `/readyz`, 2k-input fuzzing, and 10k-pkt soak (`1,842.8 pkt/s`, Bandit `0` Med/High).
- **v1.0.0-rc1 & rc2:** Flagship portfolio docs, Docker/compose, install scripts, `RELEASE_MANIFEST_v1.0.0-rc2.json`, **`mbedTLS` ESP32 port of `ASV9`/`ASH9`/`ASO9`** (no silent downgrade; legacy v2 requires explicit `-DAERION_ALLOW_LEGACY_V2_DEV=1`), golden-vector CI verifier, `scripts/verify_release.py`, and hardened CI **`docker`** smoke test.

## Verified Results
| Area | Evidence | Verified Headline |
| :--- | :--- | :--- |
| Cross-device transfer | `evidence/v0.7/benchmark_frozen_transfer.json` | `orient_robust_uci_clean`: **`+16.61 pp`** frozen HHAR macro-F1 at `−1.37 pp` UCI HAR (`8 B`) |
| Network benchmark | `evidence/v0.8/net_bench_v08_results.json` | At 15% loss @ 128 kbps: `adaptive_retry` DS **`0.9780`** vs `0.8548` (`+5.77 pp` F1, 5/5 seeds) |
| Linux `tc netem` (`lo`) | `evidence/v0.8/kernel_netem_v08.json` | Clean `1.000` (p50 `20.51 ms`), 5% loss `0.950`, 15% loss `0.750` |
| Adaptive policy | `evidence/v0.8.2/v082_results.json` | `0` budget violations, `−79%` switch rate, `orient_robust` ECE `−39%` to `−60%`; **honest note:** trails `confidence_threshold` on `hybrid_uci_aug` F1 (`0.8162` vs `0.8525`) |
| Reliability & security | `evidence/v0.9/reliability_v09.json` | `10,000` pkts / `8` devices: `1,842.8 pkt/s`, restart dedup preserved, `0` secrets, Bandit `0` Med/High |
| Release audit | `V1.0.0_RC2_AUDIT_REPORT.md` | `8/8` models, `11/11` firmware, `15/15` evidence hashes, `114/114` tests, `0` broken links |
| CI jobs | `.github/workflows/ci.yml` | `test` (`mbedTLS` parity + `verify_release.py`), `monitor` (Playwright), `esp32` (3 PlatformIO builds + `aerion-firmware-v1.0.0-rc2`), `docker` (hardened `/healthz` + `/readyz`) |

## Remaining Limitations & Hardware Qualification Status
- **Physical hardware (`physical_hardware`):** **`PENDING_HARDWARE` (15/15 stages)** — no physical ESP32 + MPU6050 + Wi-Fi AP attached during CI/audit. Zero hardware timings or energy numbers fabricated.
- **Wire encryption / PKI:** `ASV9` provides **integrity, authenticity, and replay protection** via PSK (`HMAC-SHA256`), **not** payload confidentiality encryption (DTLS/AES-GCM) or mutual TLS/X.509.
- **Default model:** `v0.6_baseline` remains default pending explicit human approval.
- **Review checklist before merge:**
  - [ ] Confirm `v0.6_baseline` stays default (or approve explicit promotion)
  - [ ] Review CI `test`, `monitor`, `esp32`, and `docker` jobs + `aerion-firmware-v1.0.0-rc2/size_report_rc2.txt`
  - [ ] Decide whether `v1.0.0` ships software-qualified with hardware marked `PENDING_HARDWARE` or waits for physical ESP32 HIL sign-off
