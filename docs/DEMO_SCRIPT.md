# AERION `v1.0.0-rc1` — 3–5 Minute Demonstration Script

**Hardware-free demo:** all steps run on a normal computer with public recorded data and software endpoints. No ESP32 or sensor is required.

**Total runtime:** ~4 minutes  
**Audience:** Engineering reviewers, recruiters, or systems/ML interviewers  
**Honesty note:** Always label live UDP loopback as *same-host loopback*, discrete-event benchmarks as *simulation*, Linux `tc netem` as *kernel loopback*, and physical ESP32 measurements as *pending hardware*.

## 0:00 – 0:40 | Problem & Core Insight
- **Say:** "Edge activity sensors produce ~3,072 bytes per 2.56-second window at 50 Hz. Sending raw or even `zlib`-compressed inertial data misses 150 ms deadlines on links at or below 128 kbps. AERION learns a single nested 48-byte `int8` latent vector whose 8-, 24-, and 48-byte prefixes each classify directly, cutting wire payload by **96–98%** with SO(3) orientation robustness."
- **Show:** Mermaid architecture diagram in [`README.md`](../README.md).

## 0:40 – 1:30 | Orientation Robustness & Embedded Parity
- **Say:** "Our `orient_robust_v1` extractor (331 rotation-invariant features) lifts frozen cross-device HHAR macro-F1 by **+16.61 pp** at 8 B (`0.2289 → 0.3950`) with only **−1.37 pp** on UCI HAR (`0.9177 → 0.9039`). Both Python and zero-heap C++17 ESP32 firmware compile cleanly in CI with verified parity — while keeping `v0.6_baseline` as the default until approval and physical board sign-off."
- **Run:**
  ```sh
  python -m aerion.registry
  ```
  *(or show [`evidence/v0.7/benchmark_frozen_transfer.json`](../evidence/v0.7/benchmark_frozen_transfer.json) and [`V0.7_QUALIFICATION_REPORT.md`](../V0.7_QUALIFICATION_REPORT.md)).*

## 1:30 – 2:30 | Live Dashboard & Controlled Fault Injection
- **Run:**
  ```sh
  python -m aerion.dashboard --port 9126
  ```
- **Show:** Open `http://127.0.0.1:9126`.
  - Select `drop_first_data`, enable **Retry**, click **Run** — show live NDJSON UDP recovery, duplicate suppression, and exact wire bytes.
  - Open `http://127.0.0.1:9126/healthz` and `http://127.0.0.1:9126/readyz`.
  - Export CSV/JSON experiment history.

## 2:30 – 3:20 | Network Benchmarks, Kernel `netem` & Adaptive Policy
- **Show:**
  - [`evidence/v0.8/loss_sweep.svg`](../evidence/v0.8/loss_sweep.svg): at 15% loss @ 128 kbps, `adaptive_retry` achieves **0.9780** deadline success vs `0.8548` for `fixed_8b` (**+5.77 pp** macro-F1, 5/5 matched seeds).
  - [`V0.8_NETWORK_REPORT.md`](../V0.8_NETWORK_REPORT.md): real Linux kernel `tc netem` results on `lo` (explicitly separate from simulation and Wi-Fi).
  - [`V0.8.2_ADAPTIVE_POLICY_REPORT.md`](../V0.8.2_ADAPTIVE_POLICY_REPORT.md): **honest negative findings** too — temperature scaling cut `orient_robust_uci_clean` test ECE by 39–60%, hysteresis cut switching by 79%, and `0` budget violations occurred, while `confidence_threshold` still beats `expected_utility` on `hybrid_uci_aug` macro-F1 (`0.8525` vs `0.8162`).

## 3:20 – 4:10 | Security Hardening & Verification
- **Run:**
  ```sh
  python -m aerion.reliability_bench_v09 --packets 2000 --devices 4 --output /tmp/demo_rel.json
  python -m unittest discover -s tests
  ```
- **Say:** "v0.9 adds RFC 5869 HKDF-SHA256 + 128-bit HMAC-SHA256 authenticated sessions, a 64-packet sliding replay window, bounded LRU state, rate limiting, atomic restart checkpoints, and `111/111` passing tests with 0 High/Medium Bandit issues and 0 secrets. The 15-stage physical checklist remains unexecuted and is outside our software-only project scope."
