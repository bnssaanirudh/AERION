# AERION — Verified Resume-Ready Descriptions

All metrics below are copied directly from committed evidence files in this repository. Do **not** alter wording to imply physical ESP32 Wi-Fi or production deployment until verified on real hardware.

## Short (1–2 bullets)
- Built **AERION**, an end-to-end deadline-aware edge-AI framework transmitting nested `8/24/48`-byte `int8` latent vectors with orientation-robust IMU features (`+16.61 pp` frozen cross-device HHAR macro-F1 at `−1.37 pp` UCI HAR on `8 B`), verified zero-heap C++17 ESP32 firmware builds, and a hardened multi-device Python gateway (`111` tests green in CI).
- Benchmarked 8 transport strategies across 25 trace-driven scenarios (5 matched seeds × 2,947 real UCI HAR windows) plus real Linux `tc netem` loopback, improving 15%-loss deadline success from `0.8548 → 0.9780` (`+5.77 pp` macro-F1) with `96%` lower payload than raw/lossless baselines.

## Detailed Technical Portfolio Entry
**AERION — Deadline-Aware Edge Inference & Hardened Embedded Transport (`v1.0.0-rc1`)**
- Designed a quantization-aware (STE) neural encoder producing nested `8/24/48`-byte `int8` prefixes alongside a 331-feature SO(3)-invariant extractor (`orient_robust_v1`), verified leak-free with SHA-256 dataset/split manifests (`+16.61 / +15.40 / +16.68 pp` frozen HHAR macro-F1 over baseline).
- Implemented zero-heap-allocation ESP32 C++17 firmware (MPU6050 50 Hz driver, 128-sample ring buffer, binary v2 UDP protocol, NTP-style clock sync, deterministic policy executor with **14/14** GCC parity, `max error 5.00e-06`), compiling all 3 PlatformIO targets in GitHub Actions CI.
- Built a calibrated adaptive utility policy (validation-only temperature scaling cutting `orient_robust_uci_clean` test ECE by `39–60%`, hysteresis reducing switching by `79%`, `0` budget violations, reconnect-probe recovery from `0.33 → 0.94` DS) and honestly documented negative findings on under-confident augmented models.
- Hardened the Python gateway with RFC 5869 HKDF-SHA256 + 128-bit HMAC-SHA256 authenticated sessions, 64-packet replay window, bounded LRU state, atomic crash-safe checkpointing, `/healthz` + `/readyz` endpoints, and 2,000-input protocol fuzzing (**`1,842.8 pkt/s`** 10k-pkt soak, `0` Bandit High/Medium findings, `0` secrets).
- Delivered a dark edge-ops monitoring dashboard (Playwright-tested in CI), Docker deployment, Linux `tc netem` harness, and 15-stage physical HIL qualification suite (honestly marked `PENDING_HARDWARE` pending board attachment).
