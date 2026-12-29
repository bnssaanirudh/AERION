# Changelog

All notable changes to **AERION** are documented in this file.

## Unreleased — integrated RC2 software research scope
- Consolidated TLS transport with release-integrity audit and Docker CI, retaining all historical evidence.
- Physical testing is explicitly outside the software portfolio scope; no equipment purchase or hardware use is planned. Historical RC tags and default model remain unchanged.

## Unreleased — secure TLS transport slice
- Added certificate-verified TLS gateway and ESP32 TLS environment using ASV9 requests, with host TLS integration and C++/Python golden-vector tests. Existing authenticated UDP and explicit legacy paths remain selectable.
- No final release or physical validation. See [secure transport setup](docs/SECURE_TRANSPORT.md).

## [`v1.0.0-rc2`] — 2026-12-29 *(Embedded Security RC — Awaiting Final Approval)*
- Ported `ASV9` authenticated envelope, RFC 5869 **HKDF-SHA256**, **HMAC-SHA256** (constant-time), `ASH9`/`ASO9` PSK-authenticated session handshake, RFC 6479 64-pkt replay window, and `uint32_t` rollover handling to ESP32 firmware using **mbedTLS** ([`firmware/security_v09.h`](firmware/security_v09.h), zero heap allocations).
- Wired bidirectional `ASV9` authentication into `firmware/wifi_transport.h` (default `AERION_AUTH_REQUIRED`, **no silent downgrade**; legacy unauthenticated v2 requires explicit `-DAERION_ALLOW_LEGACY_V2_DEV=1`) and `aerion/gateway_v09.py` (`wrap_responses=True` default).
- Added placeholder `AERION_PSK_HEX` to `firmware/wifi_secrets.example.h` (no embedded secrets).
- Added deterministic cross-language golden vectors ([`tests/golden_asv9_vectors.json`](tests/golden_asv9_vectors.json)), real `mbedTLS` C++17 verifier ([`firmware/verify_security_v09.py`](firmware/verify_security_v09.py)), and [`tests/test_rc2_embedded_security.py`](tests/test_rc2_embedded_security.py).
- Updated CI to install `libmbedtls-dev`, execute `firmware.verify_security_v09`, and upload `size_report_rc2.txt` + `.bin` checksums in `aerion-firmware-v1.0.0-rc2`.
- Default model remains `v0.6_baseline`; payload confidentiality encryption (DTLS/TLS) and physical ESP32/Wi-Fi validation remain pending.

## [`v1.0.0-rc1`] — 2026-12-29 *(Release Candidate — Awaiting Approval)*
- Consolidated complete flagship portfolio documentation: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md), [`docs/PROTOCOL_AND_API.md`](docs/PROTOCOL_AND_API.md), [`docs/MODEL_AND_METHODOLOGY.md`](docs/MODEL_AND_METHODOLOGY.md), [`docs/DASHBOARD_DEMO.md`](docs/DASHBOARD_DEMO.md), [`docs/TROUBLESHOOTING.md`](docs/TROUBLESHOOTING.md), [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md), [`docs/INTERVIEW_PREP.md`](docs/INTERVIEW_PREP.md), [`docs/RESUME_BULLETS.md`](docs/RESUME_BULLETS.md).
- Added Docker deployment (`Dockerfile`, `docker-compose.yml`, `.env.example`), automated install scripts (`scripts/install.sh`, `scripts/install.ps1`), and `RELEASE_MANIFEST_v1.0.0-rc1.json`.
- Updated CI to upload versioned ESP32 firmware `.bin` artifacts + SHA-256 checksums and verify Markdown local links.
- Default model remains `v0.6_baseline`; physical ESP32/Wi-Fi measurements remain `PENDING_HARDWARE`.

## [`v0.9`] — 2026-12-29
- Added `ASV9` authenticated sessions (HKDF-SHA256 + 128-bit HMAC-SHA256), 64-pkt replay window, `uint32` rollover handling, secret-redacting structured logging, and repo secret scanner (`aerion/security_v09.py`).
- Added `HardenedGatewayV09` with bounded LRU dedup, rate limiting, `max_inflight` backpressure, atomic checkpointing, and corrupt-checkpoint recovery (`aerion/gateway_v09.py`).
- Added `/healthz`, `/readyz`, security headers, and graceful signal shutdown to `aerion/dashboard.py`.
- Added HTTPS scheme guard to `aerion/fetch_data.py` (Bandit: 0 High, 0 Medium).
- Added 2,000-input fuzzing, 8-device integration, 250-step state-transition tests, and 10k-pkt reliability soak (`V0.9_RELIABILITY_REPORT.md`, `111/111` tests).

## [`v0.8.2`] — 2026-12-29
- Added causal `LinkEstimator`, validation-only temperature scaling, `ExpectedUtilityPolicy` with hard budget enforcement, bounded retries, hysteresis, uncertainty conservatism, and reconnect probing (`aerion/policy_v082.py`, `firmware/policy_v082.h`).
- Fixed permanent fallback & self-inflicted loss bugs discovered on `disconnect_reconnect` (`DS 0.3332 → 0.9416`).
- Verified 14/14 GCC `-Wall -Wextra` C++17 parity (`max_utility_abs_error = 5.00e-06`) and reported negative `hybrid_uci_aug` findings honestly (`V0.8.2_ADAPTIVE_POLICY_REPORT.md`).

## [`v0.8.1` / `v0.8` Hardware Suite] — 2026-12-29
- Added 8-strategy trace-driven network benchmark with real `zlib` level-6 UCI HAR payloads, 95% CIs, paired comparisons, Pareto frontiers, SVGs, and real WSL Linux `tc netem` evidence (`V0.8_NETWORK_REPORT.md`).
- Added 15-stage HIL qualification suite, firmware serial commands (`I/S/U/D/W`), zero-heap `copy_local_ip()`, wiring/troubleshooting/checklist docs, and honest `PENDING_HARDWARE` status (`V0.8_HARDWARE_REPORT.md`).

## [`v0.7.1` – `v0.7.4`]
- SO(3) orientation-robust 331-feature pipeline, manifest-bound evaluation, explicit SHA-256 model registry, real UCI HAR/HHAR experiments (`orient_robust_uci_clean` hits `+16.61 pp` frozen HHAR F1).
- ESP32 MPU6050 driver, 128-sample ring buffer, `aerion_features.h`, v2 binary UDP protocol, NTP-style clock sync, virtual ESP32 sender, dark edge-ops dashboard, unified `SystemConfig`, and `V0.7_QUALIFICATION_REPORT.md`.

## [`v0.1` – `v0.6`]
- Core v1 protocol, UCI HAR loader, 258-feature baseline QAT/STE encoder (`v0.6_baseline`), packed replay, live UDP recovery, initial ESP32 firmware export, and local monitor (`V0.3_REPORT.md`–`V0.6_REPORT.md`).
