# AERION integrated RC2: hardware-free research scope

AERION is a software-only research and portfolio project. No physical board, sensor, USB serial adapter, Wi-Fi test AP, GPU or dedicated hardware purchase is required or planned. The project's historical 15-stage hardware checklist is retained for transparency, **not** as an outstanding task for the owner. All 15 physical stages are unexecuted (historical status: PENDING_HARDWARE). No physical measurements or hardware validation have been claimed.

## Complete workflow on a normal computer

1. Install Python dependencies as described in the [README](../README.md). Committed checkpoints and test latent traces support the demo without downloading the raw datasets or attaching equipment.
2. Run `python -m aerion.dashboard --host 127.0.0.1 --port 9126` and open the dashboard. It uses software-generated device connections and recorded dataset-derived latent windows.
3. Run the recorded-data / virtual network benchmark and recovery scenarios. Use the [demo guide](DEMO_SCRIPT.md) to show controlled packet loss and recovery, and the committed cross-device and network analysis reports.
4. For certificate-verified TLS and rejection of invalid proofs/replays, run `python -m unittest discover -s tests -p test_tls_gateway.py -v` in a developer environment with OpenSSL CLI, g++ and OpenSSL development headers. This opens real TLS sockets on localhost, not a radio link. The tests generate temporary certificates and PSKs; no physical devices or certificates are purchased.
5. GitHub Actions supplies developer toolchains, five ESP32 cross-compilation environments, C++ parity, regression tests, dashboard browser checks, release integrity and Docker smoke testing. Building firmware is a software check only; no flashing takes place.

## Acceptance and exclusions

The software milestone is qualified when all integrated CI jobs pass, the release-integrity gate passes, and recorded results are labelled by evidence type. The baseline registry model is unchanged.

| Evidence | What it supports |
|---|---|
| Public UCI HAR/HHAR experiments | Recorded-data model performance and generalization |
| Discrete-event simulation | Results under stated network assumptions |
| Linux kernel loopback and real localhost sockets | Host networking, packet handling and TLS behavior |
| Host C++ parity and ESP32 cross-compilation | Numerical/format equivalence and compilation, not on-chip timing |
| Docker and browser smoke tests | Reproducible host deployment and UI behavior |
| Physical measurements | None; excluded from the current project |

Authenticated UDP is not encrypted; the separate TLS transport supplies certificate-verified encryption plus ASV9 requests. It does not provide per-device PKI, DTLS, or measured wireless behavior. No production, medical, or safety-critical deployment is implied. Do not cite host timing as ESP32 latency, host static build size as measured runtime RAM, or payload compression as total TLS/on-air savings.

The existing hardware guides and historical reports are archived reference material, not directions for the owner to buy or use hardware. Any future physical evaluation would be a separate project requiring a deliberate scope change; it is not a prerequisite for this software portfolio milestone.
