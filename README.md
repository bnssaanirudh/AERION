# AERION — Deadline-aware edge inference

**v0.7.4 • Edge ops dashboard, v2 Wi-Fi UDP protocol & ESP32 `orient_robust_v1` firmware** · [Results & evidence](V0.7_REPORT.md) · [Firmware guide](firmware/README.md) (`orient_robust_uci_clean` hits +16.61 pp frozen HHAR macro-F1 at −1.37 pp UCI HAR on 8 B; v0.6 remains default pending hardware validation)

**v0.6 • Cross-device evaluation, embedded inference and live dashboard** · [Results and reproduction guide](V0.6_REPORT.md)

Install dependencies with `python -m pip install -r requirements.txt`, run `python -m aerion.dashboard`, then open http://127.0.0.1:9126.

**v0.5 • Live UDP feedback** · [Results and protocol](V0.5_REPORT.md) · [v0.4 simulation](V0.4_REPORT.md) · [v0.3 packed transport](V0.3_REPORT.md)

Run `python -m aerion.live --windows 6` to test local UDP recovery with controlled packet and acknowledgement loss.

Run `python -m aerion.recovery` after installing requirements to replay changing capacity and burst loss from the included test data.

Experimental deadline-aware edge transport and inference. Project 05 of
Badampudi Agasthya Anirudh's flagship technical portfolio.

## Reproduce

Python 3.10+ and NumPy; actual training ran on CPU.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m aerion.fetch_data uci_har.zip
OPENBLAS_NUM_THREADS=1 python -m aerion.train uci_har.zip --epochs 70 --output evidence_reproduction
python -m aerion.evaluate --evidence evidence_reproduction
```

On Windows PowerShell set `$env:OPENBLAS_NUM_THREADS="1"` before training.
The audited raw archive is not included; the official downloader pins its SHA256.
Existing evidence/ holds the actual trained weights, held-out quantized latent
vectors, class labels/subject IDs, training history, replay metrics and UDP
loopback sample. No hidden raw data is bundled.

## Implemented

- v0.1 binary protocol: version, deadline, bounded payload, stream/window/layer,
  CRC32, expiry, duplicate, conflict and reordering checks.
- UCI HAR loader using six pre-windowed inertial channels (total acceleration
  and body gyroscope), original official subject-disjoint test partition, and
  a seeded, disjoint five-subject validation set.
- 258 temporal/statistical/spectral features, training-only normalization,
  learned tanh MLP encoder (96 hidden units, 48-dimensional latent), three
  jointly trained heads for 8/24/48 int8 bytes. Quantization-aware forward pass
  and straight-through gradient. Equal cross-entropy across all three heads.
  Adam optimization; best epoch selected by mean validation macro-F1.
- Held-out real activity windows replayed through packet encoder, real
  scheduler, receiver, byte reconstruction and classifier.
- Actual localhost UDP datagrams and prefix prediction. Same-host monotonic
  clock only; not end-to-end radio/network performance.

## v0.2 baseline findings (seed 2026)

Training: 5,577 windows/16 subjects, validation: 1,775 windows/5 subjects,
test: 2,947 windows/9 subjects. Best validation epoch 69/70.

| Prefix | Test accuracy | Macro-F1 |
|---|---:|---:|
| 8 bytes | 92.03% | 91.77% |
| 24 bytes | 91.99% | 91.77% |
| 48 bytes | 91.89% | 91.66% |

Larger prefixes did not reliably improve accuracy in this experiment. Do not
claim superiority of the progressive scheme. Fixed base is a strong baseline.
No hardware or radio measurements, no confidence calibration, no external
device generalization, no trial-level statistical uncertainty.

Modeled network: 150 ms post-window deadline, 20 ms one-way delay, 5 ms
admission margin, 4/8/16/64 kbps, 0 or 10% independently modeled packet loss.
Matched draws for each window and packet position; all modes use the same
admission rule. IPv4/UDP overhead 28 bytes and application overhead 28 bytes
per datagram; excludes link-layer headers, congestion dynamics and retransmits.
Each window is independent. Coverage means a valid prefix arrives before its
deadline. All-window macro-F1 treats abstentions as false negatives. Accepted
accuracy is conditional on coverage.

At 8 kbps without modeled loss, fixed base and progressive transmit 64 bytes
per window and fixed full transmits 104 bytes per window, all with full
coverage. At 16/64 kbps, progressive transmits 216 bytes per window, more
than fixed full, without improved observed classification quality. At 4 kbps
no method can admit a packet in the specified budget. See network_replay.csv.

The 70-epoch test evaluation is an exploratory first result; further
architecture decisions should use validation data and a new external held-out
dataset/device cohort before reporting confirmatory improvement.

## Next gates

1. Challenge the fixed base with narrower/heterogeneous representation budgets,
   learned residual/refinement diversity and validation-only conditional routing.
   Include a single-packet learned feature baseline, compact fixed compressed
   features, and fragmented raw data with equivalent integrity/deadline rules.
2. Verify cross-device behavior on UCI HHAR with explicit label/rate mapping.
3. Implement adaptive link estimator, loss bursts, clock offset/uncertainty,
   authenticated sessions, paced transport and receiver output logging.
4. Run Linux netem and physical ESP32/IMU trials, distinguish replay from
   measured data. Track energy only with hardware instrumentation.
5. Build live dashboard from actual events, not fabricated metrics.

## Data attribution

Reyes-Ortiz, J., Anguita, D., Ghio, A., Oneto, L., & Parra, X. (2013).
Human Activity Recognition Using Smartphones [Dataset]. UCI Machine Learning
Repository. DOI: https://doi.org/10.24432/C54S4K. CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
Included derived test latents were generated using the trained encoder and
are a transformed representation of the original dataset. Raw archive not
redistributed. No affiliation or endorsement by dataset creators is implied.
