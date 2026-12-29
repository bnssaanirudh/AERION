# Dashboard Demonstration Walkthrough

AERION includes a dark edge-intelligence & network operations dashboard (`aerion/dashboard.py` + `aerion/monitor.html`) backed strictly by real UDP loopback events and committed JSON evidence.

## Launch

```sh
python -m pip install -r requirements.txt
python -m aerion.dashboard --host 127.0.0.1 --port 9126
```

Open **http://127.0.0.1:9126** in a browser.

## Walkthrough Steps
1. **Connected-device & status overview:** Check model registry status (`v0.6_baseline` default, `orient_robust_uci_clean` candidate) and explicit data-source tags (`recorded_replay_udp_loopback` vs `PENDING_HARDWARE`).
2. **Real sensor waveform viewer:** When `uci_har.zip` is present locally, browse real 50 Hz accelerometer (`g`) and gyroscope (`rad/s`) test windows; if absent, the API explicitly reports `unavailable` instead of synthesizing waveforms.
3. **Controlled fault injection (`POST /run/<fault>/<retry>`):** Select `clean`, `drop_first_data`, `drop_first_ack`, or `disconnect`, toggle retry (`0`/`1`), choose `v0.6_baseline` or `orient_robust_uci_clean`, and click **Run** to stream live NDJSON UDP loopback events.
4. **Adaptive representation breakdown & recovery:** Inspect per-window prefix choices (`8 / 24 / 48 B`), latency/jitter distributions, retransmissions, and duplicate suppression.
5. **Model & benchmark explorer:** Review frozen HHAR transfer, combined subject-disjoint, device-holdout, and confusion-matrix evidence directly from `evidence/v0.7/`.
6. **Export experiment history:** Click JSON or CSV export (calls `/api/export/history.json` or `/api/export/history.csv`).
7. **Health & readiness probes:** Verify `http://127.0.0.1:9126/healthz` and `http://127.0.0.1:9126/readyz`.
