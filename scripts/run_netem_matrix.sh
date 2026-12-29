#!/usr/bin/env bash
# Controlled Linux kernel tc-netem loopback UDP experiment runner for AERION v0.8.1.
# Always clears the loopback qdisc on exit via trap.
set -euo pipefail

IFACE="${1:-lo}"
OUT_JSON="${2:-evidence/v0.8/kernel_netem_v08.json}"
WINDOWS="${3:-40}"

cleanup() {
  tc qdisc del dev "$IFACE" root >/dev/null 2>&1 || true
}
trap cleanup EXIT

mkdir -p "$(dirname "$OUT_JSON")"

python3 - "$IFACE" "$OUT_JSON" "$WINDOWS" <<'PY'
import json
import socket
import subprocess
import sys
import time
import zlib

iface, out_path, n_win = sys.argv[1], sys.argv[2], int(sys.argv[3])
scenarios = [
    ("netem_clean_20ms", ["delay", "20ms", "3ms"]),
    ("netem_loss5_20ms", ["delay", "20ms", "5ms", "loss", "random", "5%"]),
    ("netem_loss15_25ms", ["delay", "25ms", "8ms", "loss", "random", "15%"]),
    ("netem_rate128k_loss5", ["rate", "128kbit", "delay", "20ms", "5ms", "loss", "random", "5%"]),
    ("netem_reorder_dup", ["delay", "20ms", "5ms", "reorder", "15%", "50%", "duplicate", "10%"]),
    ("netem_corrupt5", ["delay", "20ms", "5ms", "corrupt", "5%"]),
]

def run_one(name, netem_args, deadline_ms=150.0, payload_bytes=24):
    subprocess.run(["tc", "qdisc", "replace", "dev", iface, "root", "netem", *netem_args], check=True)
    time.sleep(0.05)
    rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    rx.bind(("127.0.0.1", 0))
    addr = rx.getsockname()
    rx.settimeout(deadline_ms / 1000.0)
    ok = 0
    corrupted = 0
    timeouts = 0
    lats = []
    # Note: lo applies qdisc on egress; we measure real kernel-shaped one-way UDP delivery.
    try:
        for seq in range(n_win):
            body = f"AERN2:{seq:05d}:".encode() + bytes(payload_bytes)
            frame = body + zlib.crc32(body).to_bytes(4, "big")
            t0 = time.monotonic_ns()
            tx.sendto(frame, addr)
            try:
                data, _ = rx.recvfrom(2048)
                dt_ms = (time.monotonic_ns() - t0) / 1e6
                if len(data) < 4 or (zlib.crc32(data[:-4]) & 0xFFFFFFFF) != int.from_bytes(data[-4:], "big"):
                    corrupted += 1
                elif dt_ms <= deadline_ms:
                    ok += 1
                    lats.append(dt_ms)
                else:
                    timeouts += 1
            except socket.timeout:
                timeouts += 1
    finally:
        rx.close()
        tx.close()
        subprocess.run(["tc", "qdisc", "del", "dev", iface, "root"], check=False)
    lats.sort()
    pct = lambda q: lats[min(len(lats) - 1, int(q * (len(lats) - 1)))] if lats else None
    return {
        "scenario": name,
        "netem_args": netem_args,
        "windows": n_win,
        "payload_bytes": payload_bytes,
        "on_time_ok": ok,
        "corrupted_rejected": corrupted,
        "timeouts_or_dropped": timeouts,
        "deadline_success_rate": ok / n_win,
        "latency_p50_ms": pct(0.50),
        "latency_p95_ms": pct(0.95),
        "latency_p99_ms": pct(0.99),
    }

results = [run_one(name, args) for name, args in scenarios]
report = {
    "schema_version": 1,
    "aerion_version": "0.8.1",
    "evidence_type": "linux_kernel_netem",
    "interface": iface,
    "disclaimer": "Real Linux kernel tc-netem shaping on loopback UDP sockets; NOT physical Wi-Fi radio performance.",
    "results": results,
}
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(report, f, indent=2)
    f.write("\n")
print(f"Wrote {out_path} ({len(results)} kernel netem scenarios)")
PY
