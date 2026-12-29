"""Controlled simulated-network impairment benchmark for AERION v0.7.3.

Strictly tagged as evidence_type="simulated_network_impairment" (virtual-clock
discrete-event model; NOT physical Wi-Fi or Linux kernel netem).

Compares four transport strategies on identical windows and matched RNG draws:
  1. raw_sensor          : 3,072 B float32[6][128] fragmented over 3 UDP datagrams
  2. fixed_compressed_48b: 48 B int8 latent (1 datagram)
  3. fixed_8b            : 8 B int8 base latent (1 datagram)
  4. adaptive_aerion     : confidence & deadline-aware 8/24/48 B + bounded 1-retry
"""
import argparse
import json
from pathlib import Path
import time
import tracemalloc
import numpy as np
from .model import macro_f1
from .protocol_v2 import WIRE_OVERHEAD
from .registry import load_model

STRATEGIES = ("raw_sensor", "fixed_compressed_48b", "fixed_8b", "adaptive_aerion")
RAW_WINDOW_BYTES = 6 * 128 * 4  # 3,072 bytes float32
RAW_FRAG_SIZE = 1024            # 3 datagrams of 1,024 B payload each


def _gilbert_elliott_drops(rng: np.random.Generator, length: int, p_gb=0.05, p_bg=0.30) -> np.ndarray:
    """Two-state Markov burst loss trace (True = dropped packet)."""
    drops = np.zeros(length, dtype=bool)
    bad = False
    for i in range(length):
        if bad:
            drops[i] = True
            if rng.random() < p_bg:
                bad = False
        else:
            if rng.random() < p_gb:
                bad = True
                drops[i] = True
    return drops


def simulate_scenario(
    loaded,
    q_all: np.ndarray,
    y_all: np.ndarray,
    *,
    name: str,
    bitrate_bps: int,
    one_way_ms: float,
    jitter_ms: float,
    loss_mode: str = "random",   # "random" | "burst" | "disconnect"
    loss_prob: float = 0.0,
    deadline_ms: float = 150.0,
    seed: int = 2026,
    base_thr: float = 0.85,
    mid_thr: float = 0.92,
) -> dict:
    """Simulate all 4 strategies on identical windows and matched impairment draws."""
    n = len(y_all)
    # Precompute head probabilities once (same across strategies).
    p8 = loaded.model.predict_latent(q_all[:, :8])
    p24 = loaded.model.predict_latent(q_all[:, :24])
    p48 = loaded.model.predict_latent(q_all[:, :48])
    cls8, cls24, cls48 = p8.argmax(1), p24.argmax(1), p48.argmax(1)
    conf8, conf24 = p8.max(1), p24.max(1)

    # Generate matched per-window, per-attempt impairment draws.
    rng = np.random.default_rng(seed)
    max_attempts = 6  # up to 3 raw frags x 2 attempts
    if loss_mode == "burst":
        drops = _gilbert_elliott_drops(rng, n * max_attempts).reshape(n, max_attempts)
    elif loss_mode == "disconnect":
        drops = np.zeros((n, max_attempts), dtype=bool)
        start_cut = n // 3
        drops[start_cut:start_cut + max(10, min(60, n // 10)), :] = True
    else:
        drops = rng.random((n, max_attempts)) < loss_prob
    jitter_draws = rng.normal(0.0, jitter_ms, size=(n, max_attempts)) if jitter_ms > 0 else np.zeros((n, max_attempts))

    def ser_ms(nbytes: int) -> float:
        return (nbytes * 8.0 * 1000.0) / float(bitrate_bps)

    results = {}
    for strat in STRATEGIES:
        t_cpu0 = time.process_time()
        tracemalloc.start()
        preds = np.full(n, -1, dtype=int)
        latencies = []
        wire_bytes = 0
        initial_pkts = 0
        retry_pkts = 0
        recovered_by_retry = 0
        local_fallbacks = 0

        for i in range(n):
            if strat == "raw_sensor":
                # 3 x 1024 B fragments; succeeds only if all 3 arrive <= deadline_ms.
                t = 0.0
                ok = True
                for frag in range(3):
                    nbytes = RAW_FRAG_SIZE + WIRE_OVERHEAD
                    t += ser_ms(nbytes)
                    wire_bytes += nbytes
                    initial_pkts += 1
                    arr = t + max(0.0, one_way_ms + jitter_draws[i, frag])
                    if drops[i, frag] or arr > deadline_ms:
                        ok = False
                if ok:
                    last_arr = t + max(0.0, one_way_ms + jitter_draws[i, 2])
                    if last_arr <= deadline_ms:
                        preds[i] = int(cls48[i])
                        latencies.append(last_arr)
            else:
                if strat == "fixed_8b":
                    prefix = 8
                    allow_retry = False
                elif strat == "fixed_compressed_48b":
                    prefix = 48
                    allow_retry = False
                else:
                    # Adaptive AERION: pick smallest sufficient prefix that fits budget.
                    if ser_ms(48 + WIRE_OVERHEAD) + one_way_ms > deadline_ms - 5.0:
                        prefix = 8
                    elif conf8[i] >= base_thr:
                        prefix = 8
                    elif conf24[i] >= mid_thr or ser_ms(48 + WIRE_OVERHEAD) + one_way_ms > deadline_ms - 20.0:
                        prefix = 24
                    else:
                        prefix = 48
                    allow_retry = True

                nbytes = prefix + WIRE_OVERHEAD
                t_tx = ser_ms(nbytes)
                wire_bytes += nbytes
                initial_pkts += 1
                arr1 = t_tx + max(0.0, one_way_ms + jitter_draws[i, 0])
                cls_map = {8: cls8[i], 24: cls24[i], 48: cls48[i]}

                if (not drops[i, 0]) and arr1 <= deadline_ms:
                    preds[i] = int(cls_map[prefix])
                    latencies.append(arr1)
                elif allow_retry:
                    # Sender learns of missing ACK at ~RTT + margin; retries once if fits.
                    ack_timeout = t_tx + 2.0 * one_way_ms + max(5.0, jitter_ms)
                    arr2 = ack_timeout + t_tx + max(0.0, one_way_ms + jitter_draws[i, 1])
                    if arr2 <= deadline_ms:
                        wire_bytes += nbytes
                        retry_pkts += 1
                        if not drops[i, 1]:
                            preds[i] = int(cls_map[prefix])
                            latencies.append(arr2)
                            recovered_by_retry += 1
                        else:
                            local_fallbacks += 1
                    else:
                        local_fallbacks += 1

        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        cpu_ms = (time.process_time() - t_cpu0) * 1000.0

        mask = preds >= 0
        results[strat] = {
            "deadline_success_rate": float(mask.mean()),
            "end_to_end_macro_f1": macro_f1(y_all, preds),
            "accepted_accuracy": float(np.mean(y_all[mask] == preds[mask])) if mask.any() else None,
            "wire_bytes_per_window": float(wire_bytes / n),
            "total_wire_bytes": int(wire_bytes),
            "retransmission_overhead_ratio": float(retry_pkts / max(1, initial_pkts)),
            "recovered_by_retry": int(recovered_by_retry),
            "local_fallbacks": int(local_fallbacks),
            "latency_p50_ms": float(np.percentile(latencies, 50)) if latencies else None,
            "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "latency_p99_ms": float(np.percentile(latencies, 99)) if latencies else None,
            "host_cpu_ms": float(cpu_ms),
            "host_peak_traced_kb": float(peak_bytes / 1024.0),
        }

    return {
        "scenario": name,
        "params": {
            "bitrate_bps": bitrate_bps,
            "one_way_ms": one_way_ms,
            "jitter_ms": jitter_ms,
            "loss_mode": loss_mode,
            "loss_prob": loss_prob,
            "deadline_ms": deadline_ms,
            "windows": n,
        },
        "strategies": results,
    }


DEFAULT_SCENARIOS = (
    dict(name="bw_8kbps_clean", bitrate_bps=8000, one_way_ms=20.0, jitter_ms=0.0, loss_mode="random", loss_prob=0.0),
    dict(name="bw_32kbps_clean", bitrate_bps=32000, one_way_ms=20.0, jitter_ms=5.0, loss_mode="random", loss_prob=0.0),
    dict(name="bw_128kbps_loss5", bitrate_bps=128000, one_way_ms=20.0, jitter_ms=5.0, loss_mode="random", loss_prob=0.05),
    dict(name="bw_128kbps_loss15", bitrate_bps=128000, one_way_ms=20.0, jitter_ms=5.0, loss_mode="random", loss_prob=0.15),
    dict(name="bw_512kbps_high_delay_jitter", bitrate_bps=512000, one_way_ms=45.0, jitter_ms=15.0, loss_mode="random", loss_prob=0.05),
    dict(name="bw_128kbps_burst_loss", bitrate_bps=128000, one_way_ms=20.0, jitter_ms=5.0, loss_mode="burst", loss_prob=0.0),
    dict(name="bw_128kbps_disconnect", bitrate_bps=128000, one_way_ms=20.0, jitter_ms=5.0, loss_mode="disconnect", loss_prob=0.0),
)


def run_benchmark(model_id: str = "orient_robust_uci_clean", seed: int = 2026) -> dict:
    loaded = load_model(model_id)
    latents_path = loaded.resolved_path.with_name("test_latents.npz")
    with np.load(latents_path, allow_pickle=False) as z:
        q_all, y_all = z["q"].astype(np.int8), z["y"].astype(np.int64)
    scenarios = [simulate_scenario(loaded, q_all, y_all, seed=seed, **cfg) for cfg in DEFAULT_SCENARIOS]
    return {
        "schema_version": 1,
        "aerion_version": "0.7.3",
        "evidence_type": "simulated_network_impairment",
        "disclaimer": (
            "Discrete-event virtual-clock simulation using real saved UCI HAR test latents. "
            "NOT physical Wi-Fi, NOT Linux kernel netem, and NOT ESP32 silicon CPU/memory data."
        ),
        "model_id": loaded.spec.model_id,
        "preprocess_version": loaded.preprocess_config.version,
        "windows": int(len(y_all)),
        "seed": int(seed),
        "scenarios": scenarios,
    }


def main():
    p = argparse.ArgumentParser(description="Run AERION v0.7.3 simulated network impairment benchmark.")
    p.add_argument("--model", default="orient_robust_uci_clean")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--output", default="evidence/v0.7/net_impairment_v073.json")
    a = p.parse_args()
    report = run_benchmark(a.model, seed=a.seed)
    dest = Path(a.output)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {dest} ({len(report['scenarios'])} scenarios)")


if __name__ == "__main__":
    main()
