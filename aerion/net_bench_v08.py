"""AERION v0.8.1 — Comprehensive trace-driven network benchmarking framework.

Evidence type: strictly tagged "discrete_event_simulation".
Never represents Linux kernel netem, virtual-device UDP loopback, or physical Wi-Fi.

Compares 8 strategies on identical windows and matched per-seed impairment traces:
  1. raw_sensor                  - 3,072 B float32[6][128] across 3 UDP datagrams
  2. lossless_compressed_sensor  - real zlib-compressed raw window bytes (fragmented)
  3. fixed_8b                    - 8 B int8 latent (1 datagram)
  4. fixed_24b                   - 24 B int8 latent (1 datagram)
  5. fixed_48b                   - 48 B int8 latent (1 datagram)
  6. adaptive_no_retry           - confidence/deadline 8/24/48 B, no retry
  7. adaptive_retry              - confidence/deadline 8/24/48 B, 1 bounded retry
  8. adaptive_retry_fallback     - adaptive_retry + onboard local fallback inference
"""
import argparse
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
import zlib
import numpy as np
from .data import load_har
from .model import macro_f1
from .protocol_v2 import MAX_PAYLOAD, WIRE_OVERHEAD
from .registry import load_model

STRATEGIES = (
    "raw_sensor",
    "lossless_compressed_sensor",
    "fixed_8b",
    "fixed_24b",
    "fixed_48b",
    "adaptive_no_retry",
    "adaptive_retry",
    "adaptive_retry_fallback",
)
RAW_WINDOW_BYTES = 6 * 128 * 4  # 3,072 B float32
FRAG_PAYLOAD = 1024             # <= MAX_PAYLOAD (1200 B)
# Student-t 97.5th percentile two-sided multipliers for df = 1..10 (95% CI).
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    group: str
    bitrate_bps: int
    one_way_ms: float = 20.0
    jitter_ms: float = 0.0
    loss_mode: str = "random"   # random | burst | disconnect | bw_drop
    loss_prob: float = 0.0
    ack_loss_prob: float = 0.0
    dup_prob: float = 0.0
    corrupt_prob: float = 0.0
    reorder_prob: float = 0.0
    reorder_extra_ms: float = 25.0
    p_gb: float = 0.05
    p_bg: float = 0.30
    degraded_bitrate_bps: int | None = None
    disconnect_frac: float = 0.05
    deadline_ms: float = 150.0


def _t_crit(n: int) -> float:
    if n <= 1:
        return 0.0
    df = n - 1
    return _T95.get(df, 1.96)


def summarize_values(vals: list[float | None]) -> dict:
    clean = [float(v) for v in vals if v is not None and math.isfinite(v)]
    if not clean:
        return {"mean": None, "std": None, "ci95_low": None, "ci95_high": None, "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(arr.mean())
    if len(arr) == 1:
        return {"mean": mean, "std": 0.0, "ci95_low": mean, "ci95_high": mean, "n": 1}
    std = float(arr.std(ddof=1))
    half = _t_crit(len(arr)) * std / math.sqrt(len(arr))
    return {"mean": mean, "std": std, "ci95_low": mean - half, "ci95_high": mean + half, "n": int(len(arr))}


def paired_summary(a_vals: list[float], b_vals: list[float]) -> dict:
    diffs = np.asarray(a_vals, dtype=np.float64) - np.asarray(b_vals, dtype=np.float64)
    stats = summarize_values(diffs.tolist())
    stats["wins_a"] = int(np.sum(diffs > 1e-12))
    stats["wins_b"] = int(np.sum(diffs < -1e-12))
    stats["ties"] = int(np.sum(np.abs(diffs) <= 1e-12))
    return stats


def _build_loss_trace(rng: np.random.Generator, n: int, slots: int, sc: ScenarioSpec) -> np.ndarray:
    if sc.loss_mode == "burst":
        flat = np.zeros(n * slots, dtype=bool)
        bad = False
        for i in range(len(flat)):
            if bad:
                flat[i] = True
                if rng.random() < sc.p_bg:
                    bad = False
            elif rng.random() < sc.p_gb:
                bad = True
                flat[i] = True
        return flat.reshape(n, slots)
    if sc.loss_mode == "disconnect":
        drops = np.zeros((n, slots), dtype=bool)
        start = n // 3
        width = max(1, int(round(n * sc.disconnect_frac)))
        drops[start:min(n, start + width), :] = True
        return drops
    return rng.random((n, slots)) < sc.loss_prob


def _compressed_sizes(windows: np.ndarray | None, n: int) -> np.ndarray:
    """Measure real zlib-compressed byte sizes per window (strictly lossless)."""
    if windows is None:
        # Explicit fallback only when raw archive is unavailable; tagged in metadata.
        return np.full(n, RAW_WINDOW_BYTES, dtype=np.int64)
    sizes = np.empty(n, dtype=np.int64)
    for i in range(n):
        raw = np.asarray(windows[i], dtype=np.float32).tobytes()
        comp = zlib.compress(raw, level=6)
        sizes[i] = len(comp)
    return sizes


def simulate_one_seed(
    sc: ScenarioSpec,
    probs: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_all: np.ndarray,
    comp_sizes: np.ndarray,
    seed: int,
    base_thr: float = 0.85,
    mid_thr: float = 0.92,
) -> dict:
    p8, p24, p48 = probs
    cls8, cls24, cls48 = p8.argmax(1), p24.argmax(1), p48.argmax(1)
    conf8, conf24 = p8.max(1), p24.max(1)
    n = len(y_all)

    rng = np.random.default_rng(seed)
    slots = 8  # generous upper bound on fragments/attempts per window
    drops = _build_loss_trace(rng, n, slots, sc)
    ack_drops = rng.random((n, slots)) < sc.ack_loss_prob
    corrupts = rng.random((n, slots)) < sc.corrupt_prob
    dups = rng.random((n, slots)) < sc.dup_prob
    reorders = rng.random((n, slots)) < sc.reorder_prob
    jitters = rng.normal(0.0, sc.jitter_ms, size=(n, slots)) if sc.jitter_ms > 0 else np.zeros((n, slots))

    def link_bps(win_idx: int) -> int:
        if sc.loss_mode == "bw_drop" and sc.degraded_bitrate_bps is not None:
            if (n // 3) <= win_idx < (2 * n // 3):
                return sc.degraded_bitrate_bps
        return sc.bitrate_bps

    def ser_ms(nbytes: int, bps: int) -> float:
        return (nbytes * 8.0 * 1000.0) / float(bps)

    out = {}
    for strat in STRATEGIES:
        gw_preds = np.full(n, -1, dtype=int)
        final_preds = np.full(n, -1, dtype=int)
        latencies = []
        wire_bytes = 0
        payload_bytes_delivered = 0
        initial_pkts = 0
        retry_pkts = 0
        eligible_retries = 0
        recovered = 0
        fallbacks = 0
        dup_suppressed = 0
        corrupt_rejected = 0
        total_time_ms = 0.0

        for i in range(n):
            bps = link_bps(i)
            if strat in ("raw_sensor", "lossless_compressed_sensor"):
                total_payload = RAW_WINDOW_BYTES if strat == "raw_sensor" else int(comp_sizes[i])
                n_frags = max(1, (total_payload + FRAG_PAYLOAD - 1) // FRAG_PAYLOAD)
                t = 0.0
                ok = True
                max_arr = 0.0
                rem = total_payload
                for f_idx in range(n_frags):
                    slot = min(f_idx, slots - 1)
                    plen = min(FRAG_PAYLOAD, rem)
                    rem -= plen
                    nbytes = plen + WIRE_OVERHEAD
                    t += ser_ms(nbytes, bps)
                    wire_bytes += nbytes
                    initial_pkts += 1
                    extra_reorder = sc.reorder_extra_ms if reorders[i, slot] else 0.0
                    arr = t + max(0.0, sc.one_way_ms + jitters[i, slot]) + extra_reorder
                    if corrupts[i, slot]:
                        corrupt_rejected += 1
                        ok = False
                    elif drops[i, slot] or arr > sc.deadline_ms:
                        ok = False
                    else:
                        if dups[i, slot]:
                            dup_suppressed += 1
                        if arr > max_arr:
                            max_arr = arr
                total_time_ms += max_arr if ok else sc.deadline_ms
                if ok and max_arr <= sc.deadline_ms:
                    gw_preds[i] = int(cls48[i])
                    final_preds[i] = int(cls48[i])
                    payload_bytes_delivered += total_payload
                    latencies.append(max_arr)
            else:
                allow_retry = strat in ("adaptive_retry", "adaptive_retry_fallback")
                allow_fallback = strat == "adaptive_retry_fallback"
                if strat == "fixed_8b":
                    prefix = 8
                elif strat == "fixed_24b":
                    prefix = 24
                elif strat == "fixed_48b":
                    prefix = 48
                else:
                    if ser_ms(48 + WIRE_OVERHEAD, bps) + sc.one_way_ms > sc.deadline_ms - 5.0:
                        prefix = 8
                    elif conf8[i] >= base_thr:
                        prefix = 8
                    elif conf24[i] >= mid_thr or ser_ms(48 + WIRE_OVERHEAD, bps) + sc.one_way_ms > sc.deadline_ms - 20.0:
                        prefix = 24
                    else:
                        prefix = 48

                cls_map = {8: int(cls8[i]), 24: int(cls24[i]), 48: int(cls48[i])}
                nbytes = prefix + WIRE_OVERHEAD
                t_tx = ser_ms(nbytes, bps)
                wire_bytes += nbytes
                initial_pkts += 1
                extra_r1 = sc.reorder_extra_ms if reorders[i, 0] else 0.0
                arr1 = t_tx + max(0.0, sc.one_way_ms + jitters[i, 0]) + extra_r1

                first_corrupt = bool(corrupts[i, 0])
                if first_corrupt:
                    corrupt_rejected += 1
                first_gw_ok = (not drops[i, 0]) and (not first_corrupt) and (arr1 <= sc.deadline_ms)
                first_ack_ok = first_gw_ok and (not ack_drops[i, 0])

                if first_gw_ok and dups[i, 0]:
                    dup_suppressed += 1

                if first_gw_ok:
                    gw_preds[i] = cls_map[prefix]
                    final_preds[i] = cls_map[prefix]
                    payload_bytes_delivered += prefix
                    latencies.append(arr1)
                    total_time_ms += arr1
                    # ACK loss triggers a wasted retry on retry-enabled strategies (duplicate suppressed!).
                    if allow_retry and not first_ack_ok:
                        ack_to = t_tx + 2.0 * sc.one_way_ms + max(5.0, sc.jitter_ms)
                        arr2 = ack_to + t_tx + max(0.0, sc.one_way_ms + jitters[i, 1])
                        if arr2 <= sc.deadline_ms:
                            wire_bytes += nbytes
                            retry_pkts += 1
                            if not drops[i, 1] and not corrupts[i, 1]:
                                dup_suppressed += 1
                else:
                    if allow_retry:
                        eligible_retries += 1
                        ack_to = t_tx + 2.0 * sc.one_way_ms + max(5.0, sc.jitter_ms)
                        arr2 = ack_to + t_tx + max(0.0, sc.one_way_ms + jitters[i, 1])
                        if arr2 <= sc.deadline_ms:
                            wire_bytes += nbytes
                            retry_pkts += 1
                            c2 = bool(corrupts[i, 1])
                            if c2:
                                corrupt_rejected += 1
                            if (not drops[i, 1]) and (not c2):
                                gw_preds[i] = cls_map[prefix]
                                final_preds[i] = cls_map[prefix]
                                payload_bytes_delivered += prefix
                                latencies.append(arr2)
                                recovered += 1
                                total_time_ms += arr2
                            else:
                                total_time_ms += sc.deadline_ms
                        else:
                            total_time_ms += sc.deadline_ms
                    else:
                        total_time_ms += sc.deadline_ms

                    if gw_preds[i] < 0 and allow_fallback:
                        final_preds[i] = cls_map[prefix]
                        fallbacks += 1

        gw_mask = gw_preds >= 0
        cov_mask = final_preds >= 0
        throughput_bps = (payload_bytes_delivered * 8.0 * 1000.0) / max(1.0, total_time_ms)
        out[strat] = {
            "deadline_success_rate": float(gw_mask.mean()),
            "classification_coverage": float(cov_mask.mean()),
            "end_to_end_macro_f1": macro_f1(y_all, final_preds),
            "network_only_macro_f1": macro_f1(y_all, gw_preds),
            "wire_bytes_per_window": float(wire_bytes / n),
            "effective_throughput_bps": float(throughput_bps),
            "latency_p50_ms": float(np.percentile(latencies, 50)) if latencies else None,
            "latency_p95_ms": float(np.percentile(latencies, 95)) if latencies else None,
            "latency_p99_ms": float(np.percentile(latencies, 99)) if latencies else None,
            "retransmission_overhead_ratio": float(retry_pkts / max(1, initial_pkts)),
            "recovery_success_rate": float(recovered / eligible_retries) if eligible_retries else None,
            "fallback_frequency": float(fallbacks / n),
            "duplicate_suppressed": int(dup_suppressed),
            "corrupted_rejected": int(corrupt_rejected),
        }
    return out


def compute_pareto_frontier(strategy_summaries: dict, x_key: str, y_key: str = "end_to_end_macro_f1") -> list[str]:
    """Return strategy names on the Pareto frontier minimizing x_key and maximizing y_key."""
    pts = []
    for name, m in strategy_summaries.items():
        xv = m[x_key]["mean"]
        yv = m[y_key]["mean"]
        if xv is not None and yv is not None:
            pts.append((name, float(xv), float(yv)))
    frontier = []
    for name, x, y in pts:
        dominated = any(
            (ox <= x and oy >= y) and (ox < x or oy > y)
            for oname, ox, oy in pts
            if oname != name
        )
        if not dominated:
            frontier.append(name)
    return sorted(frontier, key=lambda s: strategy_summaries[s][x_key]["mean"])


def run_manifest(manifest_path: str | Path, uci_har_path: str | None = None) -> dict:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    model_id = manifest["model_id"]
    seeds = [int(s) for s in manifest["seeds"]]
    max_windows = manifest.get("max_windows")
    loaded = load_model(model_id)

    with np.load(loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as z:
        q_all = z["q"].astype(np.int8)
        y_all = z["y"].astype(np.int64)
    if max_windows and max_windows < len(y_all):
        idx = np.linspace(0, len(y_all) - 1, int(max_windows), dtype=int)
        q_all, y_all = q_all[idx], y_all[idx]

    windows = None
    comp_source = "raw_fallback_no_archive"
    if uci_har_path and Path(uci_har_path).exists():
        _, test, _ = load_har(uci_har_path)
        w_all = test[0].astype(np.float32)
        if max_windows and max_windows < len(w_all):
            idx = np.linspace(0, len(w_all) - 1, int(max_windows), dtype=int)
            w_all = w_all[idx]
        windows = w_all
        comp_source = "real_uci_har_zlib_level6"

    comp_sizes = _compressed_sizes(windows, len(y_all))
    probs = (
        loaded.model.predict_latent(q_all[:, :8]),
        loaded.model.predict_latent(q_all[:, :24]),
        loaded.model.predict_latent(q_all[:, :48]),
    )

    metrics = (
        "deadline_success_rate",
        "classification_coverage",
        "end_to_end_macro_f1",
        "network_only_macro_f1",
        "wire_bytes_per_window",
        "effective_throughput_bps",
        "latency_p50_ms",
        "latency_p95_ms",
        "latency_p99_ms",
        "retransmission_overhead_ratio",
        "recovery_success_rate",
        "fallback_frequency",
    )

    scenarios_out = []
    for raw_sc in manifest["scenarios"]:
        sc = ScenarioSpec(**raw_sc)
        per_seed = [simulate_one_seed(sc, probs, y_all, comp_sizes, seed=s) for s in seeds]
        agg = {}
        for strat in STRATEGIES:
            agg[strat] = {mk: summarize_values([ps[strat][mk] for ps in per_seed]) for mk in metrics}

        paired = {}
        for ref in ("fixed_8b", "fixed_48b", "raw_sensor", "lossless_compressed_sensor"):
            paired[f"adaptive_retry_vs_{ref}"] = {
                "end_to_end_macro_f1": paired_summary(
                    [ps["adaptive_retry"]["end_to_end_macro_f1"] for ps in per_seed],
                    [ps[ref]["end_to_end_macro_f1"] for ps in per_seed],
                ),
                "deadline_success_rate": paired_summary(
                    [ps["adaptive_retry"]["deadline_success_rate"] for ps in per_seed],
                    [ps[ref]["deadline_success_rate"] for ps in per_seed],
                ),
            }

        pareto_bytes = compute_pareto_frontier(agg, "wire_bytes_per_window", "end_to_end_macro_f1")
        pareto_lat = compute_pareto_frontier(agg, "latency_p95_ms", "end_to_end_macro_f1")
        scenarios_out.append({
            "spec": asdict(sc),
            "summary": agg,
            "paired_comparisons": paired,
            "pareto_frontier_bytes_f1": pareto_bytes,
            "pareto_frontier_latency_f1": pareto_lat,
        })

    return {
        "schema_version": 1,
        "aerion_version": "0.8.1",
        "evidence_type": "discrete_event_simulation",
        "disclaimer": (
            "Trace-driven discrete-event simulation using identical real UCI HAR windows and "
            "matched RNG traces per seed. Separate from Linux kernel netem, virtual-device "
            "UDP loopback, and physical ESP32 Wi-Fi measurements."
        ),
        "manifest_name": manifest.get("name", Path(manifest_path).stem),
        "model_id": model_id,
        "windows": int(len(y_all)),
        "seeds": seeds,
        "compression_source": comp_source,
        "mean_compressed_sensor_bytes": float(comp_sizes.mean()),
        "mean_raw_sensor_bytes": float(RAW_WINDOW_BYTES),
        "scenarios": scenarios_out,
    }


def write_csv(report: dict, path: str | Path):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scenario", "group", "strategy", "bitrate_bps", "loss_mode", "loss_prob", "deadline_ms",
        "deadline_success_mean", "coverage_mean", "f1_mean", "f1_ci95_low", "f1_ci95_high",
        "wire_bytes_mean", "throughput_bps_mean", "lat_p50_ms", "lat_p95_ms", "lat_p99_ms",
        "retx_ratio_mean", "recovery_rate_mean", "fallback_freq_mean",
    ]
    with dest.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for sc in report["scenarios"]:
            sp = sc["spec"]
            for strat, m in sc["summary"].items():
                w.writerow({
                    "scenario": sp["name"],
                    "group": sp["group"],
                    "strategy": strat,
                    "bitrate_bps": sp["bitrate_bps"],
                    "loss_mode": sp["loss_mode"],
                    "loss_prob": sp["loss_prob"],
                    "deadline_ms": sp["deadline_ms"],
                    "deadline_success_mean": m["deadline_success_rate"]["mean"],
                    "coverage_mean": m["classification_coverage"]["mean"],
                    "f1_mean": m["end_to_end_macro_f1"]["mean"],
                    "f1_ci95_low": m["end_to_end_macro_f1"]["ci95_low"],
                    "f1_ci95_high": m["end_to_end_macro_f1"]["ci95_high"],
                    "wire_bytes_mean": m["wire_bytes_per_window"]["mean"],
                    "throughput_bps_mean": m["effective_throughput_bps"]["mean"],
                    "lat_p50_ms": m["latency_p50_ms"]["mean"],
                    "lat_p95_ms": m["latency_p95_ms"]["mean"],
                    "lat_p99_ms": m["latency_p99_ms"]["mean"],
                    "retx_ratio_mean": m["retransmission_overhead_ratio"]["mean"],
                    "recovery_rate_mean": m["recovery_success_rate"]["mean"],
                    "fallback_freq_mean": m["fallback_frequency"]["mean"],
                })


def _svg_line_chart(title: str, x_labels: list[str], series: dict[str, list[float]], y_label: str, path: Path):
    W, H = 760, 320
    pad_l, pad_r, pad_t, pad_b = 58, 175, 42, 46
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    colors = {
        "adaptive_retry_fallback": "#5eead4",
        "adaptive_retry": "#38bdf8",
        "adaptive_no_retry": "#a78bfa",
        "fixed_8b": "#f5b942",
        "fixed_24b": "#fb923c",
        "fixed_48b": "#f472b6",
        "lossless_compressed_sensor": "#94a3b8",
        "raw_sensor": "#f87171",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0b1320" rx="10"/>',
        f'<text x="{pad_l}" y="26" fill="#eaf1fa" font-family="system-ui,sans-serif" font-size="14" font-weight="700">{title}</text>',
        f'<text x="16" y="{pad_t + ph // 2}" fill="#9cb1c9" font-family="system-ui,sans-serif" font-size="11" transform="rotate(-90 16 {pad_t + ph // 2})" text-anchor="middle">{y_label}</text>',
    ]
    for g in range(5):
        yv = g / 4.0
        y = pad_t + ph * (1.0 - yv)
        lines.append(f'<line x1="{pad_l}" x2="{pad_l + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#1f2e45"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="#9cb1c9" font-family="monospace" font-size="10" text-anchor="end">{yv:.2f}</text>')
    n_x = max(1, len(x_labels) - 1)
    for i, xl in enumerate(x_labels):
        x = pad_l + pw * (i / n_x)
        lines.append(f'<text x="{x:.1f}" y="{pad_t + ph + 20}" fill="#9cb1c9" font-family="monospace" font-size="10" text-anchor="middle">{xl}</text>')
    ly = pad_t + 14
    for sname, vals in series.items():
        col = colors.get(sname, "#e2e8f0")
        pts = " ".join(f"{pad_l + pw * (i / n_x):.1f},{pad_t + ph * (1.0 - max(0.0, min(1.0, v))):.1f}" for i, v in enumerate(vals))
        lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{pts}"/>')
        for i, v in enumerate(vals):
            cx = pad_l + pw * (i / n_x)
            cy = pad_t + ph * (1.0 - max(0.0, min(1.0, v)))
            lines.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3" fill="{col}"/>')
        lines.append(f'<rect x="{pad_l + pw + 14}" y="{ly - 8}" width="10" height="10" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{pad_l + pw + 28}" y="{ly}" fill="#cbd5e1" font-family="monospace" font-size="9.5">{sname}</text>')
        ly += 20
    lines.append('</svg>')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _svg_pareto(sc: dict, path: Path):
    W, H = 760, 320
    pad_l, pad_r, pad_t, pad_b = 58, 175, 42, 46
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    frontier = set(sc["pareto_frontier_bytes_f1"])
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0b1320" rx="10"/>',
        f'<text x="{pad_l}" y="26" fill="#eaf1fa" font-family="system-ui,sans-serif" font-size="14" font-weight="700">Pareto Frontier (log10 Wire B/win vs Macro-F1) — {sc["spec"]["name"]}</text>',
    ]
    xs = [math.log10(max(1.0, m["wire_bytes_per_window"]["mean"])) for m in sc["summary"].values()]
    x_min, x_max = min(xs) - 0.15, max(xs) + 0.15
    for g in range(5):
        yv = g / 4.0
        y = pad_t + ph * (1.0 - yv)
        lines.append(f'<line x1="{pad_l}" x2="{pad_l + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#1f2e45"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="#9cb1c9" font-family="monospace" font-size="10" text-anchor="end">{yv:.2f}</text>')
    for tick in (50, 100, 500, 1000, 3000):
        lx = math.log10(tick)
        if x_min <= lx <= x_max:
            px = pad_l + pw * ((lx - x_min) / (x_max - x_min))
            lines.append(f'<text x="{px:.1f}" y="{pad_t + ph + 20}" fill="#9cb1c9" font-family="monospace" font-size="10" text-anchor="middle">{tick}B</text>')
    ly = pad_t + 14
    for sname, m in sc["summary"].items():
        xv = math.log10(max(1.0, m["wire_bytes_per_window"]["mean"]))
        yv = m["end_to_end_macro_f1"]["mean"]
        px = pad_l + pw * ((xv - x_min) / (x_max - x_min))
        py = pad_t + ph * (1.0 - max(0.0, min(1.0, yv)))
        col = "#5eead4" if sname in frontier else "#64748b"
        r = 6 if sname in frontier else 4
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#0b1320" stroke-width="1.5"/>')
        tag = "* " if sname in frontier else "  "
        lines.append(f'<text x="{pad_l + pw + 12}" y="{ly}" fill="{col}" font-family="monospace" font-size="9.5">{tag}{sname}</text>')
        ly += 20
    lines.append('</svg>')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_charts(report: dict, out_dir: str | Path):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    subset = ("raw_sensor", "lossless_compressed_sensor", "fixed_8b", "fixed_48b", "adaptive_no_retry", "adaptive_retry", "adaptive_retry_fallback")

    for group, fname, title, label_fn in (
        ("bandwidth", "bandwidth_sweep.svg", "Bandwidth Sweep (4–512 kbps) — Macro-F1", lambda s: f"{s['spec']['bitrate_bps']//1000}k"),
        ("loss", "loss_sweep.svg", "Random Loss Sweep (0–30% @ 128 kbps) — Macro-F1", lambda s: f"{int(round(s['spec']['loss_prob']*100))}%"),
        ("deadline", "deadline_sweep.svg", "Deadline Sweep (50–500 ms @ 128 kbps, 10% loss) — Macro-F1", lambda s: f"{int(s['spec']['deadline_ms'])}ms"),
    ):
        scs = [s for s in report["scenarios"] if s["spec"]["group"] == group]
        if scs:
            x_labels = [label_fn(s) for s in scs]
            series = {st: [s["summary"][st]["end_to_end_macro_f1"]["mean"] for s in scs] for st in subset}
            _svg_line_chart(title, x_labels, series, "End-to-end Macro-F1", out / fname)

    loss15 = [s for s in report["scenarios"] if s["spec"]["name"] == "loss_15pct_128kbps"]
    if loss15:
        _svg_pareto(loss15[0], out / "pareto_frontier.svg")


def main():
    p = argparse.ArgumentParser(description="Run AERION v0.8.1 network benchmarking manifest.")
    p.add_argument("--manifest", default="configs/net_bench_v08_initial.json")
    p.add_argument("--uci-har", default="uci_har.zip")
    p.add_argument("--out-dir", default="evidence/v0.8")
    p.add_argument("--no-charts", action="store_true")
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    report = run_manifest(a.manifest, uci_har_path=a.uci_har)
    (out / "net_bench_v08_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_csv(report, out / "net_bench_v08_summary.csv")
    pareto = {
        sc["spec"]["name"]: {
            "bytes_f1": sc["pareto_frontier_bytes_f1"],
            "latency_f1": sc["pareto_frontier_latency_f1"],
        }
        for sc in report["scenarios"]
    }
    (out / "pareto_frontier.json").write_text(json.dumps(pareto, indent=2) + "\n", encoding="utf-8")
    if not a.no_charts:
        generate_charts(report, out)
    print(f"Wrote {out} ({len(report['scenarios'])} scenarios, {len(report['seeds'])} seeds, comp={report['compression_source']})")


if __name__ == "__main__":
    main()
