"""AERION v0.8.2 — Validation-tuned vs untouched-test evaluation of adaptive policies.

Strictly separates:
  - Validation split (5 subjects, 1,775 real UCI HAR windows):
      Fits TemperatureCalibrator + empirical marginal gain table + policy weights/thresholds.
  - Untouched Test split (9 disjoint subjects, 2,947 real UCI HAR windows):
      Final matched-trace evaluation across 9 policies and 10 network conditions.

Evidence type: strictly tagged "discrete_event_simulation".
"""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import numpy as np
from .data import load_har
from .model import DIMS, macro_f1
from .net_bench_v08 import ScenarioSpec, _build_loss_trace, paired_summary, summarize_values
from .protocol_v2 import WIRE_OVERHEAD
from .policy_v082 import (
    ExpectedUtilityPolicy,
    LinkEstimator,
    PolicyConfig,
    calibration_metrics,
    export_policy_header,
    fit_calibrator,
    save_calibration_json,
)
from .registry import load_model
from .v2_transport import choose_adaptive_prefix

MODELS = ("orient_robust_uci_clean", "hybrid_uci_aug")
POLICIES = (
    "fixed_8b",
    "fixed_24b",
    "fixed_48b",
    "heuristic_v073",
    "confidence_threshold",
    "expected_utility_no_hyst",
    "expected_utility",
    "expected_utility_fallback",
    "oracle_upper_bound",
)
SEEDS = [2026, 2027, 2028, 2029, 2030]

EVAL_SCENARIOS = [
    ScenarioSpec("clean_128kbps", "clean", 128_000, one_way_ms=20.0, jitter_ms=0.0, loss_prob=0.0, deadline_ms=150.0),
    ScenarioSpec("loss_5pct_128kbps", "loss", 128_000, one_way_ms=20.0, jitter_ms=5.0, loss_prob=0.05, deadline_ms=150.0),
    ScenarioSpec("loss_15pct_128kbps", "loss", 128_000, one_way_ms=20.0, jitter_ms=5.0, loss_prob=0.15, deadline_ms=150.0),
    ScenarioSpec("loss_30pct_128kbps", "loss", 128_000, one_way_ms=20.0, jitter_ms=5.0, loss_prob=0.30, deadline_ms=150.0),
    ScenarioSpec("tight_bw_16kbps", "bandwidth", 16_000, one_way_ms=20.0, jitter_ms=3.0, loss_prob=0.05, deadline_ms=100.0),
    ScenarioSpec("tight_deadline_55ms", "deadline", 128_000, one_way_ms=18.0, jitter_ms=3.0, loss_prob=0.10, deadline_ms=55.0),
    ScenarioSpec("gilbert_elliott_burst", "impairment", 128_000, one_way_ms=20.0, jitter_ms=5.0, loss_mode="burst", p_gb=0.05, p_bg=0.30, deadline_ms=150.0),
    ScenarioSpec("sudden_bw_drop_256_to_16", "impairment", 256_000, one_way_ms=20.0, jitter_ms=5.0, loss_mode="bw_drop", loss_prob=0.05, degraded_bitrate_bps=16_000, deadline_ms=150.0),
    ScenarioSpec("disconnect_reconnect", "impairment", 128_000, one_way_ms=20.0, jitter_ms=5.0, loss_mode="disconnect", disconnect_frac=0.05, deadline_ms=150.0),
    ScenarioSpec("missing_feedback_20pct", "impairment", 128_000, one_way_ms=20.0, jitter_ms=5.0, loss_prob=0.05, ack_loss_prob=0.20, deadline_ms=150.0),
]

VAL_SCENARIOS = [
    ScenarioSpec("val_clean_128k", "val", 128_000, one_way_ms=20.0, jitter_ms=3.0, loss_prob=0.0, deadline_ms=150.0),
    ScenarioSpec("val_loss_15pct", "val", 128_000, one_way_ms=20.0, jitter_ms=5.0, loss_prob=0.15, deadline_ms=150.0),
    ScenarioSpec("val_tight_bw_16k", "val", 16_000, one_way_ms=20.0, jitter_ms=3.0, loss_prob=0.05, deadline_ms=100.0),
]


def _load_val_and_test(model_id: str, uci_har_path: str = "uci_har.zip"):
    loaded = load_model(model_id)
    split_path = loaded.resolved_path.with_name("split_assignments.npz")
    with np.load(split_path, allow_pickle=False) as s:
        train_subjs = set(int(str(x).split(":")[1]) for x in s["train_subjects"])
        val_subjs = set(int(str(x).split(":")[1]) for x in s["validation_subjects"])
        test_subjs = set(int(str(x).split(":")[1]) for x in s["test_subjects"])
    assert not (train_subjs & val_subjs), "train/val subject leakage!"
    assert not (train_subjs & test_subjs), "train/test subject leakage!"
    assert not (val_subjs & test_subjs), "val/test subject leakage!"

    train_all, _, _ = load_har(uci_har_path)
    w_tr, y_tr, s_tr = train_all
    val_mask = np.isin(s_tr, sorted(val_subjs))
    val_w, val_y = w_tr[val_mask], y_tr[val_mask]
    val_q = loaded.encode_windows(val_w)

    with np.load(loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as t:
        test_q, test_y = t["q"].astype(np.int8), t["y"].astype(np.int64)

    val_probs = tuple(loaded.model.predict_latent(val_q[:, :d]) for d in DIMS)
    test_probs = tuple(loaded.model.predict_latent(test_q[:, :d]) for d in DIMS)
    return loaded, (val_q, val_probs, val_y, sorted(val_subjs)), (test_q, test_probs, test_y, sorted(test_subjs))


def simulate_policy_seed(
    policy_name: str,
    sc: ScenarioSpec,
    raw_probs: tuple[np.ndarray, np.ndarray, np.ndarray],
    cal_probs: tuple[np.ndarray, np.ndarray, np.ndarray],
    y_all: np.ndarray,
    seed: int,
    *,
    calibrator,
    eu_cfg: PolicyConfig,
    conf_thr: tuple[float, float] = (0.85, 0.92),
    capture_samples: int = 0,
) -> tuple[dict, list[dict]]:
    p8, p24, p48 = raw_probs
    cp8, cp24, _ = cal_probs
    cls_map = {8: p8.argmax(1), 24: p24.argmax(1), 48: p48.argmax(1)}
    conf8_raw, conf24_raw = p8.max(1), p24.max(1)
    conf8_cal, conf24_cal = cp8.max(1), cp24.max(1)
    n = len(y_all)

    rng = np.random.default_rng(seed)
    slots = 6
    drops = _build_loss_trace(rng, n, slots, sc)
    ack_drops = rng.random((n, slots)) < sc.ack_loss_prob
    jitters = rng.normal(0.0, sc.jitter_ms, size=(n, slots)) if sc.jitter_ms > 0 else np.zeros((n, slots))

    def link_bps(idx: int) -> int:
        if sc.loss_mode == "bw_drop" and sc.degraded_bitrate_bps is not None:
            if (n // 3) <= idx < (2 * n // 3):
                return sc.degraded_bitrate_bps
        return sc.bitrate_bps

    def ser_ms(nbytes: int, bps: int) -> float:
        return (nbytes * 8.0 * 1000.0) / float(bps)

    est = LinkEstimator(init_rtt_ms=max(20.0, sc.one_way_ms * 2.0), init_jitter_ms=max(5.0, sc.jitter_ms), init_bitrate_bps=float(sc.bitrate_bps))
    cfg_no_fb = PolicyConfig(**{**asdict(eu_cfg), "enable_fallback": False})
    eu_pol = ExpectedUtilityPolicy(calibrator, eu_cfg if policy_name == "expected_utility_fallback" else cfg_no_fb)

    gw_preds = np.full(n, -1, dtype=int)
    final_preds = np.full(n, -1, dtype=int)
    latencies = []
    wire_bytes = 0
    initial_pkts = 0
    retry_pkts = 0
    fallbacks = 0
    switches = 0
    prev_sent = None
    budget_violations = 0
    samples = []

    for i in range(n):
        bps = link_bps(i)
        snap = est.snapshot()
        decision_expl = None

        if policy_name == "fixed_8b":
            chosen, max_r, retry_to, use_fb = 8, 0, 0.0, False
        elif policy_name == "fixed_24b":
            chosen, max_r, retry_to, use_fb = 24, 0, 0.0, False
        elif policy_name == "fixed_48b":
            chosen, max_r, retry_to, use_fb = 48, 0, 0.0, False
        elif policy_name == "heuristic_v073":
            # Existing heuristic mirroring aerion/v2_transport.choose_adaptive_prefix
            if sc.deadline_ms - snap.rtt_ms * 0.5 < 10.0:
                chosen = 8
            elif conf8_raw[i] >= 0.80:
                chosen = 8
            elif conf24_raw[i] >= 0.90 or sc.deadline_ms < 50.0:
                chosen = 24
            else:
                chosen = 48
            max_r = 1
            retry_to = max(30.0, snap.rtt_ms * 1.5)
            use_fb = False
        elif policy_name == "confidence_threshold":
            b_thr, m_thr = conf_thr
            if conf8_raw[i] >= b_thr:
                chosen = 8
            elif conf24_raw[i] >= m_thr:
                chosen = 24
            else:
                chosen = 48
            max_r = 1
            retry_to = max(30.0, snap.rtt_ms * 1.5)
            use_fb = False
        elif policy_name in ("expected_utility", "expected_utility_no_hyst", "expected_utility_fallback"):
            dec = eu_pol.decide(
                conf8=float(conf8_cal[i]),
                conf24=float(conf24_cal[i]),
                conf48=None,  # embedded-safe: never peeks at 48B confidence locally
                snap=snap,
                budget_ms=sc.deadline_ms,
                use_hysteresis=(policy_name != "expected_utility_no_hyst"),
            )
            chosen, max_r, retry_to, use_fb = dec.selected_bytes, dec.max_retries, dec.retry_timeout_ms, dec.use_fallback
            # Verify strict budget compliance under stated estimator assumptions.
            if not use_fb:
                k_sig = eu_cfg.k_sigma_uncertain if snap.is_uncertain else eu_cfg.k_sigma
                est_del = snap.delivery_ucb_ms(chosen + WIRE_OVERHEAD, k_sigma=k_sig)
                if est_del > sc.deadline_ms + 1e-6:
                    budget_violations += 1
            if capture_samples and len(samples) < capture_samples and (i % max(1, n // capture_samples) == 0):
                samples.append({"window": i, "decision": dec.to_dict()})
        elif policy_name == "oracle_upper_bound":
            # Theoretical upper bound: peeks at y[i] to choose smallest correct representation.
            yi = int(y_all[i])
            chosen = 8
            for d in DIMS:
                if cls_map[d][i] == yi:
                    chosen = d
                    break
            else:
                chosen = 48
            # Oracle knows if attempt 0 drops.
            max_r = 2 if bool(drops[i, 0]) else 0
            retry_to = max(12.0, sc.one_way_ms * 2.0 + 2.0)
            use_fb = False
        else:
            raise ValueError(f"unknown policy: {policy_name}")

        if use_fb:
            fallbacks += 1
            final_preds[i] = int(cls_map[8][i])
            # Sender intentionally stayed in local fallback (no packet sent); do NOT fabricate loss.
            continue

        if prev_sent is not None and chosen != prev_sent:
            switches += 1
        prev_sent = chosen

        wb = chosen + WIRE_OVERHEAD
        delivered = False
        arr_ms = None
        ack_lost_on_delivery = False
        for attempt in range(0, max_r + 1):
            start_t = attempt * retry_to
            if start_t >= sc.deadline_ms:
                break
            wire_bytes += wb
            if attempt == 0:
                initial_pkts += 1
            else:
                retry_pkts += 1
            slot = min(attempt, slots - 1)
            if drops[i, slot]:
                continue
            ow = ser_ms(wb, bps) + max(0.0, sc.one_way_ms + jitters[i, slot])
            t_arr = start_t + ow
            if t_arr <= sc.deadline_ms:
                delivered = True
                arr_ms = t_arr
                ack_lost_on_delivery = bool(ack_drops[i, slot])
                break

        if delivered:
            gw_preds[i] = int(cls_map[chosen][i])
            final_preds[i] = gw_preds[i]
            latencies.append(arr_ms)
            if ack_lost_on_delivery:
                # Missing feedback simulation: receiver got the frame, sender did NOT get ACK.
                est.observe_missing_feedback()
            else:
                # Causal ACK observation with true round-trip + propagation timing.
                obs_ow = ser_ms(wb, bps) + max(0.5, sc.one_way_ms + jitters[i, 0])
                obs_rtt = obs_ow + max(0.5, sc.one_way_ms + jitters[i, 1])
                est.observe_delivery(delivered=True, rtt_ms=obs_rtt, one_way_ms=obs_ow, wire_bytes=wb)
        else:
            est.observe_delivery(delivered=False)
            if policy_name == "expected_utility_fallback":
                fallbacks += 1
                final_preds[i] = int(cls_map[8][i])

    # Strict v0.8.1 compatible macro-F1: unpredicted windows count as errors (not skipped).
    def e2e_f1(preds: np.ndarray) -> float:
        ok = preds >= 0
        if not ok.any():
            return 0.0
        mapped = np.where(ok, preds, -1)
        return float(macro_f1(y_all, mapped))

    ds_rate = float((gw_preds >= 0).mean())
    cov_rate = float((final_preds >= 0).mean())
    lat_arr = np.asarray(latencies, dtype=np.float64) if latencies else None
    out = {
        "deadline_success_rate": ds_rate,
        "classification_coverage": cov_rate,
        "end_to_end_macro_f1": e2e_f1(final_preds),
        "network_only_macro_f1": e2e_f1(gw_preds),
        "wire_bytes_per_window": float(wire_bytes) / float(n),
        "latency_p50_ms": float(np.percentile(lat_arr, 50)) if lat_arr is not None else None,
        "latency_p95_ms": float(np.percentile(lat_arr, 95)) if lat_arr is not None else None,
        "latency_p99_ms": float(np.percentile(lat_arr, 99)) if lat_arr is not None else None,
        "retransmission_overhead_ratio": float(retry_pkts) / float(max(1, initial_pkts)),
        "fallback_frequency": float(fallbacks) / float(n),
        "switch_rate": float(switches) / float(max(1, n - 1)),
        "budget_violations": int(budget_violations),
    }
    return out, samples


def tune_on_validation(val_raw, val_cal, val_y, calibrator):
    """Select confidence_threshold and expected_utility parameters strictly on VALIDATION."""
    # 1. Confidence threshold grid (same style as aerion/adaptive.py)
    best_ct = (0.85, 0.92)
    best_ct_score = -1e9
    vp8, vp24, vp48 = val_raw
    c8, c24 = vp8.max(1), vp24.max(1)
    p8c, p24c, p48c = vp8.argmax(1), vp24.argmax(1), vp48.argmax(1)
    for b_thr in (0.60, 0.70, 0.80, 0.85, 0.90, 0.95):
        for m_thr in (0.75, 0.85, 0.90, 0.95, 0.99):
            dims = np.where(c8 >= b_thr, 8, np.where(c24 >= m_thr, 24, 48))
            pred = np.where(dims == 8, p8c, np.where(dims == 24, p24c, p48c))
            f1 = macro_f1(val_y, pred)
            score = f1 - 0.002 * (dims.mean() / 48.0)
            if score > best_ct_score:
                best_ct_score = score
                best_ct = (b_thr, m_thr)

    # 2. Expected utility policy grid evaluated ONLY on VAL_SCENARIOS
    best_cfg = PolicyConfig()
    best_eu_score = -1e9
    for lbw in (0.005, 0.015, 0.030):
        for llat in (0.005, 0.015):
            for h_margin in (0.004, 0.010):
                cfg = PolicyConfig(lambda_bw=lbw, lambda_lat=llat, lambda_rtx=0.008, hysteresis_margin=h_margin)
                scores = []
                for sc in VAL_SCENARIOS:
                    res, _ = simulate_policy_seed(
                        "expected_utility", sc, val_raw, val_cal, val_y, seed=2026,
                        calibrator=calibrator, eu_cfg=cfg, conf_thr=best_ct,
                    )
                    # Balanced quality - modest byte/switch penalty
                    scores.append(res["end_to_end_macro_f1"] - 0.005 * (res["wire_bytes_per_window"] / 108.0) - 0.002 * res["switch_rate"])
                mean_s = float(np.mean(scores))
                if mean_s > best_eu_score:
                    best_eu_score = mean_s
                    best_cfg = cfg
    return best_ct, best_cfg


def _svg_calibration(cal_reports: dict, out_path: Path):
    W, H = 760, 320
    pad_l, pad_r, pad_t, pad_b = 58, 24, 46, 48
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0b1320" rx="10"/>',
        f'<text x="{pad_l}" y="26" fill="#eaf1fa" font-family="system-ui,sans-serif" font-size="14" font-weight="700">Validation-Calibrated Temperature Scaling — Untouched Test ECE (Before vs After)</text>',
    ]
    bars = []
    for mid, rep in cal_reports.items():
        for d in ("8", "24", "48"):
            bars.append((f"{mid.split('_')[0]}_{d}B", rep["test_before"][d]["ece"], rep["test_after"][d]["ece"]))
    max_y = max(0.05, max(max(b[1], b[2]) for b in bars) * 1.18)
    for g in range(5):
        yv = max_y * (g / 4.0)
        y = pad_t + ph * (1.0 - g / 4.0)
        lines.append(f'<line x1="{pad_l}" x2="{pad_l + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#1f2e45"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="#9cb1c9" font-family="monospace" font-size="10" text-anchor="end">{yv:.3f}</text>')
    slot_w = pw / len(bars)
    bw = slot_w * 0.32
    for i, (lbl, bef, aft) in enumerate(bars):
        cx = pad_l + i * slot_w + slot_w * 0.5
        hb = ph * (bef / max_y)
        ha = ph * (aft / max_y)
        lines.append(f'<rect x="{cx - bw - 2:.1f}" y="{pad_t + ph - hb:.1f}" width="{bw:.1f}" height="{hb:.1f}" fill="#f87171" rx="2"/>')
        lines.append(f'<rect x="{cx + 2:.1f}" y="{pad_t + ph - ha:.1f}" width="{bw:.1f}" height="{ha:.1f}" fill="#5eead4" rx="2"/>')
        lines.append(f'<text x="{cx:.1f}" y="{pad_t + ph + 18}" fill="#cbd5e1" font-family="monospace" font-size="9.5" text-anchor="middle">{lbl}</text>')
    lines.append(f'<rect x="{W - 210}" y="14" width="10" height="10" fill="#f87171" rx="2"/><text x="{W - 194}" y="23" fill="#cbd5e1" font-family="monospace" font-size="10">Before</text>')
    lines.append(f'<rect x="{W - 130}" y="14" width="10" height="10" fill="#5eead4" rx="2"/><text x="{W - 114}" y="23" fill="#cbd5e1" font-family="monospace" font-size="10">After (val T)</text>')
    lines.append('</svg>')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _svg_model_tradeoff(model_id: str, scenarios_out: list[dict], out_path: Path):
    W, H = 780, 340
    pad_l, pad_r, pad_t, pad_b = 58, 195, 44, 52
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    sc = next(s for s in scenarios_out if s["spec"]["name"] == "loss_15pct_128kbps")
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<rect width="100%" height="100%" fill="#0b1320" rx="10"/>',
        f'<text x="{pad_l}" y="26" fill="#eaf1fa" font-family="system-ui,sans-serif" font-size="13.5" font-weight="700">{model_id} — Wire B vs Macro-F1 (15% loss @ 128 kbps, Untouched Test)</text>',
    ]
    xs = [m["wire_bytes_per_window"]["mean"] for m in sc["summary"].values()]
    ys = [m["end_to_end_macro_f1"]["mean"] for m in sc["summary"].values()]
    x_min, x_max = min(xs) - 5.0, max(xs) + 8.0
    y_min, y_max = max(0.0, min(ys) - 0.06), min(1.0, max(ys) + 0.04)
    for g in range(5):
        yv = y_min + (y_max - y_min) * (g / 4.0)
        y = pad_t + ph * (1.0 - g / 4.0)
        lines.append(f'<line x1="{pad_l}" x2="{pad_l + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke="#1f2e45"/>')
        lines.append(f'<text x="{pad_l - 8}" y="{y + 4:.1f}" fill="#9cb1c9" font-family="monospace" font-size="10" text-anchor="end">{yv:.2f}</text>')
    for g in range(5):
        xv = x_min + (x_max - x_min) * (g / 4.0)
        x = pad_l + pw * (g / 4.0)
        lines.append(f'<text x="{x:.1f}" y="{pad_t + ph + 20}" fill="#9cb1c9" font-family="monospace" font-size="10" text-anchor="middle">{xv:.0f}B</text>')
    colors = {
        "fixed_8b": "#94a3b8", "fixed_24b": "#60a5fa", "fixed_48b": "#3b82f6",
        "heuristic_v073": "#f59e0b", "confidence_threshold": "#a78bfa",
        "expected_utility_no_hyst": "#fb7185", "expected_utility": "#2dd4bf",
        "expected_utility_fallback": "#34d399", "oracle_upper_bound": "#facc15",
    }
    ly = pad_t + 14
    for pn, m in sc["summary"].items():
        xv, yv = m["wire_bytes_per_window"]["mean"], m["end_to_end_macro_f1"]["mean"]
        px = pad_l + pw * ((xv - x_min) / max(1e-6, x_max - x_min))
        py = pad_t + ph * (1.0 - (yv - y_min) / max(1e-6, y_max - y_min))
        col = colors.get(pn, "#e2e8f0")
        r = 6.5 if pn in ("expected_utility", "expected_utility_fallback", "oracle_upper_bound") else 4.5
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{col}" stroke="#0b1320" stroke-width="1.5"/>')
        lines.append(f'<rect x="{pad_l + pw + 12}" y="{ly - 8}" width="10" height="10" rx="2" fill="{col}"/>')
        lines.append(f'<text x="{pad_l + pw + 26}" y="{ly}" fill="#cbd5e1" font-family="monospace" font-size="9.2">{pn}</text>')
        ly += 22
    lines.append('</svg>')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description="Run AERION v0.8.2 adaptive policy evaluation.")
    p.add_argument("--uci-har", default="uci_har.zip")
    p.add_argument("--out-dir", default="evidence/v0.8.2")
    p.add_argument("--export-header", default="firmware/policy_v082_params.h")
    a = p.parse_args()

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    metrics = (
        "deadline_success_rate", "classification_coverage", "end_to_end_macro_f1",
        "network_only_macro_f1", "wire_bytes_per_window", "latency_p50_ms",
        "latency_p95_ms", "latency_p99_ms", "retransmission_overhead_ratio",
        "fallback_frequency", "switch_rate", "budget_violations",
    )

    full_report = {
        "schema_version": 1,
        "aerion_version": "0.8.2",
        "evidence_type": "discrete_event_simulation",
        "disclaimer": (
            "Validation-only calibration and policy selection (5 disjoint subjects, 1,775 windows). "
            "Final results measured on untouched UCI HAR test split (9 disjoint subjects, 2,947 windows) "
            "over matched RNG traces. oracle_upper_bound is a non-deployable theoretical upper bound. "
            "NOT physical ESP32 Wi-Fi performance."
        ),
        "seeds": SEEDS,
        "models": {},
    }
    cal_reports = {}
    csv_rows = []
    exported_hdr = False

    for mid in MODELS:
        loaded, val_pack, test_pack = _load_val_and_test(mid, a.uci_har)
        _, val_raw, val_y, val_subjs = val_pack
        _, test_raw, test_y, test_subjs = test_pack

        cal = fit_calibrator(val_raw, val_y, model_id=mid)
        val_cal = cal.calibrate_probs(val_raw)
        test_cal = cal.calibrate_probs(test_raw)

        test_before = {str(d): calibration_metrics(pr, test_y) for d, pr in zip(DIMS, test_raw)}
        test_after = {str(d): calibration_metrics(pr, test_y) for d, pr in zip(DIMS, test_cal)}
        cal_reports[mid] = {
            "temperatures": list(cal.temperatures),
            "val_subjects": val_subjs,
            "test_subjects": test_subjs,
            "val_before": cal.val_metrics_before,
            "val_after": cal.val_metrics_after,
            "test_before": test_before,
            "test_after": test_after,
            "gain_8_to_24": list(cal.gain_8_to_24),
            "gain_8_to_48": list(cal.gain_8_to_48),
            "gain_24_to_48": list(cal.gain_24_to_48),
        }

        best_ct, best_cfg = tune_on_validation(val_raw, val_cal, val_y, cal)
        if not exported_hdr and mid == "orient_robust_uci_clean":
            export_policy_header(cal, best_cfg, a.export_header)
            save_calibration_json(cal, best_cfg, out / "policy_calibration.json")
            exported_hdr = True

        scenarios_out = []
        sample_explanations = []
        total_budget_violations = 0

        for sc in EVAL_SCENARIOS:
            agg = {}
            per_seed_by_pol = {}
            for pn in POLICIES:
                ps_list = []
                for s in SEEDS:
                    cap = 3 if (sc.name == "loss_15pct_128kbps" and s == SEEDS[0] and pn == "expected_utility") else 0
                    res, samp = simulate_policy_seed(
                        pn, sc, test_raw, test_cal, test_y, s,
                        calibrator=cal, eu_cfg=best_cfg, conf_thr=best_ct, capture_samples=cap,
                    )
                    ps_list.append(res)
                    total_budget_violations += res["budget_violations"]
                    if samp:
                        sample_explanations.extend(samp)
                per_seed_by_pol[pn] = ps_list
                agg[pn] = {mk: summarize_values([r[mk] for r in ps_list]) for mk in metrics}
                csv_rows.append({
                    "model_id": mid,
                    "scenario": sc.name,
                    "policy": pn,
                    "is_oracle": pn == "oracle_upper_bound",
                    "ds_mean": agg[pn]["deadline_success_rate"]["mean"],
                    "cov_mean": agg[pn]["classification_coverage"]["mean"],
                    "f1_mean": agg[pn]["end_to_end_macro_f1"]["mean"],
                    "f1_ci95_low": agg[pn]["end_to_end_macro_f1"]["ci95_low"],
                    "f1_ci95_high": agg[pn]["end_to_end_macro_f1"]["ci95_high"],
                    "wire_bytes_mean": agg[pn]["wire_bytes_per_window"]["mean"],
                    "lat_p50_ms": agg[pn]["latency_p50_ms"]["mean"],
                    "lat_p95_ms": agg[pn]["latency_p95_ms"]["mean"],
                    "lat_p99_ms": agg[pn]["latency_p99_ms"]["mean"],
                    "retx_ratio_mean": agg[pn]["retransmission_overhead_ratio"]["mean"],
                    "fallback_freq_mean": agg[pn]["fallback_frequency"]["mean"],
                    "switch_rate_mean": agg[pn]["switch_rate"]["mean"],
                    "budget_violations": int(sum(r["budget_violations"] for r in ps_list)),
                })

            paired = {}
            for ref in ("heuristic_v073", "confidence_threshold", "fixed_8b", "fixed_48b"):
                paired[f"expected_utility_vs_{ref}"] = {
                    "end_to_end_macro_f1": paired_summary(
                        [r["end_to_end_macro_f1"] for r in per_seed_by_pol["expected_utility"]],
                        [r["end_to_end_macro_f1"] for r in per_seed_by_pol[ref]],
                    ),
                    "wire_bytes_per_window": paired_summary(
                        [r["wire_bytes_per_window"] for r in per_seed_by_pol["expected_utility"]],
                        [r["wire_bytes_per_window"] for r in per_seed_by_pol[ref]],
                    ),
                    "deadline_success_rate": paired_summary(
                        [r["deadline_success_rate"] for r in per_seed_by_pol["expected_utility"]],
                        [r["deadline_success_rate"] for r in per_seed_by_pol[ref]],
                    ),
                }
            scenarios_out.append({
                "spec": asdict(sc),
                "summary": agg,
                "paired_comparisons": paired,
            })

        full_report["models"][mid] = {
            "val_n": int(len(val_y)),
            "test_n": int(len(test_y)),
            "val_tuned_conf_threshold": list(best_ct),
            "val_tuned_eu_config": asdict(best_cfg),
            "total_budget_violations": int(total_budget_violations),
            "calibration": cal_reports[mid],
            "sample_explanations": sample_explanations,
            "scenarios": scenarios_out,
        }
        svg_name = "tradeoff_orient_robust.svg" if mid == "orient_robust_uci_clean" else "tradeoff_hybrid_uci_aug.svg"
        _svg_model_tradeoff(mid, scenarios_out, out / svg_name)
        print(f"Finished {mid}: budget_violations={total_budget_violations} conf_thr={best_ct} eu_cfg=({best_cfg.lambda_bw},{best_cfg.lambda_lat},{best_cfg.hysteresis_margin})")

    _svg_calibration(cal_reports, out / "calibration_reliability.svg")
    (out / "v082_results.json").write_text(json.dumps(full_report, indent=2) + "\n", encoding="utf-8")
    with (out / "v082_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    print(f"Wrote {out} ({len(csv_rows)} rows)")


if __name__ == "__main__":
    main()
