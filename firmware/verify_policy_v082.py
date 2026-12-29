"""Host GCC parity check between aerion/policy_v082.py and firmware/policy_v082.h."""
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from aerion.policy_v082 import (
    CalibratorParams,
    ExpectedUtilityPolicy,
    LinkSnapshot,
    PolicyConfig,
)

REASON_MAP = {
    "ok_utility": 0,
    "fallback_no_budget": 1,
    "fallback_high_loss": 2,
    "fallback_consecutive_loss": 3,
    "conservative_uncertainty": 4,
    "hysteresis_hold": 5,
    "budget_capped": 6,
    "retry_positive_ev": 7,
    "retry_budget_insufficient": 8,
    "reconnect_probe": 9,
}

CPP_HARNESS = r"""
#include <stdio.h>
#include "policy_v082.h"

int main() {
    aerion::policy_v082::PolicyParams p = {
        0.55f, 0.75f, 0.90f,
        {0.08f, 0.04f, 0.01f, 0.00f},
        {0.12f, 0.06f, 0.02f, 0.00f},
        {0.04f, 0.02f, 0.01f, 0.00f},
        0.015f, 0.015f, 0.008f,
        1.5f, 2.5f, 2,
        0.008f, 2,
        0.72f, 4, 4, true, 8.0f
    };
    aerion::policy_v082::ExpectedUtilityExecutor ex(p);
    float c8, c24, budget, rtt, rttvar, jit, del, lm, ls, lu, bps;
    int n_obs, n_loss, consec, stale, unc, use_h;
    while (scanf("%f %f %f %f %f %f %f %f %f %f %f %d %d %d %d %d %d",
                 &c8, &c24, &budget, &rtt, &rttvar, &jit, &del, &lm, &ls, &lu, &bps,
                 &n_obs, &n_loss, &consec, &stale, &unc, &use_h) == 17) {
        aerion::policy_v082::LinkSnapshot s = {
            rtt, rttvar, jit, del, lm, ls, lu, bps, n_obs, n_loss, consec, stale, unc != 0
        };
        auto d = ex.decide(c8, c24, s, budget, use_h != 0);
        printf("%u %d %u %u %.5f %.5f %.5f\n",
               d.selected_bytes, d.use_fallback ? 1 : 0, d.max_retries,
               static_cast<unsigned>(d.reason_code),
               d.expected_utility[0], d.expected_utility[1], d.expected_utility[2]);
    }
    return 0;
}
"""


def run_parity() -> dict:
    gpp = shutil.which("g++")
    if not gpp:
        raise RuntimeError("g++ not found on PATH")
    cal = CalibratorParams(
        temperatures=(1.2, 1.3, 1.4),
        conf_edges=(0.55, 0.75, 0.90),
        gain_8_to_24=(0.08, 0.04, 0.01, 0.00),
        gain_8_to_48=(0.12, 0.06, 0.02, 0.00),
        gain_24_to_48=(0.04, 0.02, 0.01, 0.00),
        val_metrics_before={},
        val_metrics_after={},
        val_n=100,
        model_id="parity_fixture",
    )
    cfg = PolicyConfig()
    pol = ExpectedUtilityPolicy(cal, cfg)

    cases = [
        # c8, c24, budget, rtt, rttvar, jit, del, lm, ls, lu, bps, n_obs, n_loss, consec, stale, unc, use_h
        (0.50, 0.62, 150.0, 40.0, 5.0, 4.0, 20.0, 0.05, 0.03, 0.10, 128000.0, 20, 20, 0, 0, False, True),
        (0.95, 0.96, 150.0, 40.0, 5.0, 4.0, 20.0, 0.05, 0.03, 0.10, 128000.0, 20, 20, 0, 0, False, True),
        (0.50, 0.52, 150.0, 40.0, 5.0, 4.0, 20.0, 0.15, 0.04, 0.22, 128000.0, 20, 20, 0, 0, False, True),
        (0.50, 0.52, 150.0, 40.0, 5.0, 4.0, 20.0, 0.15, 0.04, 0.22, 128000.0, 20, 20, 0, 0, False, True),
        (0.50, 0.52, 150.0, 40.0, 5.0, 4.0, 20.0, 0.15, 0.04, 0.22, 128000.0, 20, 20, 0, 0, False, True),
        # Uncertain warmup (must cap 48B)
        (0.45, 0.50, 150.0, 40.0, 5.0, 4.0, 20.0, 0.10, 0.15, 0.35, 128000.0, 2, 2, 0, 0, True, True),
        # Tight budget -> fallback
        (0.60, 0.70, 18.0, 40.0, 5.0, 4.0, 20.0, 0.05, 0.03, 0.10, 16000.0, 20, 20, 0, 0, False, True),
        # Consecutive losses -> fallback
        (0.60, 0.70, 150.0, 40.0, 5.0, 4.0, 20.0, 0.30, 0.08, 0.45, 128000.0, 20, 20, 4, 4, True, True),
        # High loss UCB -> fallback
        (0.60, 0.70, 150.0, 40.0, 5.0, 4.0, 20.0, 0.65, 0.08, 0.78, 128000.0, 20, 20, 1, 1, False, True),
        # Tight deadline -> retry budget insufficient
        (0.55, 0.60, 42.0, 34.0, 3.0, 3.0, 17.0, 0.10, 0.03, 0.15, 128000.0, 20, 20, 0, 0, False, False),
        # Generous deadline -> 2 retries allowed
        (0.50, 0.55, 300.0, 40.0, 5.0, 4.0, 20.0, 0.25, 0.05, 0.33, 128000.0, 20, 20, 0, 0, False, False),
    ]

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        src = tdp / "harness.cpp"
        exe = tdp / "harness"
        src.write_text(CPP_HARNESS, encoding="utf-8")
        fw_dir = Path(__file__).resolve().parent
        subprocess.run([gpp, "-std=c++17", "-O2", "-I", str(fw_dir), str(src), "-o", str(exe), "-lm"], check=True)
        stdin_lines = [
            f"{c[0]} {c[1]} {c[2]} {c[3]} {c[4]} {c[5]} {c[6]} {c[7]} {c[8]} {c[9]} {c[10]} "
            f"{c[11]} {c[12]} {c[13]} {c[14]} {1 if c[15] else 0} {1 if c[16] else 0}"
            for c in cases
        ]
        proc = subprocess.run([str(exe)], input="\n".join(stdin_lines) + "\n", text=True, capture_output=True, check=True)

    py_out = []
    for c in cases:
        snap = LinkSnapshot(
            rtt_ms=c[3], rttvar_ms=c[4], jitter_ms=c[5], delivery_one_way_ms=c[6],
            delivery_var_ms=c[5] ** 2, loss_mean=c[7], loss_std=c[8], loss_ucb=c[9],
            bitrate_bps=c[10], n_obs=c[11], n_loss_obs=c[12], consecutive_losses=c[13],
            stale_count=c[14], invalid_feedback_count=0, is_uncertain=c[15],
        )
        py_out.append(pol.decide(conf8=c[0], conf24=c[1], conf48=None, snap=snap, budget_ms=c[2], use_hysteresis=c[16]))

    cpp_lines = [ln.strip() for ln in proc.stdout.strip().splitlines() if ln.strip()]
    assert len(cpp_lines) == len(py_out), f"row count mismatch: {len(cpp_lines)} vs {len(py_out)}"
    max_u_err = 0.0
    mismatches = 0
    for i, (pd, cl) in enumerate(zip(py_out, cpp_lines)):
        parts = cl.split()
        cb, cfb, cr, crc = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        cu = [float(parts[4]), float(parts[5]), float(parts[6])]
        for d_idx, dim in enumerate((8, 24, 48)):
            max_u_err = max(max_u_err, abs(pd.expected_utility[dim] - cu[d_idx]))
        if (cb != pd.selected_bytes) or (bool(cfb) != pd.use_fallback) or (cr != pd.max_retries) or (crc != REASON_MAP[pd.reason_code]):
            mismatches += 1
            print(f"MISMATCH case {i}: py=({pd.selected_bytes},{pd.use_fallback},{pd.max_retries},{pd.reason_code}) cpp=({cb},{cfb},{cr},{crc})")
    result = {
        "cases": len(cases),
        "mismatches": mismatches,
        "max_utility_abs_error": max_u_err,
        "evidence_type": "host_cpp_parity",
    }
    print(json.dumps(result, indent=2))
    if mismatches != 0 or max_u_err > 1e-4:
        raise SystemExit(1)
    return result


if __name__ == "__main__":
    run_parity()
