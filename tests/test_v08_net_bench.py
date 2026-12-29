import json
from pathlib import Path
import tempfile
import unittest
import zlib
import numpy as np
from aerion.net_bench_v08 import (
    STRATEGIES,
    ScenarioSpec,
    compute_pareto_frontier,
    generate_charts,
    paired_summary,
    run_manifest,
    simulate_one_seed,
    summarize_values,
    write_csv,
)
from aerion.registry import load_model


class NetBenchV08Tests(unittest.TestCase):
    def test_zlib_lossless_roundtrip(self):
        rng = np.random.default_rng(7)
        w = rng.normal(size=(6, 128)).astype(np.float32)
        raw = w.tobytes()
        comp = zlib.compress(raw, level=6)
        self.assertEqual(zlib.decompress(comp), raw)

    def test_all_8_strategies_and_determinism(self):
        loaded = load_model("orient_robust_uci_clean")
        with np.load(loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as z:
            q, y = z["q"][:120], z["y"][:120]
        probs = (
            loaded.model.predict_latent(q[:, :8]),
            loaded.model.predict_latent(q[:, :24]),
            loaded.model.predict_latent(q[:, :48]),
        )
        comp = np.full(len(y), 2100, dtype=np.int64)
        sc = ScenarioSpec(
            name="chaos", group="impairments", bitrate_bps=128000, one_way_ms=20,
            jitter_ms=5, loss_prob=0.15, ack_loss_prob=0.10, dup_prob=0.10,
            corrupt_prob=0.05, reorder_prob=0.10, reorder_extra_ms=25, deadline_ms=150,
        )
        r1 = simulate_one_seed(sc, probs, y, comp, seed=2026)
        r2 = simulate_one_seed(sc, probs, y, comp, seed=2026)
        self.assertEqual(set(r1.keys()), set(STRATEGIES))
        for st in STRATEGIES:
            self.assertEqual(r1[st]["end_to_end_macro_f1"], r2[st]["end_to_end_macro_f1"])
            self.assertEqual(r1[st]["deadline_success_rate"], r2[st]["deadline_success_rate"])
            self.assertGreaterEqual(r1[st]["classification_coverage"], r1[st]["deadline_success_rate"])

        # Fallback strictly raises coverage above network-only delivery without inflating network metric.
        self.assertAlmostEqual(r1["adaptive_retry_fallback"]["classification_coverage"], 1.0, places=6)
        self.assertEqual(
            r1["adaptive_retry_fallback"]["deadline_success_rate"],
            r1["adaptive_retry"]["deadline_success_rate"],
        )
        self.assertGreater(r1["adaptive_retry_fallback"]["fallback_frequency"], 0.0)

    def test_ci_paired_and_pareto_math(self):
        s = summarize_values([0.80, 0.82, 0.81, 0.79, 0.83])
        self.assertLess(s["ci95_low"], s["mean"])
        self.assertGreater(s["ci95_high"], s["mean"])
        p = paired_summary([0.90, 0.91, 0.89], [0.80, 0.81, 0.82])
        self.assertEqual(p["wins_a"], 3)
        self.assertEqual(p["wins_b"], 0)
        self.assertGreater(p["ci95_low"], 0.0)

        fake = {
            "a": {"wire_bytes_per_window": {"mean": 70.0}, "end_to_end_macro_f1": {"mean": 0.90}},
            "b": {"wire_bytes_per_window": {"mean": 100.0}, "end_to_end_macro_f1": {"mean": 0.85}},  # dominated by a
            "c": {"wire_bytes_per_window": {"mean": 120.0}, "end_to_end_macro_f1": {"mean": 0.92}},
        }
        self.assertEqual(compute_pareto_frontier(fake, "wire_bytes_per_window", "end_to_end_macro_f1"), ["a", "c"])

    def test_manifest_runner_csv_and_svg(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            man_path = t / "m.json"
            man_path.write_text(json.dumps({
                "name": "tiny_test",
                "model_id": "orient_robust_uci_clean",
                "seeds": [2026, 2027],
                "max_windows": 60,
                "scenarios": [
                    {"name": "bw_8kbps", "group": "bandwidth", "bitrate_bps": 8000, "deadline_ms": 150},
                    {"name": "loss_15pct_128kbps", "group": "loss", "bitrate_bps": 128000, "loss_prob": 0.15, "deadline_ms": 150},
                    {"name": "deadline_100ms", "group": "deadline", "bitrate_bps": 128000, "loss_prob": 0.10, "deadline_ms": 100},
                ],
            }), encoding="utf-8")
            rep = run_manifest(man_path)
            self.assertEqual(rep["evidence_type"], "discrete_event_simulation")
            csv_p = t / "out.csv"
            write_csv(rep, csv_p)
            self.assertEqual(len(csv_p.read_text(encoding="utf-8").splitlines()), 1 + 3 * len(STRATEGIES))
            generate_charts(rep, t)
            for svg in ("bandwidth_sweep.svg", "loss_sweep.svg", "deadline_sweep.svg", "pareto_frontier.svg"):
                self.assertTrue((t / svg).exists())


if __name__ == "__main__":
    unittest.main()
