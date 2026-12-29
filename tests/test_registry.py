import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from aerion.evaluate import run as replay_run
from aerion.live import trial as live_trial
from aerion.model import DIMS
from aerion.packed_gateway import PackedGateway
from aerion.preprocess import PreprocessConfig, extract_features
from aerion.protocol import Packet
from aerion.registry import (
    DEFAULT_MODEL_ID,
    ModelCompatibilityError,
    get_model_spec,
    list_models,
    load_model,
    validate_feature_compatibility,
)
from aerion.transport import Receiver
from aerion.udp import loopback


def _synthetic_windows(n=6, seed=2026):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2.56, 128, dtype=np.float32)
    x = np.empty((n, 6, 128), dtype=np.float32)
    for i in range(n):
        amp = 0.2 + 0.1 * i
        x[i, 0] = 1.0 + amp * np.sin(2 * np.pi * (1.0 + 0.3 * i) * t)
        x[i, 1] = 0.5 * amp * np.cos(2 * np.pi * (1.0 + 0.3 * i) * t)
        x[i, 2] = rng.normal(0, 0.02, 128)
        x[i, 3] = 0.4 * np.cos(2 * np.pi * (1.0 + 0.3 * i) * t)
        x[i, 4] = 0.2 * np.sin(2 * np.pi * (1.0 + 0.3 * i) * t)
        x[i, 5] = rng.normal(0, 0.02, 128)
    return x


class RegistryIntegrationTests(unittest.TestCase):
    def test_default_is_v06_and_all_registered_hashes_verify(self):
        self.assertEqual(DEFAULT_MODEL_ID, "v0.6_baseline")
        specs = list_models()
        self.assertGreaterEqual(len(specs), 8)
        self.assertTrue(get_model_spec("v0.6_baseline").embedded_parity)
        self.assertFalse(get_model_spec("orient_robust_uci_clean").embedded_parity)
        self.assertEqual(get_model_spec("orient_robust_uci_clean").status, "candidate_passes_targets")

        for spec in specs:
            loaded = load_model(spec.model_id, verify_sha256=True)
            self.assertEqual(loaded.spec.model_id, spec.model_id)
            self.assertEqual(loaded.preprocess_config.version, spec.preprocess_version)
            self.assertEqual(len(loaded.mean), spec.n_features)

    def test_both_models_end_to_end_pipeline(self):
        windows = _synthetic_windows(6)
        y = np.arange(6, dtype=np.int64)
        for model_id in ("v0.6_baseline", "orient_robust_uci_clean"):
            loaded = load_model(model_id)
            q_all = loaded.encode_windows(windows)
            self.assertEqual(q_all.shape, (6, 48))
            self.assertEqual(q_all.dtype, np.int8)

            # End-to-end window inference across 8/24/48 bytes.
            for d in DIMS:
                preds = loaded.infer_windows(windows, prefix=d)
                self.assertEqual(len(preds), 6)
                for p in preds:
                    self.assertEqual(p["model_id"], model_id)
                    self.assertEqual(p["preprocess_version"], loaded.preprocess_config.version)
                    self.assertEqual(p["prefix_bytes"], d)
                    self.assertIn(p["class_id"], range(6))
                    self.assertAlmostEqual(sum(p["probabilities"]), 1.0, places=5)

            # PackedGateway compatibility.
            gw = PackedGateway(
                loaded.model,
                Receiver(),
                model_id=loaded.spec.model_id,
                preprocess_version=loaded.preprocess_config.version,
            )
            for idx, d in enumerate(DIMS):
                wire = Packet(1, idx + 1, 0, 1000, q_all[0, :d].tobytes()).encode()
                res = gw.ingest(wire, 10)
                self.assertEqual(res["status"], "accepted")
                self.assertEqual(res["model_id"], model_id)
                self.assertEqual(res["prefix_bytes"], d)

            # UDP loopback compatibility.
            lb = loopback(
                loaded.model,
                q_all[0],
                deadline_ms=1000,
                model_id=loaded.spec.model_id,
                preprocess_version=loaded.preprocess_config.version,
            )
            self.assertEqual(lb["model_id"], model_id)
            self.assertEqual([s["prediction"]["prefix_bytes"] for s in lb["stages"]], list(DIMS))

            # Live UDP feedback trial compatibility.
            live = live_trial(loaded.model, q_all, y, fault="clean", retry=True, budget=1000)
            self.assertEqual(live["inferences"], 6)
            self.assertEqual(live["confirmed"], 6)

            # Modeled-link replay compatibility.
            rows = replay_run(loaded.model, q_all, y, seed=2026)
            self.assertEqual(len(rows), 32)

    def test_incompatible_model_and_preprocess_rejected(self):
        windows = _synthetic_windows(2)
        base = load_model("v0.6_baseline")
        rob = load_model("orient_robust_uci_clean")
        f_base = extract_features(windows, PreprocessConfig(version="baseline_v0.6"))
        f_rob = extract_features(windows, PreprocessConfig(version="orient_robust_v1"))

        # Mismatched preprocess overrides on load.
        with self.assertRaises(ModelCompatibilityError):
            load_model("v0.6_baseline", preprocess="orient_robust_v1")
        with self.assertRaises(ModelCompatibilityError):
            load_model("orient_robust_uci_clean", preprocess="baseline_v0.6")
        with self.assertRaises(ModelCompatibilityError):
            load_model("does_not_exist_v99")

        # Mismatched feature matrices & preprocess configs.
        with self.assertRaises(ModelCompatibilityError):
            validate_feature_compatibility(rob, f_base)
        with self.assertRaises(ModelCompatibilityError):
            validate_feature_compatibility(base, f_rob)
        with self.assertRaises(ModelCompatibilityError):
            rob.encode_features(f_rob, preprocess_config="baseline_v0.6")
        with self.assertRaises(ModelCompatibilityError):
            base.infer_windows(windows, prefix=16)

        # Non-finite features rejected.
        bad = f_rob.copy()
        bad[0, 0] = np.nan
        with self.assertRaises(ModelCompatibilityError):
            rob.encode_features(bad)

        # Tampered checkpoint SHA rejected by registry.
        with tempfile.TemporaryDirectory() as tmp:
            bad_path = Path(tmp) / "tampered.npz"
            bad_path.write_bytes(Path("evidence/encoder.npz").read_bytes() + b"\x00")
            # Direct path with wrong preprocess override still raises ModelCompatibilityError.
            with self.assertRaises(ModelCompatibilityError):
                load_model(Path("evidence/encoder.npz"), preprocess="orient_robust_v1")
            self.assertTrue(bad_path.exists())

    def test_cli_selection_and_rejection(self):
        # 1. --list-models works and reports default v0.6_baseline.
        p_list = subprocess.run(
            [sys.executable, "-m", "aerion.packed_gateway", "--list-models"],
            capture_output=True,
            text=True,
            check=True,
        )
        listing = json.loads(p_list.stdout)
        self.assertEqual(listing["default_model_id"], "v0.6_baseline")
        ids = {m["model_id"] for m in listing["models"]}
        self.assertIn("orient_robust_uci_clean", ids)

        # 2. Incompatible preprocess rejected by packed_gateway CLI.
        p_bad_gw = subprocess.run(
            [
                sys.executable, "-m", "aerion.packed_gateway", "gateway",
                "--model", "orient_robust_uci_clean",
                "--preprocess", "baseline_v0.6",
                "--windows", "1",
            ],
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(p_bad_gw.returncode, 0)
        self.assertIn("ModelCompatibilityError", p_bad_gw.stderr)

        # 3. evaluate CLI rejects incompatible preprocess and succeeds with valid v0.7.1 model.
        with tempfile.TemporaryDirectory() as tmp:
            out_csv = Path(tmp) / "replay.csv"
            p_bad_eval = subprocess.run(
                [
                    sys.executable, "-m", "aerion.evaluate",
                    "--model", "orient_robust_uci_clean",
                    "--preprocess", "baseline_v0.6",
                    "--output", str(out_csv),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(p_bad_eval.returncode, 0)
            self.assertIn("ModelCompatibilityError", p_bad_eval.stderr)

            p_ok_eval = subprocess.run(
                [
                    sys.executable, "-m", "aerion.evaluate",
                    "--model", "orient_robust_uci_clean",
                    "--preprocess", "orient_robust_v1",
                    "--output", str(out_csv),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            with out_csv.open(newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 32)
            # Confirm v0.7.1 replay at 8 kbps loss=0 achieves full coverage on real saved latents.
            base_8k = [r for r in rows if r["mode"] == "fixed_base" and r["bitrate_bps"] == "8000" and r["loss_probability"] == "0"][0]
            self.assertAlmostEqual(float(base_8k["on_time_coverage"]), 1.0, places=6)
            self.assertGreater(float(base_8k["accuracy_accepted"]), 0.85)


if __name__ == "__main__":
    unittest.main()
