import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from aerion.augment import (
    AugmentConfig,
    augment_windows,
    random_so3_matrices,
    resample_rate_jitter,
    rotate_windows,
)
from aerion.benchmark_v07 import (
    benchmark_models,
    check_promotion_targets,
    load_verified_manifest,
    select_manifest_test_windows,
)
from aerion.data import features as baseline_features
from aerion.hhar import (
    G_TO_MPS2,
    LABELS as HHAR_LABELS,
    build_hhar_dataset,
    windows_with_meta,
)
from aerion.model import DIMS, Encoder
from aerion.packed_gateway import PackedGateway
from aerion.preprocess import (
    BASELINE_N_FEATURES,
    HYBRID_N_FEATURES,
    ORIENT_ROBUST_N_FEATURES,
    PreprocessConfig,
    apply_normalizer,
    extract_features,
    fit_normalizer,
    orient_robust_features,
)
from aerion.protocol import Packet
from aerion.splits import (
    combine_bundles,
    save_manifest,
    split_hhar_devices,
    split_hhar_subjects,
    split_ucihar_bundle,
    verify_split_no_leakage,
)
from aerion.train_v07 import train_experiment
from aerion.transport import Receiver
from aerion.udp import loopback


def _synthetic_inertial_windows(n=16, seed=7):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2.56, 128, dtype=np.float32)
    x = np.empty((n, 6, 128), dtype=np.float32)
    for i in range(n):
        freq = 1.0 + 0.4 * (i % 5)
        phase = rng.uniform(0, 2 * np.pi)
        # Gravity vector tilted randomly + dynamic acceleration.
        g_dir = rng.normal(size=3)
        g_dir /= np.linalg.norm(g_dir)
        dyn_acc = 0.25 * np.sin(2 * np.pi * freq * t + phase)
        x[i, 0:3] = g_dir[:, None] + rng.normal(size=(3, 1)).astype(np.float32) * dyn_acc[None, :]
        x[i, 3:6] = 0.6 * np.cos(2 * np.pi * freq * t + phase)[None, :] * rng.normal(size=(3, 1)).astype(np.float32)
    return x


def _synthetic_hhar_dataset(subjects=("a", "b", "c", "d", "e"), devices=("nexus4_1", "s3_1", "lgwatch_1")):
    rng = np.random.default_rng(123)
    records = []
    activities = list(HHAR_LABELS.keys())
    ts_base = 1_000_000_000_000
    offset = 0
    for s_idx, subj in enumerate(subjects):
        for d_idx, dev in enumerate(devices):
            kind = "Watch" if "watch" in dev else "Phones"
            for a_idx, act in enumerate(activities):
                n_samples = 140
                ts = ts_base + offset + np.arange(n_samples, dtype=np.float64) * 2e7
                offset += 5_000_000_000
                t = np.linspace(0, 2.8, n_samples)
                amp = 0.1 + 0.5 * a_idx
                freq = 0.5 + 0.6 * a_idx
                acc_mps2 = np.column_stack([
                    ts,
                    np.full(n_samples, 0.0) + amp * np.sin(2 * np.pi * freq * t) * G_TO_MPS2,
                    np.full(n_samples, G_TO_MPS2) + 0.2 * amp * np.cos(2 * np.pi * freq * t) * G_TO_MPS2,
                    rng.normal(0, 0.05, n_samples) * G_TO_MPS2,
                ])
                gyro = np.column_stack([
                    ts,
                    amp * np.cos(2 * np.pi * freq * t),
                    0.3 * amp * np.sin(2 * np.pi * freq * t),
                    rng.normal(0, 0.02, n_samples) + 0.05 * s_idx + 0.02 * d_idx,
                ])
                records.append((kind, subj, dev, act, acc_mps2, gyro))
    return build_hhar_dataset(records, sha256="synthetic_hhar_sha256")


def _synthetic_ucihar_pair(seed=42):
    rng = np.random.default_rng(seed)

    def make_group(subjects):
        xs, ys, ss = [], [], []
        t = np.linspace(0, 2.56, 128, dtype=np.float32)
        for s in subjects:
            for c in range(6):
                for rep in range(2):
                    amp = 0.05 + 0.2 * c
                    freq = 0.5 + 0.5 * c
                    w = np.zeros((6, 128), dtype=np.float32)
                    w[0] = 1.0 + amp * np.sin(2 * np.pi * freq * t)
                    w[1] = 0.5 * amp * np.cos(2 * np.pi * freq * t)
                    w[2] = rng.normal(0, 0.02, 128)
                    w[3] = amp * np.cos(2 * np.pi * freq * t)
                    w[4] = 0.3 * amp * np.sin(2 * np.pi * freq * t)
                    w[5] = rng.normal(0, 0.02, 128)
                    xs.append(w)
                    ys.append(c)
                    ss.append(s)
        return np.stack(xs), np.asarray(ys, np.int64), np.asarray(ss, np.int64)

    train = make_group(list(range(1, 9)))
    test = make_group(list(range(9, 12)))
    return train, test


class PreprocessV07Tests(unittest.TestCase):
    def test_baseline_preserved_exactly(self):
        x = _synthetic_inertial_windows(8)
        cfg = PreprocessConfig(version="baseline_v0.6")
        self.assertEqual(cfg.n_features, BASELINE_N_FEATURES)
        self.assertIsNone(cfg.invariant_slice)
        np.testing.assert_array_equal(extract_features(x, cfg), baseline_features(x))

    def test_config_roundtrip_and_versioning(self):
        cfg = PreprocessConfig(version="orient_robust_v1")
        rebuilt = PreprocessConfig.from_dict(cfg.to_dict())
        self.assertEqual(cfg, rebuilt)
        self.assertEqual(cfg.fingerprint(), rebuilt.fingerprint())
        self.assertNotEqual(cfg.fingerprint(), PreprocessConfig(version="baseline_v0.6").fingerprint())
        self.assertEqual(PreprocessConfig.from_dict({}).version, "baseline_v0.6")
        with self.assertRaises(ValueError):
            PreprocessConfig(version="nonexistent_v99")

    def test_so3_rotation_invariance_orient_robust(self):
        rng = np.random.default_rng(2026)
        x = _synthetic_inertial_windows(12, seed=11)
        cfg = PreprocessConfig(version="orient_robust_v1")
        ref = extract_features(x, cfg)
        self.assertEqual(ref.shape, (12, ORIENT_ROBUST_N_FEATURES))
        self.assertTrue(np.isfinite(ref).all())

        for trial in range(5):
            rot = random_so3_matrices(len(x), rng)
            # Confirm proper SO(3): R^T R = I and det(R) = +1.
            eye = np.einsum("nji,njk->nik", rot, rot)
            np.testing.assert_allclose(eye, np.broadcast_to(np.eye(3), eye.shape), atol=1e-12)
            np.testing.assert_allclose(np.linalg.det(rot), 1.0, atol=1e-12)
            xr = rotate_windows(x, rot)
            got = extract_features(xr, cfg)
            self.assertTrue(np.isfinite(got).all())
            np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-4, err_msg=f"trial {trial}")

    def test_hybrid_invariant_slice_and_raw_sensitivity(self):
        rng = np.random.default_rng(99)
        x = _synthetic_inertial_windows(6, seed=3)
        cfg = PreprocessConfig(version="hybrid_v1")
        self.assertEqual(cfg.n_features, HYBRID_N_FEATURES)
        lo, hi = cfg.invariant_slice
        self.assertEqual((lo, hi), (BASELINE_N_FEATURES, HYBRID_N_FEATURES))
        ref = extract_features(x, cfg)
        xr = rotate_windows(x, random_so3_matrices(len(x), rng))
        got = extract_features(xr, cfg)
        np.testing.assert_allclose(got[:, lo:hi], ref[:, lo:hi], rtol=1e-4, atol=1e-4)
        self.assertGreater(np.abs(got[:, :lo] - ref[:, :lo]).max(), 0.1)

    def test_units_and_gravity_axis_projection(self):
        # Pure 1g static gravity tilted 45 degrees in xy + 2 rad/s gyro around z.
        x = np.zeros((1, 6, 128), dtype=np.float32)
        val = np.float32(1.0 / np.sqrt(2.0))
        x[0, 0, :] = val
        x[0, 1, :] = val
        x[0, 5, :] = 2.0
        f = orient_robust_features(x)
        # Channel order: 0=acc_mag, 1=gyro_mag, 2=acc_vert, 3=acc_horiz, 4=acc_dyn_mag, 5=gyro_vert, 6=gyro_horiz.
        # Each channel block has 16 bin means + 16 bin stds + (mean, std, min, max, rms_diff) + 6 FFT bands = 43.
        self.assertAlmostEqual(float(f[0, 0 * 43 + 32]), 1.0, places=5)  # mean acc_mag == 1g
        self.assertAlmostEqual(float(f[0, 1 * 43 + 32]), 2.0, places=5)  # mean gyro_mag == 2 rad/s
        self.assertAlmostEqual(float(f[0, 2 * 43 + 32]), 1.0, places=5)  # mean acc_vert == 1g
        self.assertAlmostEqual(float(f[0, 3 * 43 + 32]), 0.0, places=5)  # mean acc_horiz == 0
        self.assertAlmostEqual(float(f[0, 4 * 43 + 32]), 0.0, places=5)  # mean acc_dyn_mag == 0
        self.assertAlmostEqual(float(f[0, 5 * 43 + 32]), 0.0, places=5)  # mean gyro_vert == 0
        self.assertAlmostEqual(float(f[0, 6 * 43 + 32]), 2.0, places=5)  # mean gyro_horiz == 2 rad/s
        self.assertAlmostEqual(float(f[0, 7 * 43]), 1.0, places=5)       # grav_norm == 1g

    def test_zero_and_constant_windows_no_nan_inf(self):
        zeros = np.zeros((3, 6, 128), dtype=np.float32)
        const = np.full((2, 6, 128), 1e-8, dtype=np.float32)
        for ver in ("baseline_v0.6", "orient_robust_v1", "hybrid_v1"):
            cfg = PreprocessConfig(version=ver)
            for arr in (zeros, const):
                f = extract_features(arr, cfg)
                self.assertTrue(np.isfinite(f).all(), f"non-finite for {ver}")


class AugmentV07Tests(unittest.TestCase):
    def test_deterministic_with_fixed_seed_and_varies_across_seeds(self):
        x = _synthetic_inertial_windows(10, seed=5)
        cfg = AugmentConfig(
            enabled=True,
            rotation_prob=1.0,
            acc_noise_std=0.03,
            gyro_noise_std=0.05,
            rate_jitter=0.1,
            scale_jitter=0.05,
            gyro_bias_std=0.02,
        )
        a = augment_windows(x, cfg, seed=2026, split_name="train")
        b = augment_windows(x, cfg, seed=2026, split_name="train")
        c = augment_windows(x, cfg, seed=2027, split_name="train")
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.allclose(a, c))
        self.assertTrue(np.isfinite(a).all())
        self.assertEqual(a.dtype, np.float32)

    def test_training_only_guard(self):
        x = _synthetic_inertial_windows(2)
        cfg = AugmentConfig(enabled=True, rotation_prob=1.0)
        for bad_split in ("validation", "test", "eval"):
            with self.assertRaises(ValueError):
                augment_windows(x, cfg, seed=1, split_name=bad_split)

    def test_rate_jitter_identity_and_bounds(self):
        x = _synthetic_inertial_windows(4)
        np.testing.assert_array_equal(resample_rate_jitter(x, np.ones(4)), x)
        warped = resample_rate_jitter(x, np.array([0.85, 0.95, 1.05, 1.15]))
        self.assertEqual(warped.shape, x.shape)
        self.assertTrue(np.isfinite(warped).all())


class ProvenanceAndSplitsV07Tests(unittest.TestCase):
    def test_hhar_windows_with_meta_and_dataset_provenance(self):
        ts = np.arange(300, dtype=np.float64) * 2e7
        acc = np.column_stack([ts, np.full((300, 3), G_TO_MPS2)])
        gyro = np.column_stack([ts, np.full((300, 3), 0.5)])
        chunks = list(windows_with_meta(acc, gyro))
        self.assertEqual(len(chunks), 1)
        data, metas = chunks[0]
        self.assertEqual(data.shape, (2, 6, 128))
        np.testing.assert_allclose(data[:, :3], 1.0, atol=1e-6)
        np.testing.assert_allclose(data[:, 3:], 0.5, atol=1e-6)
        self.assertEqual(len(metas), 2)
        self.assertEqual(metas[0]["start_time_ns"], 0)
        self.assertEqual(metas[0]["end_time_ns"], int(127 * 2e7))
        self.assertEqual(metas[1]["start_time_ns"], int(128 * 2e7))

        ds = build_hhar_dataset([("Phones", "u1", "nexus4_1", "walk", acc, gyro)], sha256="abc123")
        self.assertEqual(len(ds), 2)
        self.assertEqual(ds.subjects.tolist(), ["u1", "u1"])
        self.assertEqual(ds.devices.tolist(), ["nexus4_1", "nexus4_1"])
        self.assertEqual(ds.device_kinds.tolist(), ["Phones", "Phones"])
        self.assertEqual(ds.activities.tolist(), ["walk", "walk"])
        self.assertEqual(ds.provenance[0]["dataset_sha256"], "abc123")

    def test_subject_disjoint_and_combined_splits(self):
        hhar_ds = _synthetic_hhar_dataset()
        hhar_bundle = split_hhar_subjects(hhar_ds, seed=2026, n_val=1, n_test=1, require_all_classes=True)
        self.assertTrue(hhar_bundle.manifest["leakage_check"]["passed"])
        tr_s = set(hhar_bundle.partitions["train"]["subjects"].tolist())
        va_s = set(hhar_bundle.partitions["validation"]["subjects"].tolist())
        te_s = set(hhar_bundle.partitions["test"]["subjects"].tolist())
        self.assertFalse(tr_s & va_s)
        self.assertFalse(tr_s & te_s)
        self.assertFalse(va_s & te_s)

        uci_tr, uci_te = _synthetic_ucihar_pair()
        uci_bundle = split_ucihar_bundle(uci_tr, uci_te, digest="uci_sha", seed=2026, n_val=2)
        combined = combine_bundles(uci_bundle, hhar_bundle)
        self.assertTrue(combined.manifest["trains_on_hhar"])
        self.assertTrue(combined.manifest["leakage_check"]["passed"])
        with tempfile.TemporaryDirectory() as tmp:
            p = save_manifest(combined.manifest, Path(tmp) / "manifest.json")
            loaded = json.loads(p.read_text(encoding="utf-8"))
            self.assertEqual(loaded["manifest_sha256"], combined.manifest["manifest_sha256"])

    def test_device_holdout_disjointness_and_leak_detection(self):
        hhar_ds = _synthetic_hhar_dataset()
        bundle = split_hhar_devices(
            hhar_ds,
            holdout_devices=["lgwatch_1"],
            seed=2026,
            n_val_subjects=1,
            disjoint_subjects=True,
        )
        self.assertNotIn("lgwatch_1", set(bundle.partitions["train"]["devices"].tolist()))
        self.assertNotIn("lgwatch_1", set(bundle.partitions["validation"]["devices"].tolist()))
        self.assertEqual(set(bundle.partitions["test"]["devices"].tolist()), {"lgwatch_1"})

        # Inject a device leak into train and ensure verifier catches it.
        bad = {k: dict(v) for k, v in bundle.partitions.items()}
        bad["train"]["devices"] = bad["train"]["devices"].copy()
        bad["train"]["devices"][0] = "lgwatch_1"
        with self.assertRaises(ValueError):
            verify_split_no_leakage(bad, holdout_devices=["lgwatch_1"], require_disjoint_subjects=True)

        # Inject a subject leak and ensure verifier catches it.
        bad_s = {k: dict(v) for k, v in bundle.partitions.items()}
        bad_s["validation"]["subjects"] = bad_s["validation"]["subjects"].copy()
        bad_s["validation"]["subjects"][0] = bad_s["train"]["subjects"][0]
        with self.assertRaises(ValueError):
            verify_split_no_leakage(bad_s, holdout_devices=["lgwatch_1"], require_disjoint_subjects=True)

    def test_normalizer_training_only_guard(self):
        f = np.ones((4, 10), dtype=np.float32)
        with self.assertRaises(ValueError):
            fit_normalizer(f, split_name="validation")
        with self.assertRaises(ValueError):
            fit_normalizer(f, split_name="test")
        mean, std = fit_normalizer(f, split_name="train")
        norm = apply_normalizer(f, mean, std)
        np.testing.assert_allclose(norm, 0.0)


class EndToEndV07Tests(unittest.TestCase):
    def test_v06_checkpoint_backward_compatibility(self):
        path = Path("evidence/encoder.npz")
        if not path.exists():
            self.skipTest("evidence/encoder.npz missing")
        model, mean, std, meta = Encoder.load_with_metadata(path)
        self.assertEqual(len(mean), BASELINE_N_FEATURES)
        self.assertEqual(len(std), BASELINE_N_FEATURES)
        self.assertEqual(meta, {})
        self.assertEqual(PreprocessConfig.from_dict(meta.get("preprocess_config")).version, "baseline_v0.6")
        self.assertEqual(model.p["w2"].shape[1], 48)

    def test_train_save_interface_and_reproducible_benchmark(self):
        uci_tr, uci_te = _synthetic_ucihar_pair()
        uci_bundle = split_ucihar_bundle(uci_tr, uci_te, digest="uci_syn", seed=2026, n_val=2)
        hhar_ds = _synthetic_hhar_dataset()

        base_cfg = PreprocessConfig(version="baseline_v0.6")
        rob_cfg = PreprocessConfig(version="orient_robust_v1")
        no_aug = AugmentConfig(enabled=False)
        aug_cfg = AugmentConfig(
            enabled=True, rotation_prob=1.0, acc_noise_std=0.02, gyro_noise_std=0.03, rate_jitter=0.05
        )

        with tempfile.TemporaryDirectory() as tmp:
            out_base = Path(tmp) / "base"
            out_rob = Path(tmp) / "robust"
            m_base, mean_b, std_b, _ = train_experiment(
                uci_bundle, base_cfg, no_aug, out_base, epochs=3, seed=2026, hidden=24, batch=32
            )
            m_rob, mean_r, std_r, meta_r = train_experiment(
                uci_bundle, rob_cfg, aug_cfg, out_rob, epochs=3, seed=2026, hidden=24, batch=32
            )
            self.assertEqual(meta_r["experiment_type"], "frozen_uci_har_transfer")
            self.assertEqual(meta_r["augment_applied_to"], "train_only")
            self.assertEqual(meta_r["normalizer_fit_split"], "train")

            # Verify metadata round-trip without pickle.
            loaded_rob, _, _, loaded_meta = Encoder.load_with_metadata(out_rob / "encoder.npz")
            self.assertEqual(loaded_meta["preprocess_config"]["version"], "orient_robust_v1")

            # Verify 8/24/48-byte encoding, packet roundtrip, gateway and loopback UDP compatibility.
            feat = apply_normalizer(extract_features(uci_te[0][:1], rob_cfg), mean_r, std_r)
            q = loaded_rob.encode(feat)[0]
            self.assertEqual(q.shape, (48,))
            self.assertEqual(q.dtype, np.int8)
            gw = PackedGateway(loaded_rob, Receiver())
            for idx, d in enumerate(DIMS):
                wire = Packet(1, idx + 1, 0, 1000, q[:d].tobytes()).encode()
                res = gw.ingest(wire, 10)
                self.assertEqual(res["status"], "accepted")
                self.assertEqual(res["prefix_bytes"], d)
            lb = loopback(loaded_rob, q, deadline_ms=1000)
            self.assertEqual([s["prediction"]["prefix_bytes"] for s in lb["stages"]], list(DIMS))

            # Reproducible benchmark comparison on identical evaluation windows.
            specs = [
                {
                    "name": "v06_baseline",
                    "model": m_base,
                    "mean": mean_b,
                    "std": std_b,
                    "preprocess_config": base_cfg,
                    "trains_on_hhar": False,
                    "protocol": "uci_har_only",
                },
                {
                    "name": "v07_orient_robust",
                    "model": m_rob,
                    "mean": mean_r,
                    "std": std_r,
                    "preprocess_config": rob_cfg,
                    "trains_on_hhar": False,
                    "protocol": "uci_har_only",
                },
            ]
            hhar_eval = {
                "x": hhar_ds.x,
                "y": hhar_ds.y,
                "devices": hhar_ds.devices,
                "device_kinds": hhar_ds.device_kinds,
            }
            rep1 = benchmark_models(
                specs, uci_har_test=(uci_te[0], uci_te[1]), hhar_eval=hhar_eval,
                baseline_name="v06_baseline", measure_latency=True, latency_samples=5
            )
            rep2 = benchmark_models(
                specs, uci_har_test=(uci_te[0], uci_te[1]), hhar_eval=hhar_eval,
                baseline_name="v06_baseline", measure_latency=False
            )
            self.assertIn("v06_baseline", rep1["frozen_transfer_results"])
            self.assertIn("v07_orient_robust", rep1["frozen_transfer_results"])
            self.assertEqual(rep1["hhar_trained_results"], {})
            for d in DIMS:
                k = str(d)
                self.assertEqual(
                    rep1["frozen_transfer_results"]["v07_orient_robust"]["hhar"]["prefixes"][k]["macro_f1"],
                    rep2["frozen_transfer_results"]["v07_orient_robust"]["hhar"]["prefixes"][k]["macro_f1"],
                )
                self.assertEqual(
                    rep1["frozen_transfer_results"]["v07_orient_robust"]["uci_har"]["prefixes"][k]["eval_windows_sha256"]
                    if "eval_windows_sha256" in rep1["frozen_transfer_results"]["v07_orient_robust"]["uci_har"]["prefixes"][k]
                    else rep1["frozen_transfer_results"]["v07_orient_robust"]["uci_har"]["eval_windows_sha256"],
                    rep1["frozen_transfer_results"]["v06_baseline"]["uci_har"]["eval_windows_sha256"],
                )
                lat = rep1["frozen_transfer_results"]["v07_orient_robust"]["uci_har"]["prefixes"][k]["single_window_latency_ms"]
                self.assertGreater(lat["mean_ms"], 0.0)
                self.assertTrue(np.isfinite(lat["p95_ms"]))
            self.assertIn(rep1["promotion_checks"]["v07_orient_robust"]["8"]["status"], ("PASS", "FAIL"))
            # Verify promotion threshold helper logic explicitly.
            promo_pass = check_promotion_targets(
                {"uci_har": {"prefixes": {"8": {"macro_f1": 0.90}}}, "hhar": {"prefixes": {"8": {"macro_f1": 0.20}}}},
                {"uci_har": {"prefixes": {"8": {"macro_f1": 0.88}}}, "hhar": {"prefixes": {"8": {"macro_f1": 0.25}}}},
            )
            self.assertEqual(promo_pass["status"], "PASS")
            promo_fail = check_promotion_targets(
                {"uci_har": {"prefixes": {"8": {"macro_f1": 0.90}}}, "hhar": {"prefixes": {"8": {"macro_f1": 0.20}}}},
                {"uci_har": {"prefixes": {"8": {"macro_f1": 0.87}}}, "hhar": {"prefixes": {"8": {"macro_f1": 0.30}}}},
            )
            self.assertEqual(promo_fail["status"], "FAIL")

    def test_refuses_to_overwrite_evidence_dir(self):
        uci_tr, uci_te = _synthetic_ucihar_pair()
        uci_bundle = split_ucihar_bundle(uci_tr, uci_te, digest="uci_syn", seed=2026, n_val=2)
        with self.assertRaises(ValueError):
            train_experiment(uci_bundle, PreprocessConfig(), AugmentConfig(), "evidence", epochs=1)

    def test_manifest_bound_evaluation_and_leakage_protections(self):
        uci_tr, uci_te = _synthetic_ucihar_pair()
        hhar_ds = _synthetic_hhar_dataset()
        uci_bundle = split_ucihar_bundle(uci_tr, uci_te, digest="uci_sha", seed=2026, n_val=2)
        hhar_bundle = split_hhar_subjects(hhar_ds, seed=2026, n_val=1, n_test=1, require_all_classes=True)
        combined = combine_bundles(uci_bundle, hhar_bundle)

        cfg_rob = PreprocessConfig(version="orient_robust_v1")
        cfg_base = PreprocessConfig(version="baseline_v0.6")
        no_aug = AugmentConfig(enabled=False)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            out_uci = tmp_p / "uci_only"
            out_comb = tmp_p / "combined"
            m_uci, mean_u, std_u, meta_u = train_experiment(
                uci_bundle, cfg_base, no_aug, out_uci, epochs=2, seed=2026, hidden=16, batch=32, trains_on_hhar=False
            )
            m_comb, mean_c, std_c, meta_c = train_experiment(
                combined, cfg_rob, no_aug, out_comb, epochs=2, seed=2026, hidden=16, batch=32, trains_on_hhar=True
            )

            man_path = out_comb / "split_manifest.json"
            assign_path = out_comb / "split_assignments.npz"
            manifest = load_verified_manifest(
                man_path,
                expected_dataset_hashes={"UCI_HAR": "uci_sha", "HHAR": "synthetic_hhar_sha256"},
            )
            selected = select_manifest_test_windows(
                manifest, assign_path, uci_har_train=uci_tr, uci_har_test=uci_te, hhar_ds=hhar_ds
            )
            # Only held-out test HHAR windows selected (strictly fewer than total HHAR windows).
            self.assertLess(len(selected["hhar_eval"]["y"]), len(hhar_ds))
            self.assertEqual(len(selected["hhar_eval"]["y"]), len(hhar_bundle.partitions["test"]["y"]))
            # Zero overlap with train/val keys.
            self.assertFalse(set(selected["hhar_eval"]["keys"]) & selected["train_keys"])
            self.assertFalse(set(selected["hhar_eval"]["keys"]) & selected["validation_keys"])

            # 1. Reject tampered manifest SHA.
            bad_man = tmp_p / "bad_manifest.json"
            bad_obj = json.loads(man_path.read_text(encoding="utf-8"))
            bad_obj["seed"] = 9999
            bad_man.write_text(json.dumps(bad_obj), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_verified_manifest(bad_man)

            # 2. Reject incompatible dataset hash.
            with self.assertRaises(ValueError):
                load_verified_manifest(man_path, expected_dataset_hashes={"HHAR": "wrong_hash"})

            # 3. Reject overlapping train and evaluation windows.
            leaked_key = next(iter(selected["train_keys"]))
            with self.assertRaises(ValueError):
                benchmark_models(
                    [{
                        "name": "comb",
                        "model": m_comb,
                        "mean": mean_c,
                        "std": std_c,
                        "preprocess_config": cfg_rob,
                        "trains_on_hhar": True,
                        "protocol": combined.protocol,
                        "dataset_hashes": combined.manifest["dataset_hashes"],
                        "split_manifest_sha256": combined.manifest["manifest_sha256"],
                    }],
                    hhar_eval={
                        **selected["hhar_eval"],
                        "keys": [leaked_key] + selected["hhar_eval"]["keys"][1:],
                    },
                    forbidden_eval_keys={"hhar": selected["train_keys"]},
                    manifest_sha256=combined.manifest["manifest_sha256"],
                )

            # 4. Reject mismatched split_manifest_sha256 for HHAR-trained candidate.
            with self.assertRaises(ValueError):
                benchmark_models(
                    [{
                        "name": "comb",
                        "model": m_comb,
                        "mean": mean_c,
                        "std": std_c,
                        "preprocess_config": cfg_rob,
                        "trains_on_hhar": True,
                        "protocol": combined.protocol,
                        "dataset_hashes": combined.manifest["dataset_hashes"],
                        "split_manifest_sha256": "deadbeef",
                    }],
                    hhar_eval=selected["hhar_eval"],
                    manifest_sha256=combined.manifest["manifest_sha256"],
                )

            # 5. Reject dataset hash mismatch on model spec.
            with self.assertRaises(ValueError):
                benchmark_models(
                    [{
                        "name": "comb",
                        "model": m_comb,
                        "mean": mean_c,
                        "std": std_c,
                        "preprocess_config": cfg_rob,
                        "trains_on_hhar": True,
                        "protocol": combined.protocol,
                        "dataset_hashes": {"HHAR": "different_sha"},
                        "split_manifest_sha256": combined.manifest["manifest_sha256"],
                    }],
                    hhar_eval=selected["hhar_eval"],
                    eval_dataset_hashes={"HHAR": "synthetic_hhar_sha256"},
                    manifest_sha256=combined.manifest["manifest_sha256"],
                )

            # 6. Prevent promotion comparison across incompatible protocols (frozen vs HHAR-trained).
            rep_mixed = benchmark_models(
                [
                    {
                        "name": "frozen_uci",
                        "model": m_uci,
                        "mean": mean_u,
                        "std": std_u,
                        "preprocess_config": cfg_base,
                        "trains_on_hhar": False,
                        "protocol": uci_bundle.protocol,
                        "dataset_hashes": {"UCI_HAR": "uci_sha"},
                        "split_manifest_sha256": meta_u["split_manifest_sha256"],
                    },
                    {
                        "name": "combined_hhar",
                        "model": m_comb,
                        "mean": mean_c,
                        "std": std_c,
                        "preprocess_config": cfg_rob,
                        "trains_on_hhar": True,
                        "protocol": combined.protocol,
                        "dataset_hashes": combined.manifest["dataset_hashes"],
                        "split_manifest_sha256": meta_c["split_manifest_sha256"],
                    },
                ],
                uci_har_test=selected["uci_har_test"],
                hhar_eval=selected["hhar_eval"],
                baseline_name="frozen_uci",
                measure_latency=False,
                forbidden_eval_keys={"all": selected["train_keys"] | selected["validation_keys"]},
                manifest_sha256=combined.manifest["manifest_sha256"],
            )
            self.assertIn("frozen_uci", rep_mixed["frozen_transfer_results"])
            self.assertIn("combined_hhar", rep_mixed["hhar_trained_results"])
            promo = rep_mixed["promotion_checks"]["combined_hhar"]["8"]
            self.assertEqual(promo["status"], "INCOMPATIBLE_PROTOCOL")
            self.assertIsNone(promo["hhar_macro_f1_delta"])

            # 7. Reject HHAR-trained model CLI invocation without --manifest.
            import subprocess, sys
            proc = subprocess.run(
                [
                    sys.executable, "-m", "aerion.benchmark_v07",
                    "--model", f"comb={out_comb / 'encoder.npz'}",
                    "--output", str(tmp_p / "out.json"),
                ],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("--manifest is REQUIRED", proc.stderr)


if __name__ == "__main__":
    unittest.main()
