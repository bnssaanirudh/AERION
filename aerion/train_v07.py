"""Experimental v0.7.1 training CLI preserving v0.6 baseline and 8/24/48-byte interface.

Saves experimental weights and manifests separately (never overwrites evidence/encoder.npz).
Supports:
  - UCI HAR only (frozen-model transfer to HHAR)
  - Combined UCI HAR + HHAR subject-disjoint training (clearly tagged trains_on_hhar=True)
  - HHAR held-out-device training (strict device holdout, double-disjoint by default)
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .augment import AugmentConfig, augment_windows
from .data import CLASSES, DOI, URL, load_har
from .hhar import load_hhar
from .model import DIMS, Encoder, fit, macro_f1
from .preprocess import (
    PREPROCESS_VERSIONS,
    PreprocessConfig,
    apply_normalizer,
    extract_features,
    fit_normalizer,
    normalizer_digest,
)
from .splits import (
    combine_bundles,
    save_manifest,
    save_split_assignments,
    split_hhar_devices,
    split_hhar_subjects,
    split_ucihar_bundle,
)


def _classification_summary(model: Encoder, x_norm: np.ndarray, y: np.ndarray, n_classes: int = 6):
    q = model.encode(x_norm)
    results = []
    for d in DIMS:
        prob = model.predict_latent(q[:, :d])
        pred = prob.argmax(1)
        matrix = np.zeros((n_classes, n_classes), dtype=int)
        np.add.at(matrix, (y, pred), 1)
        per_class_recall = {}
        for c in range(n_classes):
            denom = int(matrix[c].sum())
            per_class_recall[CLASSES[c]] = float(matrix[c, c] / denom) if denom > 0 else None
        results.append({
            "prefix_bytes": d,
            "accuracy": float(np.mean(pred == y)),
            "macro_f1": macro_f1(y, pred),
            "per_class_recall": per_class_recall,
            "confusion_matrix": matrix.tolist(),
        })
    return q, results


def train_experiment(
    bundle,
    preprocess_config: PreprocessConfig,
    augment_config: AugmentConfig,
    output_dir,
    epochs: int = 70,
    seed: int = 2026,
    lr: float = 0.002,
    batch: int = 128,
    hidden: int = 96,
    aug_seed: int | None = None,
    trains_on_hhar: bool = False,
):
    """Train one v0.7.1 experiment using an already leakage-verified SplitBundle."""
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    out = Path(output_dir)
    if out.resolve() == Path("evidence").resolve():
        raise ValueError("refusing to write experimental v0.7 artifacts directly into evidence/")
    out.mkdir(parents=True, exist_ok=True)

    train_p = bundle.partitions["train"]
    val_p = bundle.partitions["validation"]
    test_p = bundle.partitions["test"]

    t0 = time.perf_counter()
    # Fit normalization strictly on clean, unaugmented TRAINING features only.
    train_feat_clean = extract_features(train_p["x"], preprocess_config)
    val_feat = extract_features(val_p["x"], preprocess_config)
    test_feat = extract_features(test_p["x"], preprocess_config)

    mean, std = fit_normalizer(train_feat_clean, split_name="train")
    x_train_clean = apply_normalizer(train_feat_clean, mean, std)
    x_val = apply_normalizer(val_feat, mean, std)
    x_test = apply_normalizer(test_feat, mean, std)

    y_train = train_p["y"]
    y_val = val_p["y"]
    y_test = test_p["y"]

    base_aug_seed = seed if aug_seed is None else aug_seed

    def epoch_x_fn(epoch: int):
        if not augment_config.enabled:
            return x_train_clean
        # Apply augmentation exclusively to training split with deterministic per-epoch seed.
        aug_x = augment_windows(
            train_p["x"],
            augment_config,
            seed=base_aug_seed + epoch * 1009,
            split_name="train",
        )
        aug_feat = extract_features(aug_x, preprocess_config)
        return apply_normalizer(aug_feat, mean, std)

    model = Encoder(x_train_clean.shape[1], seed=seed, hidden=hidden)
    history, best_epoch = fit(
        model,
        x_train_clean,
        y_train,
        x_val,
        y_val,
        epochs=epochs,
        seed=seed,
        lr=lr,
        batch=batch,
        epoch_x_fn=epoch_x_fn if augment_config.enabled else None,
    )
    train_wall_seconds = time.perf_counter() - t0

    metadata = {
        "aerion_version": "0.7.1",
        "experiment_type": "hhar_trained" if trains_on_hhar else "frozen_uci_har_transfer",
        "trains_on_hhar": bool(trains_on_hhar),
        "protocol": bundle.protocol,
        "preprocess_config": preprocess_config.to_dict(),
        "preprocess_fingerprint": preprocess_config.fingerprint(),
        "augment_config": augment_config.to_dict(),
        "augment_applied_to": "train_only",
        "aug_seed": int(base_aug_seed),
        "normalizer_fit_split": "train",
        "normalizer_sha256": normalizer_digest(mean, std),
        "seed": int(seed),
        "epochs": int(epochs),
        "selected_epoch": int(best_epoch),
        "hidden": int(hidden),
        "latent_dims": list(DIMS),
        "dataset_hashes": bundle.manifest.get("dataset_hashes", {}),
        "split_manifest_sha256": bundle.manifest["manifest_sha256"],
        "split_test_tensor_sha256": bundle.manifest["splits"]["test"]["tensor_sha256"],
        "split_test_window_fingerprint_sha256": bundle.manifest["splits"]["test"]["window_fingerprint_sha256"],
        "split_train_window_fingerprint_sha256": bundle.manifest["splits"]["train"]["window_fingerprint_sha256"],
    }

    model.save(out / "encoder.npz", mean, std, metadata=metadata)
    q_test, test_metrics = _classification_summary(model, x_test, y_test)
    _, val_metrics = _classification_summary(model, x_val, y_val)
    np.savez_compressed(
        out / "test_latents.npz",
        q=q_test,
        y=y_test,
        subjects=np.asarray(test_p["subjects"], dtype=str),
        devices=np.asarray(test_p["devices"], dtype=str),
    )
    save_manifest(bundle.manifest, out / "split_manifest.json")
    save_split_assignments(bundle, out / "split_assignments.npz")

    manifest = {
        **metadata,
        "split_name": bundle.name,
        "split_summary": bundle.manifest["splits"],
        "leakage_check": bundle.manifest["leakage_check"],
        "architecture": (
            f"{x_train_clean.shape[1]} {preprocess_config.version} features -> "
            f"{hidden} tanh -> 48 tanh/int8; learned 8/24/48 prefix heads"
        ),
        "n_features": int(x_train_clean.shape[1]),
        "train_wall_seconds": float(train_wall_seconds),
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "history": history,
    }
    if "UCI_HAR" in manifest["dataset_hashes"]:
        manifest["uci_har_source"] = {"url": URL, "doi": DOI, "license": "CC BY 4.0"}

    (out / "training.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return model, mean, std, manifest


def main():
    p = argparse.ArgumentParser(description="Train an experimental AERION v0.7.1 encoder.")
    p.add_argument("--uci-har", default=None, help="Path to official UCI HAR zip archive (required for uci_har_only/combined).")
    p.add_argument("--hhar", default=None, help="Optional path to HHAR Activity recognition exp.zip.")
    p.add_argument(
        "--protocol",
        choices=("uci_har_only", "hhar_subject_disjoint", "hhar_device_holdout", "combined_subject_disjoint", "combined_device_holdout"),
        default="uci_har_only",
    )
    p.add_argument("--holdout-devices", nargs="*", default=[], help="HHAR devices held out for device_holdout protocols.")
    p.add_argument("--preprocess", choices=PREPROCESS_VERSIONS, default="orient_robust_v1")
    p.add_argument("--output", required=True, help="Output directory (must not be evidence/).")
    p.add_argument("--epochs", type=int, default=70)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--lr", type=float, default=0.002)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--hidden", type=int, default=96)
    p.add_argument("--augment", action="store_true", help="Enable training-only sensor augmentations.")
    p.add_argument("--rotation-prob", type=float, default=1.0)
    p.add_argument("--acc-noise", type=float, default=0.03)
    p.add_argument("--gyro-noise", type=float, default=0.05)
    p.add_argument("--rate-jitter", type=float, default=0.08)
    p.add_argument("--scale-jitter", type=float, default=0.05)
    p.add_argument("--gyro-bias", type=float, default=0.02)
    p.add_argument("--aug-seed", type=int, default=None)
    p.add_argument("--n-val-hhar", type=int, default=2)
    p.add_argument("--n-test-hhar", type=int, default=2)
    p.add_argument("--allow-shared-subjects-in-device-holdout", action="store_true")
    a = p.parse_args()

    pre_cfg = PreprocessConfig(version=a.preprocess)
    aug_cfg = AugmentConfig(
        enabled=bool(a.augment),
        rotation_prob=a.rotation_prob if a.augment else 0.0,
        acc_noise_std=a.acc_noise if a.augment else 0.0,
        gyro_noise_std=a.gyro_noise if a.augment else 0.0,
        rate_jitter=a.rate_jitter if a.augment else 0.0,
        scale_jitter=a.scale_jitter if a.augment else 0.0,
        gyro_bias_std=a.gyro_bias if a.augment else 0.0,
    )

    if a.protocol == "uci_har_only":
        if not a.uci_har:
            p.error("--uci-har is required for protocol uci_har_only")
        train, test, digest = load_har(a.uci_har)
        bundle = split_ucihar_bundle(train, test, digest, seed=a.seed)
        trains_on_hhar = False
    else:
        if not a.hhar:
            p.error(f"--hhar is required for protocol {a.protocol}")
        if a.protocol.startswith("combined_") and not a.uci_har:
            p.error(f"--uci-har is required for protocol {a.protocol}")
        hhar_ds = load_hhar(a.hhar)
        if a.protocol in ("hhar_subject_disjoint", "combined_subject_disjoint"):
            hhar_bundle = split_hhar_subjects(hhar_ds, seed=a.seed, n_val=a.n_val_hhar, n_test=a.n_test_hhar)
        else:
            if not a.holdout_devices:
                p.error("--holdout-devices is required for device_holdout protocols")
            hhar_bundle = split_hhar_devices(
                hhar_ds,
                holdout_devices=a.holdout_devices,
                seed=a.seed,
                n_val_subjects=a.n_val_hhar,
                disjoint_subjects=not a.allow_shared_subjects_in_device_holdout,
            )
        if a.protocol.startswith("combined_"):
            train, test, digest = load_har(a.uci_har)
            uci_bundle = split_ucihar_bundle(train, test, digest, seed=a.seed)
            bundle = combine_bundles(uci_bundle, hhar_bundle)
        else:
            bundle = hhar_bundle
        trains_on_hhar = True

    _, _, _, manifest = train_experiment(
        bundle=bundle,
        preprocess_config=pre_cfg,
        augment_config=aug_cfg,
        output_dir=a.output,
        epochs=a.epochs,
        seed=a.seed,
        lr=a.lr,
        batch=a.batch,
        hidden=a.hidden,
        aug_seed=a.aug_seed,
        trains_on_hhar=trains_on_hhar,
    )
    print(json.dumps({k: v for k, v in manifest.items() if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
