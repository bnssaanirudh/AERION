"""Manifest-bound, leakage-free benchmarking harness for AERION v0.6 vs v0.7.1.

Protections:
  - Manifest-bound evaluation: HHAR-trained models MUST be evaluated strictly on
    the held-out test windows recorded in their verified split manifest.
  - Rejects overlapping training/validation and evaluation window provenance keys.
  - Rejects incompatible dataset SHA-256 hashes or mismatched manifest hashes.
  - Rejects promotion comparisons across incompatible protocols or window sets.
  - Strictly separates frozen UCI-HAR-only transfer results from HHAR-trained
    evaluations.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .data import CLASSES, load_har
from .hhar import LABELS as HHAR_LABELS, load_hhar
from .model import DIMS, Encoder
from .preprocess import PreprocessConfig, apply_normalizer, extract_features
from .splits import (
    SPLIT_NAMES,
    compute_manifest_sha256,
    compute_tensor_sha256,
    compute_window_fingerprint,
    load_split_assignments,
)

HHAR_CLASS_NAMES = [name for name, _ in sorted(HHAR_LABELS.items(), key=lambda kv: kv[1])]
PROMOTION_HHAR_GAIN_TARGET = 0.05
PROMOTION_UCIHAR_MAX_REGRESSION = 0.02


def _macro_f1(y: np.ndarray, pred: np.ndarray, n_classes: int) -> float:
    vals = []
    for c in range(n_classes):
        tp = int(np.sum((y == c) & (pred == c)))
        fp = int(np.sum((y != c) & (pred == c)))
        fn = int(np.sum((y == c) & (pred != c)))
        vals.append(float(2 * tp / max(1, 2 * tp + fp + fn)))
    return float(np.mean(vals))


def _confusion_matrix(y: np.ndarray, pred: np.ndarray, n_true: int, n_pred: int) -> np.ndarray:
    matrix = np.zeros((n_true, n_pred), dtype=int)
    np.add.at(matrix, (y, pred), 1)
    return matrix


def _per_class_recall(matrix: np.ndarray, class_names: list[str]) -> dict:
    out = {}
    for c, name in enumerate(class_names):
        denom = int(matrix[c].sum())
        out[name] = float(matrix[c, c] / denom) if denom > 0 else None
    return out


def _param_count(model: Encoder) -> int:
    return int(sum(arr.size for arr in model.p.values()))


def _measure_latency(
    model: Encoder,
    mean: np.ndarray,
    std: np.ndarray,
    pre_cfg: PreprocessConfig,
    x: np.ndarray,
    prefix: int,
    warmup: int = 10,
    samples: int = 100,
) -> dict:
    """Measure CPU wall-clock latency (extract + normalize + encode + classify)."""
    n = len(x)
    if n == 0:
        return {"mean_ms": None, "median_ms": None, "p95_ms": None, "p99_ms": None, "samples": 0}
    w = min(warmup, n)
    for i in range(w):
        f = apply_normalizer(extract_features(x[i:i + 1], pre_cfg), mean, std)
        q = model.encode(f)
        _ = model.predict_latent(q[:, :prefix]).argmax(1)

    m = min(samples, n)
    idx = np.linspace(0, n - 1, m, dtype=int)
    times_ms = np.empty(m, dtype=np.float64)
    for k, i in enumerate(idx):
        t0 = time.perf_counter_ns()
        f = apply_normalizer(extract_features(x[i:i + 1], pre_cfg), mean, std)
        q = model.encode(f)
        _ = model.predict_latent(q[:, :prefix]).argmax(1)
        times_ms[k] = (time.perf_counter_ns() - t0) / 1e6
    return {
        "mean_ms": float(times_ms.mean()),
        "median_ms": float(np.median(times_ms)),
        "p95_ms": float(np.quantile(times_ms, 0.95)),
        "p99_ms": float(np.quantile(times_ms, 0.99)),
        "samples": int(m),
    }


def _windows_digest(x: np.ndarray, y: np.ndarray) -> str:
    return compute_tensor_sha256(x, y)


def load_verified_manifest(manifest_path, expected_dataset_hashes: dict | None = None) -> dict:
    """Load split_manifest.json and verify its canonical SHA-256 and dataset hashes."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    recorded_sha = manifest.get("manifest_sha256")
    if not recorded_sha:
        raise ValueError(f"manifest missing manifest_sha256: {manifest_path}")
    actual_sha = compute_manifest_sha256(manifest)
    if actual_sha != recorded_sha:
        raise ValueError(
            f"manifest integrity check failed: expected {recorded_sha}, computed {actual_sha}"
        )
    if expected_dataset_hashes:
        m_hashes = manifest.get("dataset_hashes", {})
        for ds_name, exp_hash in expected_dataset_hashes.items():
            if ds_name in m_hashes and m_hashes[ds_name] != exp_hash:
                raise ValueError(
                    f"incompatible dataset hash for {ds_name}: "
                    f"manifest={m_hashes[ds_name]} vs data={exp_hash}"
                )
    return manifest


def _check_dataset_hash_compatibility(spec_hashes: dict, eval_hashes: dict, model_name: str):
    """Reject evaluation when a model's recorded dataset hashes disagree with eval data."""
    if not spec_hashes or not eval_hashes:
        return
    for ds_name, eval_h in eval_hashes.items():
        if ds_name in spec_hashes and spec_hashes[ds_name] != eval_h:
            raise ValueError(
                f"model {model_name!r} dataset hash mismatch for {ds_name}: "
                f"model={spec_hashes[ds_name]} vs eval={eval_h}"
            )


def _verify_no_window_overlap(
    eval_keys: list[str],
    forbidden_keys: set[str],
    label: str,
):
    if not eval_keys or not forbidden_keys:
        return
    overlap = set(eval_keys) & forbidden_keys
    if overlap:
        raise ValueError(
            f"leakage detected: {len(overlap)} evaluation windows overlap with {label}"
        )


def _build_hhar_key_index(hhar_ds) -> dict[str, int]:
    """Map canonical HHAR provenance keys to window row indices."""
    index = {}
    for i, rec in enumerate(hhar_ds.provenance):
        key = "|".join([
            "HHAR",
            str(rec.get("device_kind", "")),
            f"hhar:{rec.get('subject', '')}" if not str(rec.get("subject", "")).startswith("hhar:") else str(rec.get("subject", "")),
            str(rec.get("device", "")),
            str(rec.get("activity", "")),
            str(rec.get("start_time_ns", "")),
            str(rec.get("end_time_ns", "")),
        ])
        if key in index:
            raise ValueError(f"duplicate canonical HHAR window key: {key}")
        index[key] = i
    return index


def _build_ucihar_key_index(uci_har_train=None, uci_har_test=None) -> dict[str, tuple[np.ndarray, int]]:
    """Map canonical UCI HAR provenance keys to (array_x, row_index, y, subject)."""
    index = {}
    for official_name, group in (("official_train", uci_har_train), ("official_test", uci_har_test)):
        if group is None:
            continue
        xg, yg, sg = group
        for i in range(len(yg)):
            key = "|".join([
                "UCI_HAR",
                official_name,
                f"ucihar:{int(sg[i])}",
                "ucihar_s2",
                CLASSES[int(yg[i])],
                str(i),
            ])
            index[key] = (xg[i], int(yg[i]), f"ucihar:{int(sg[i])}")
    return index


def select_manifest_test_windows(
    manifest: dict,
    assignments_path,
    uci_har_train=None,
    uci_har_test=None,
    hhar_ds=None,
) -> dict:
    """Select ONLY the held-out test windows bound to a verified split manifest.

    Verifies:
      - zero overlap between train/validation and test provenance keys
      - zero subject overlap when require_disjoint_subjects=True
      - zero held-out device presence in train/validation for device_holdout
      - exact per-dataset and combined window_fingerprint_sha256 & tensor_sha256
    """
    assignments = load_split_assignments(assignments_path)

    train_keys = set(assignments["train"]["keys"])
    val_keys = set(assignments["validation"]["keys"])
    test_keys = assignments["test"]["keys"]
    forbidden = train_keys | val_keys

    _verify_no_window_overlap(test_keys, train_keys, "train split")
    _verify_no_window_overlap(test_keys, val_keys, "validation split")

    if manifest.get("leakage_check", {}).get("require_disjoint_subjects", True):
        tr_s = set(assignments["train"]["subjects"].tolist())
        va_s = set(assignments["validation"]["subjects"].tolist())
        te_s = set(assignments["test"]["subjects"].tolist())
        if (tr_s & te_s) or (va_s & te_s) or (tr_s & va_s):
            raise ValueError("subject overlap detected in split assignments")

    holdout_devices = manifest.get("holdout_devices")
    if holdout_devices:
        hset = set(map(str, holdout_devices))
        if (set(assignments["train"]["devices"].tolist()) & hset) or (
            set(assignments["validation"]["devices"].tolist()) & hset
        ):
            raise ValueError("held-out device detected in train/validation split assignments")

    # Verify exact test window fingerprint against manifest.
    expected_test_fp = manifest["splits"]["test"]["window_fingerprint_sha256"]
    actual_test_fp = compute_window_fingerprint(test_keys, assignments["test"]["y"])
    if actual_test_fp != expected_test_fp:
        raise ValueError(
            f"test window fingerprint mismatch: expected {expected_test_fp}, got {actual_test_fp}"
        )

    hhar_index = _build_hhar_key_index(hhar_ds) if hhar_ds is not None else {}
    uci_index = _build_ucihar_key_index(uci_har_train=uci_har_train, uci_har_test=uci_har_test)

    uci_x, uci_y, uci_keys = [], [], []
    hhar_x, hhar_y, hhar_devs, hhar_kinds, hhar_keys = [], [], [], [], []
    for k, expected_y in zip(test_keys, assignments["test"]["y"]):
        if k in forbidden:
            raise ValueError(f"forbidden train/validation window in test set: {k}")
        if k.startswith("UCI_HAR|"):
            if uci_har_test is None and uci_har_train is None:
                continue
            if k not in uci_index:
                raise ValueError(f"UCI HAR manifest test window missing from archive: {k}")
            xw, yw, _ = uci_index[k]
            if yw != int(expected_y):
                raise ValueError(f"label mismatch for UCI HAR window {k}: {yw} vs {expected_y}")
            uci_x.append(xw)
            uci_y.append(yw)
            uci_keys.append(k)
        elif k.startswith("HHAR|"):
            if hhar_ds is None:
                continue
            if k not in hhar_index:
                raise ValueError(f"HHAR manifest test window missing from archive: {k}")
            idx = hhar_index[k]
            yw = int(hhar_ds.y[idx])
            if yw != int(expected_y):
                raise ValueError(f"label mismatch for HHAR window {k}: {yw} vs {expected_y}")
            hhar_x.append(hhar_ds.x[idx])
            hhar_y.append(yw)
            hhar_devs.append(str(hhar_ds.devices[idx]))
            hhar_kinds.append(str(hhar_ds.device_kinds[idx]))
            hhar_keys.append(k)
        else:
            raise ValueError(f"unknown dataset prefix in manifest key: {k}")

    by_ds_manifest = manifest["splits"]["test"].get("by_dataset", {})
    out = {
        "manifest_sha256": manifest["manifest_sha256"],
        "train_keys": train_keys,
        "validation_keys": val_keys,
        "uci_har_test": None,
        "hhar_eval": None,
    }
    if uci_x:
        ux = np.stack(uci_x).astype(np.float32)
        uy = np.asarray(uci_y, dtype=np.int64)
        if "UCI_HAR" in by_ds_manifest:
            exp_t = by_ds_manifest["UCI_HAR"]["tensor_sha256"]
            got_t = compute_tensor_sha256(ux, uy)
            if got_t != exp_t:
                raise ValueError(f"UCI HAR test tensor SHA mismatch: expected {exp_t}, got {got_t}")
        out["uci_har_test"] = (ux, uy, uci_keys)
    if hhar_x:
        hx = np.stack(hhar_x).astype(np.float32)
        hy = np.asarray(hhar_y, dtype=np.int64)
        if "HHAR" in by_ds_manifest:
            exp_t = by_ds_manifest["HHAR"]["tensor_sha256"]
            got_t = compute_tensor_sha256(hx, hy)
            if got_t != exp_t:
                raise ValueError(f"HHAR test tensor SHA mismatch: expected {exp_t}, got {got_t}")
        out["hhar_eval"] = {
            "x": hx,
            "y": hy,
            "devices": np.asarray(hhar_devs, dtype=object),
            "device_kinds": np.asarray(hhar_kinds, dtype=object),
            "keys": hhar_keys,
        }
    return out


def evaluate_model_on_windows(
    model: Encoder,
    mean: np.ndarray,
    std: np.ndarray,
    pre_cfg: PreprocessConfig,
    x: np.ndarray,
    y: np.ndarray,
    n_true_classes: int,
    class_names: list[str],
    devices: np.ndarray | None = None,
    device_kinds: np.ndarray | None = None,
    measure_latency: bool = True,
    latency_samples: int = 100,
    window_keys: list[str] | None = None,
) -> dict:
    """Evaluate a model across 8/24/48-byte prefixes on a fixed window tensor."""
    t0 = time.perf_counter_ns()
    feats = extract_features(x, pre_cfg)
    x_norm = apply_normalizer(feats, mean, std)
    q = model.encode(x_norm)
    batch_total_ms = (time.perf_counter_ns() - t0) / 1e6

    prefixes = {}
    for d in DIMS:
        t_cls = time.perf_counter_ns()
        pred = model.predict_latent(q[:, :d]).argmax(1)
        cls_ms = (time.perf_counter_ns() - t_cls) / 1e6
        matrix = _confusion_matrix(y, pred, n_true_classes, 6)
        entry = {
            "representation_bytes": int(d),
            "windows": int(len(y)),
            "accuracy": float(np.mean(pred == y)) if len(y) else None,
            "macro_f1": _macro_f1(y, pred, n_true_classes),
            "per_class_recall": _per_class_recall(matrix, class_names),
            "confusion_matrix": matrix.tolist(),
            "batched_per_window_ms": float((batch_total_ms + cls_ms) / max(1, len(y))),
        }
        if measure_latency:
            entry["single_window_latency_ms"] = _measure_latency(
                model, mean, std, pre_cfg, x, d, samples=latency_samples
            )
        if devices is not None and len(devices) == len(y):
            per_dev = []
            dev_arr = np.asarray(devices, dtype=str)
            kind_arr = np.asarray(device_kinds, dtype=str) if device_kinds is not None else None
            for dev in sorted(np.unique(dev_arr).tolist()):
                mask = dev_arr == dev
                dm = _confusion_matrix(y[mask], pred[mask], n_true_classes, 6)
                dev_kind = str(kind_arr[mask][0]) if kind_arr is not None else "unknown"
                per_dev.append({
                    "kind": dev_kind,
                    "device": dev,
                    "n": int(mask.sum()),
                    "accuracy": float(np.mean(pred[mask] == y[mask])),
                    "macro_f1": _macro_f1(y[mask], pred[mask], n_true_classes),
                    "per_class_recall": _per_class_recall(dm, class_names),
                    "confusion_matrix": dm.tolist(),
                })
            entry["per_device"] = per_dev
        prefixes[str(d)] = entry

    result = {
        "preprocess_config": pre_cfg.to_dict(),
        "windows": int(len(y)),
        "eval_windows_sha256": _windows_digest(x, y),
        "parameter_count": _param_count(model),
        "prefixes": prefixes,
    }
    if window_keys is not None:
        result["window_fingerprint_sha256"] = compute_window_fingerprint(window_keys, y)
    return result


def check_promotion_targets(baseline_eval: dict, candidate_eval: dict, prefix: int = 8) -> dict:
    """Evaluate v0.7.1 promotion targets vs matched baseline.

    Refuses promotion comparisons across incompatible protocols, training regimes
    (frozen transfer vs HHAR-trained), split manifests, or evaluation window hashes.
    """
    base_targets = {
        "min_hhar_macro_f1_gain": PROMOTION_HHAR_GAIN_TARGET,
        "max_uci_har_macro_f1_regression": PROMOTION_UCIHAR_MAX_REGRESSION,
    }

    def _incompatible(reason: str) -> dict:
        return {
            "prefix_bytes": int(prefix),
            "status": "INCOMPATIBLE_PROTOCOL",
            "reason": reason,
            "hhar_macro_f1_delta": None,
            "uci_har_macro_f1_delta": None,
            "targets": base_targets,
        }

    if bool(baseline_eval.get("trains_on_hhar")) != bool(candidate_eval.get("trains_on_hhar")):
        return _incompatible(
            "cannot compare frozen UCI-HAR-only transfer against an HHAR-trained model"
        )
    if bool(candidate_eval.get("trains_on_hhar")):
        if baseline_eval.get("protocol") != candidate_eval.get("protocol"):
            return _incompatible(
                f"protocol mismatch: {baseline_eval.get('protocol')} vs {candidate_eval.get('protocol')}"
            )
        b_man = baseline_eval.get("split_manifest_sha256")
        c_man = candidate_eval.get("split_manifest_sha256")
        if b_man and c_man and b_man != c_man:
            return _incompatible("split_manifest_sha256 mismatch between HHAR-trained models")

    for ds in ("uci_har", "hhar"):
        b_sha = baseline_eval.get(ds, {}).get("eval_windows_sha256")
        c_sha = candidate_eval.get(ds, {}).get("eval_windows_sha256")
        if b_sha and c_sha and b_sha != c_sha:
            return _incompatible(f"eval_windows_sha256 mismatch on {ds}")

    key = str(prefix)
    b_har = baseline_eval.get("uci_har", {}).get("prefixes", {}).get(key, {}).get("macro_f1")
    c_har = candidate_eval.get("uci_har", {}).get("prefixes", {}).get(key, {}).get("macro_f1")
    b_hhar = baseline_eval.get("hhar", {}).get("prefixes", {}).get(key, {}).get("macro_f1")
    c_hhar = candidate_eval.get("hhar", {}).get("prefixes", {}).get(key, {}).get("macro_f1")

    if None in (b_har, c_har, b_hhar, c_hhar):
        return {
            "prefix_bytes": int(prefix),
            "status": "INCOMPLETE",
            "hhar_macro_f1_delta": None,
            "uci_har_macro_f1_delta": None,
            "targets": base_targets,
        }
    har_delta = float(c_har - b_har)
    hhar_delta = float(c_hhar - b_hhar)
    tol = 1e-12
    passed = (hhar_delta + tol >= PROMOTION_HHAR_GAIN_TARGET) and (har_delta + tol >= -PROMOTION_UCIHAR_MAX_REGRESSION)
    return {
        "prefix_bytes": int(prefix),
        "status": "PASS" if passed else "FAIL",
        "hhar_macro_f1_delta": hhar_delta,
        "uci_har_macro_f1_delta": har_delta,
        "targets": base_targets,
    }


def benchmark_models(
    specs: list[dict],
    uci_har_test: tuple | None = None,
    hhar_eval: dict | None = None,
    baseline_name: str | None = None,
    measure_latency: bool = True,
    latency_samples: int = 100,
    eval_dataset_hashes: dict | None = None,
    forbidden_eval_keys: dict | None = None,
    manifest_sha256: str | None = None,
) -> dict:
    """Benchmark multiple loaded models on identical, leakage-verified evaluation windows.

    `forbidden_eval_keys` may map dataset name ("uci_har" / "hhar") or "all" to sets
    of canonical train/validation window provenance keys that MUST NOT appear in the
    evaluation windows.
    """
    uci_keys = None
    if uci_har_test is not None:
        if len(uci_har_test) == 3:
            xh, yh, uci_keys = uci_har_test
        else:
            xh, yh = uci_har_test
    else:
        xh = yh = None

    hhar_keys = hhar_eval.get("keys") if hhar_eval is not None else None

    if forbidden_eval_keys:
        for scope, bad_set in forbidden_eval_keys.items():
            if scope in ("uci_har", "all") and uci_keys is not None:
                _verify_no_window_overlap(uci_keys, bad_set, f"{scope} train/validation")
            if scope in ("hhar", "all") and hhar_keys is not None:
                _verify_no_window_overlap(hhar_keys, bad_set, f"{scope} train/validation")

    frozen_results = {}
    hhar_trained_results = {}
    all_evals = {}

    for spec in specs:
        name = spec["name"]
        pre_cfg = spec["preprocess_config"]
        _check_dataset_hash_compatibility(spec.get("dataset_hashes") or {}, eval_dataset_hashes or {}, name)
        if spec.get("trains_on_hhar") and manifest_sha256 is not None:
            spec_man = spec.get("split_manifest_sha256")
            if not spec_man or spec_man != manifest_sha256:
                raise ValueError(
                    f"HHAR-trained model {name!r} split_manifest_sha256 ({spec_man}) "
                    f"does not match evaluation manifest ({manifest_sha256})"
                )
        # Enforce per-spec forbidden keys when provided.
        spec_bad = spec.get("forbidden_keys")
        if spec_bad:
            if uci_keys is not None:
                _verify_no_window_overlap(uci_keys, spec_bad, f"{name} train/validation")
            if hhar_keys is not None:
                _verify_no_window_overlap(hhar_keys, spec_bad, f"{name} train/validation")

        entry = {
            "name": name,
            "protocol": spec.get("protocol", "unknown"),
            "trains_on_hhar": bool(spec.get("trains_on_hhar", False)),
            "experiment_type": "hhar_trained" if spec.get("trains_on_hhar", False) else "frozen_uci_har_transfer",
            "checkpoint_path": spec.get("checkpoint_path"),
            "checkpoint_bytes": spec.get("checkpoint_bytes"),
            "preprocess_version": pre_cfg.version,
            "dataset_hashes": spec.get("dataset_hashes") or {},
            "split_manifest_sha256": spec.get("split_manifest_sha256"),
        }
        if xh is not None:
            entry["uci_har"] = evaluate_model_on_windows(
                spec["model"], spec["mean"], spec["std"], pre_cfg,
                xh, yh, n_true_classes=6, class_names=CLASSES,
                measure_latency=measure_latency, latency_samples=latency_samples,
                window_keys=uci_keys,
            )
        if hhar_eval is not None:
            entry["hhar"] = evaluate_model_on_windows(
                spec["model"], spec["mean"], spec["std"], pre_cfg,
                hhar_eval["x"], hhar_eval["y"],
                n_true_classes=5, class_names=HHAR_CLASS_NAMES,
                devices=hhar_eval.get("devices"),
                device_kinds=hhar_eval.get("device_kinds"),
                measure_latency=measure_latency, latency_samples=latency_samples,
                window_keys=hhar_keys,
            )
        all_evals[name] = entry
        if entry["trains_on_hhar"]:
            hhar_trained_results[name] = entry
        else:
            frozen_results[name] = entry

    promotions = {}
    if baseline_name and baseline_name in all_evals:
        base = all_evals[baseline_name]
        for name, cand in all_evals.items():
            if name == baseline_name:
                continue
            promotions[name] = {
                str(d): check_promotion_targets(base, cand, prefix=d) for d in DIMS
            }

    return {
        "schema_version": 2,
        "aerion_version": "0.7.1",
        "baseline_name": baseline_name,
        "manifest_sha256": manifest_sha256,
        "dataset_hashes": dict(eval_dataset_hashes or {}),
        "separation_note": (
            "frozen_transfer_results contains ONLY models trained without HHAR data. "
            "hhar_trained_results contains models trained on HHAR splits evaluated strictly "
            "on their manifest-bound held-out test windows; never compare directly as zero-shot transfer."
        ),
        "frozen_transfer_results": frozen_results,
        "hhar_trained_results": hhar_trained_results,
        "promotion_checks": promotions,
    }


def _load_spec(label_and_path: str) -> dict:
    if "=" in label_and_path:
        name, raw_path = label_and_path.split("=", 1)
    else:
        raw_path = label_and_path
        name = Path(raw_path).parent.name
    path = Path(raw_path)
    model, mean, std, meta = Encoder.load_with_metadata(path)
    pre_cfg = PreprocessConfig.from_dict(meta.get("preprocess_config"))
    return {
        "name": name,
        "model": model,
        "mean": mean,
        "std": std,
        "preprocess_config": pre_cfg,
        "trains_on_hhar": bool(meta.get("trains_on_hhar", False)),
        "protocol": meta.get("protocol", "v0.6_baseline" if not meta else "unknown"),
        "dataset_hashes": meta.get("dataset_hashes") or {},
        "split_manifest_sha256": meta.get("split_manifest_sha256"),
        "checkpoint_path": str(path),
        "checkpoint_bytes": int(path.stat().st_size),
    }


def main():
    p = argparse.ArgumentParser(description="Manifest-bound benchmark for AERION baseline and v0.7.1 models.")
    p.add_argument("--model", action="append", required=True, help="NAME=PATH/to/encoder.npz (repeatable).")
    p.add_argument("--baseline", default=None, help="Model name to use as matched baseline for promotion check.")
    p.add_argument("--uci-har", default=None, help="Path to official UCI HAR zip archive.")
    p.add_argument("--hhar", default=None, help="Path to HHAR Activity recognition exp.zip.")
    p.add_argument("--manifest", default=None, help="Path to split_manifest.json (REQUIRED for HHAR-trained models).")
    p.add_argument("--assignments", default=None, help="Optional path to split_assignments.npz (defaults beside manifest).")
    p.add_argument("--output", required=True, help="Destination JSON file.")
    p.add_argument("--latency-samples", type=int, default=100)
    p.add_argument("--no-latency", action="store_true")
    a = p.parse_args()

    specs = [_load_spec(m) for m in a.model]
    any_hhar_trained = any(s["trains_on_hhar"] for s in specs)
    if any_hhar_trained and not a.manifest:
        p.error(
            "--manifest is REQUIRED whenever evaluating any HHAR-trained model; "
            "evaluating all HHAR windows would leak training data."
        )

    dataset_hashes = {}
    uci_train = uci_test = None
    hhar_ds = None
    if a.uci_har:
        uci_train, uci_test, digest = load_har(a.uci_har)
        dataset_hashes["UCI_HAR"] = digest
    if a.hhar:
        hhar_ds = load_hhar(a.hhar)
        dataset_hashes["HHAR"] = hhar_ds.sha256

    if uci_test is None and hhar_ds is None:
        p.error("provide at least one of --uci-har or --hhar")

    manifest_sha = None
    forbidden_eval_keys = None
    if a.manifest:
        manifest = load_verified_manifest(a.manifest, expected_dataset_hashes=dataset_hashes)
        manifest_sha = manifest["manifest_sha256"]
        assign_path = Path(a.assignments) if a.assignments else Path(a.manifest).with_name("split_assignments.npz")
        if not assign_path.exists():
            raise FileNotFoundError(f"split assignments required beside manifest: {assign_path}")
        selected = select_manifest_test_windows(
            manifest,
            assign_path,
            uci_har_train=uci_train,
            uci_har_test=uci_test,
            hhar_ds=hhar_ds,
        )
        uci_eval = selected["uci_har_test"]
        hhar_eval = selected["hhar_eval"]
        forbidden_eval_keys = {"all": selected["train_keys"] | selected["validation_keys"]}
    else:
        # Frozen UCI-HAR-only transfer: no HHAR-trained model allowed (checked above).
        uci_eval = (uci_test[0], uci_test[1]) if uci_test is not None else None
        hhar_eval = (
            {
                "x": hhar_ds.x,
                "y": hhar_ds.y,
                "devices": hhar_ds.devices,
                "device_kinds": hhar_ds.device_kinds,
            }
            if hhar_ds is not None
            else None
        )

    report = benchmark_models(
        specs,
        uci_har_test=uci_eval,
        hhar_eval=hhar_eval,
        baseline_name=a.baseline,
        measure_latency=not a.no_latency,
        latency_samples=a.latency_samples,
        eval_dataset_hashes=dataset_hashes,
        forbidden_eval_keys=forbidden_eval_keys,
        manifest_sha256=manifest_sha,
    )
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
