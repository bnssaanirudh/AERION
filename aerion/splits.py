"""Reproducible subject-disjoint splits and held-out-device evaluation protocols.

Guarantees and verifies zero subject overlap across train/validation/test splits,
zero held-out device leakage in device-holdout protocols, and zero duplicate
window provenance across partitions. Records per-split window fingerprints and
exact provenance assignments for manifest-bound, leakage-free benchmarking.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np
from .data import CLASSES, split_subjects as ucihar_split_subjects
from .hhar import HHARDataset, LABELS as HHAR_LABELS

SPLIT_NAMES = ("train", "validation", "test")
SCHEMA_VERSION = 2


@dataclass
class SplitBundle:
    """In-memory split tensors + provenance + manifest."""
    name: str
    protocol: str
    partitions: dict  # split_name -> dict(x, y, subjects, devices, device_kinds, provenance)
    manifest: dict


def _class_counts(y: np.ndarray, n_classes: int = 6) -> dict:
    return {str(c): int(np.sum(y == c)) for c in range(n_classes) if np.any(y == c)}


def canonical_provenance_key(rec: dict) -> str:
    """Return a deterministic string key uniquely identifying one sensor window."""
    ds = str(rec.get("dataset", ""))
    subj = str(rec.get("subject", ""))
    dev = str(rec.get("device", ""))
    act = str(rec.get("activity", rec.get("label_id", "")))
    if ds == "HHAR":
        return "|".join([
            ds,
            str(rec.get("device_kind", "")),
            subj,
            dev,
            act,
            str(rec.get("start_time_ns", "")),
            str(rec.get("end_time_ns", "")),
        ])
    # UCI HAR: include official split tag + local window index when available.
    return "|".join([
        ds,
        str(rec.get("official_split", "")),
        subj,
        dev,
        act,
        str(rec.get("window_id", "")),
    ])


def _provenance_keys(part: dict) -> set:
    prov = part.get("provenance")
    if not prov:
        return set()
    return {canonical_provenance_key(rec) for rec in prov}


def provenance_key_list(part: dict) -> list[str]:
    prov = part.get("provenance") or []
    return [canonical_provenance_key(rec) for rec in prov]


def compute_tensor_sha256(x: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(x, dtype=np.float32).tobytes())
    h.update(np.asarray(y, dtype=np.int64).tobytes())
    return h.hexdigest()


def compute_window_fingerprint(keys: list[str], y: np.ndarray | None = None) -> str:
    h = hashlib.sha256()
    if y is None:
        items = sorted(keys)
    else:
        items = sorted(f"{k}|{int(lbl)}" for k, lbl in zip(keys, y))
    for item in items:
        h.update(item.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def compute_manifest_sha256(manifest: dict) -> str:
    body = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def verify_split_no_leakage(
    partitions: dict,
    holdout_devices=None,
    require_disjoint_subjects: bool = True,
) -> dict:
    """Assert zero leakage across train/validation/test splits and return report."""
    for name in SPLIT_NAMES:
        if name not in partitions:
            raise ValueError(f"missing split {name!r}")

    subj_sets = {name: set(map(str, np.unique(partitions[name]["subjects"]))) for name in SPLIT_NAMES}
    subj_overlaps = {}
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            inter = sorted(subj_sets[a] & subj_sets[b])
            if inter:
                subj_overlaps[f"{a}__{b}"] = inter
                if require_disjoint_subjects:
                    raise ValueError(f"subject leakage between {a} and {b}: {inter}")

    dev_sets = {}
    for name in SPLIT_NAMES:
        devs = partitions[name].get("devices")
        dev_sets[name] = set(map(str, np.unique(devs))) if devs is not None and len(devs) else set()

    holdout_leak = {}
    if holdout_devices is not None:
        holdout_set = set(map(str, holdout_devices))
        for train_split in ("train", "validation"):
            inter = sorted(dev_sets[train_split] & holdout_set)
            if inter:
                holdout_leak[train_split] = inter
                raise ValueError(f"held-out device leaked into {train_split}: {inter}")

    prov_overlaps = {}
    prov_sets = {name: _provenance_keys(partitions[name]) for name in SPLIT_NAMES}
    for i, a in enumerate(SPLIT_NAMES):
        for b in SPLIT_NAMES[i + 1:]:
            if prov_sets[a] and prov_sets[b]:
                inter = prov_sets[a] & prov_sets[b]
                if inter:
                    prov_overlaps[f"{a}__{b}"] = len(inter)
                    raise ValueError(f"duplicate window provenance between {a} and {b}: {len(inter)} windows")

    return {
        "require_disjoint_subjects": bool(require_disjoint_subjects),
        "subject_overlaps": subj_overlaps,
        "holdout_device_leaks": holdout_leak,
        "provenance_overlaps": prov_overlaps,
        "passed": True,
    }


def _dataset_slice_stats(part: dict) -> dict:
    """Compute per-dataset counts and fingerprints inside a split partition."""
    prov = part.get("provenance") or []
    y = np.asarray(part["y"], dtype=np.int64)
    x = np.asarray(part["x"], dtype=np.float32)
    by_ds = {}
    for idx, rec in enumerate(prov):
        ds = str(rec.get("dataset", "unknown"))
        by_ds.setdefault(ds, []).append(idx)
    out = {}
    for ds, idxs in sorted(by_ds.items()):
        arr_i = np.asarray(idxs, dtype=int)
        ds_keys = [canonical_provenance_key(prov[i]) for i in idxs]
        out[ds] = {
            "windows": int(len(idxs)),
            "window_fingerprint_sha256": compute_window_fingerprint(ds_keys, y[arr_i]),
            "tensor_sha256": compute_tensor_sha256(x[arr_i], y[arr_i]),
        }
    return out


def _manifest_summary(name, protocol, seed, dataset_hashes, partitions, leakage_report, extra=None) -> dict:
    splits_meta = {}
    for split in SPLIT_NAMES:
        p = partitions[split]
        devs = p.get("devices")
        dev_counts = {}
        if devs is not None and len(devs):
            vals, cnts = np.unique(np.asarray(devs, dtype=object), return_counts=True)
            dev_counts = {str(v): int(c) for v, c in zip(vals, cnts)}
        keys = provenance_key_list(p)
        splits_meta[split] = {
            "windows": int(len(p["y"])),
            "subjects": sorted(set(map(str, np.unique(p["subjects"])))),
            "devices": dev_counts,
            "class_counts": _class_counts(p["y"]),
            "window_fingerprint_sha256": compute_window_fingerprint(keys, p["y"]),
            "tensor_sha256": compute_tensor_sha256(p["x"], p["y"]),
            "by_dataset": _dataset_slice_stats(p),
        }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "name": name,
        "protocol": protocol,
        "seed": int(seed),
        "dataset_hashes": dict(dataset_hashes),
        "splits": splits_meta,
        "leakage_check": leakage_report,
    }
    if extra:
        manifest.update(extra)
    manifest["manifest_sha256"] = compute_manifest_sha256(manifest)
    return manifest


def save_manifest(manifest: dict, path):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def save_split_assignments(bundle: SplitBundle, path):
    """Persist exact canonical provenance keys per split (no pickle required)."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for split in SPLIT_NAMES:
        p = bundle.partitions[split]
        keys = provenance_key_list(p)
        # Store as fixed-width Unicode numpy array (pickle-free).
        arrays[f"{split}_keys"] = np.asarray(keys, dtype="U")
        arrays[f"{split}_y"] = np.asarray(p["y"], dtype=np.int64)
        arrays[f"{split}_subjects"] = np.asarray(p["subjects"], dtype="U")
        arrays[f"{split}_devices"] = np.asarray(p["devices"], dtype="U")
        arrays[f"{split}_device_kinds"] = np.asarray(p["device_kinds"], dtype="U")
    np.savez_compressed(dest, **arrays)
    return dest


def load_split_assignments(path) -> dict:
    """Load canonical per-split provenance arrays saved by save_split_assignments."""
    with np.load(path, allow_pickle=False) as z:
        out = {}
        for split in SPLIT_NAMES:
            out[split] = {
                "keys": z[f"{split}_keys"].astype(str).tolist(),
                "y": z[f"{split}_y"].astype(np.int64),
                "subjects": z[f"{split}_subjects"].astype(str),
                "devices": z[f"{split}_devices"].astype(str),
                "device_kinds": z[f"{split}_device_kinds"].astype(str),
            }
        return out


def split_ucihar_bundle(train, test, digest: str, seed: int = 2026, n_val: int = 5) -> SplitBundle:
    """Create the exact v0.6 subject-disjoint UCI HAR split with provenance and manifest."""
    groups = ucihar_split_subjects(train, test, seed=seed, n_val=n_val)
    # Track original official-split row indices so manifest-bound reload matches uniquely.
    train_subjects_all = train[2]
    val_subject_set = set(np.unique(groups[1][2]).tolist())
    val_mask = np.isin(train_subjects_all, list(val_subject_set))
    orig_indices = {
        "train": np.flatnonzero(~val_mask),
        "validation": np.flatnonzero(val_mask),
        "test": np.arange(len(test[1])),
    }
    official_names = {"train": "official_train", "validation": "official_train", "test": "official_test"}

    partitions = {}
    for name, (x, y, subj) in zip(SPLIT_NAMES, groups):
        ns_subj = np.asarray([f"ucihar:{int(s)}" for s in subj], dtype=object)
        devs = np.full(len(y), "ucihar_s2", dtype=object)
        kinds = np.full(len(y), "Phones", dtype=object)
        orig_idx = orig_indices[name]
        prov = [
            {
                "window_id": int(orig_idx[i]),
                "dataset": "UCI_HAR",
                "official_split": official_names[name],
                "dataset_sha256": digest,
                "subject": f"ucihar:{int(s)}",
                "device": "ucihar_s2",
                "device_kind": "Phones",
                "activity": CLASSES[int(lbl)],
                "label_id": int(lbl),
                "start_time_ns": None,
                "end_time_ns": None,
            }
            for i, (s, lbl) in enumerate(zip(subj, y))
        ]
        partitions[name] = {
            "x": x.astype(np.float32),
            "y": y.astype(np.int64),
            "subjects": ns_subj,
            "devices": devs,
            "device_kinds": kinds,
            "provenance": prov,
        }
    leakage = verify_split_no_leakage(partitions, require_disjoint_subjects=True)
    manifest = _manifest_summary(
        name="uci_har_subject_disjoint",
        protocol="subject_disjoint",
        seed=seed,
        dataset_hashes={"UCI_HAR": digest},
        partitions=partitions,
        leakage_report=leakage,
        extra={
            "n_val_subjects": int(n_val),
            "classes": CLASSES,
            "trains_on_hhar": False,
        },
    )
    return SplitBundle("uci_har_subject_disjoint", "subject_disjoint", partitions, manifest)


def _slice_hhar(ds: HHARDataset, mask: np.ndarray, namespace_subjects: bool = True) -> dict:
    idx = np.flatnonzero(mask)
    subjs = np.asarray(
        [f"hhar:{ds.subjects[i]}" if namespace_subjects else str(ds.subjects[i]) for i in idx],
        dtype=object,
    )
    prov = []
    for i in idx:
        rec = dict(ds.provenance[i]) if i < len(ds.provenance) else {}
        if namespace_subjects and "subject" in rec:
            rec["subject"] = f"hhar:{rec['subject']}"
        prov.append(rec)
    return {
        "x": ds.x[idx].astype(np.float32),
        "y": ds.y[idx].astype(np.int64),
        "subjects": subjs,
        "devices": np.asarray(ds.devices[idx], dtype=object),
        "device_kinds": np.asarray(ds.device_kinds[idx], dtype=object),
        "provenance": prov,
    }


def split_hhar_subjects(
    ds: HHARDataset,
    seed: int = 2026,
    n_val: int = 2,
    n_test: int = 2,
    require_all_classes: bool = False,
) -> SplitBundle:
    """Subject-disjoint train/validation/test split over HHAR."""
    subjects = np.sort(np.unique(np.asarray(ds.subjects, dtype=object)).astype(str))
    if n_val <= 0 or n_test <= 0 or n_val + n_test >= len(subjects):
        raise ValueError(
            f"invalid split sizes n_val={n_val}, n_test={n_test} for {len(subjects)} subjects"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(subjects)
    test_subj = sorted(perm[:n_test].tolist())
    val_subj = sorted(perm[n_test:n_test + n_val].tolist())
    train_subj = sorted(perm[n_test + n_val:].tolist())

    all_subj = np.asarray(ds.subjects, dtype=str)
    partitions = {
        "train": _slice_hhar(ds, np.isin(all_subj, train_subj)),
        "validation": _slice_hhar(ds, np.isin(all_subj, val_subj)),
        "test": _slice_hhar(ds, np.isin(all_subj, test_subj)),
    }
    if require_all_classes:
        expected = set(HHAR_LABELS.values())
        for split in SPLIT_NAMES:
            if set(partitions[split]["y"].tolist()) != expected:
                raise ValueError(f"missing HHAR activity class in {split} split")

    leakage = verify_split_no_leakage(partitions, require_disjoint_subjects=True)
    manifest = _manifest_summary(
        name="hhar_subject_disjoint",
        protocol="subject_disjoint",
        seed=seed,
        dataset_hashes={"HHAR": ds.sha256},
        partitions=partitions,
        leakage_report=leakage,
        extra={
            "n_val_subjects": int(n_val),
            "n_test_subjects": int(n_test),
            "labels": HHAR_LABELS,
            "trains_on_hhar": True,
        },
    )
    return SplitBundle("hhar_subject_disjoint", "subject_disjoint", partitions, manifest)


def split_hhar_devices(
    ds: HHARDataset,
    holdout_devices,
    seed: int = 2026,
    n_val_subjects: int = 2,
    disjoint_subjects: bool = True,
) -> SplitBundle:
    """Held-out-device evaluation protocol over HHAR.

    Held-out devices are strictly absent from train and validation. When
    `disjoint_subjects=True` (default), validation and test subjects are also
    strictly disjoint from training subjects (double-disjoint holdout).
    """
    holdout = sorted(set(map(str, holdout_devices)))
    if not holdout:
        raise ValueError("holdout_devices must be non-empty")
    all_devs = np.asarray(ds.devices, dtype=str)
    available = set(all_devs.tolist())
    missing = sorted(set(holdout) - available)
    if missing:
        raise ValueError(f"holdout devices not present in dataset: {missing}")

    is_holdout = np.isin(all_devs, holdout)
    non_holdout = ~is_holdout
    if not np.any(non_holdout):
        raise ValueError("no training devices left after holdout")

    all_subj = np.asarray(ds.subjects, dtype=str)
    if disjoint_subjects:
        subjects_all = np.sort(np.unique(all_subj))
        if n_val_subjects <= 0 or n_val_subjects >= len(subjects_all):
            raise ValueError(f"invalid n_val_subjects={n_val_subjects} for {len(subjects_all)} subjects")
        rng = np.random.default_rng(seed)
        holdout_subj = np.sort(np.unique(all_subj[is_holdout]))
        n_test_subj = max(1, min(len(holdout_subj), max(1, len(subjects_all) - n_val_subjects - 4)))
        # Ensure at least 2 test subjects when enough subjects exist so test coverage is broad.
        if len(holdout_subj) >= 2 and len(subjects_all) - n_val_subjects - 2 >= 2:
            n_test_subj = max(2, n_test_subj)
        test_subj = set(rng.choice(holdout_subj, size=n_test_subj, replace=False).tolist())
        remaining = [s for s in subjects_all.tolist() if s not in test_subj]
        if len(remaining) <= n_val_subjects:
            raise ValueError("not enough subjects remaining for disjoint train/val/test device holdout")
        val_subj = set(rng.choice(np.asarray(remaining), size=n_val_subjects, replace=False).tolist())
        train_subj = set(remaining) - val_subj

        train_mask = non_holdout & np.isin(all_subj, list(train_subj))
        val_mask = non_holdout & np.isin(all_subj, list(val_subj))
        test_mask = is_holdout & np.isin(all_subj, list(test_subj))
    else:
        non_holdout_subj = np.sort(np.unique(all_subj[non_holdout]))
        if n_val_subjects <= 0 or n_val_subjects >= len(non_holdout_subj):
            raise ValueError(
                f"invalid n_val_subjects={n_val_subjects} for {len(non_holdout_subj)} non-holdout subjects"
            )
        rng = np.random.default_rng(seed)
        val_subj = set(rng.choice(non_holdout_subj, size=n_val_subjects, replace=False).tolist())
        train_mask = non_holdout & ~np.isin(all_subj, list(val_subj))
        val_mask = non_holdout & np.isin(all_subj, list(val_subj))
        test_mask = is_holdout

    partitions = {
        "train": _slice_hhar(ds, train_mask),
        "validation": _slice_hhar(ds, val_mask),
        "test": _slice_hhar(ds, test_mask),
    }
    for split in SPLIT_NAMES:
        if len(partitions[split]["y"]) == 0:
            raise ValueError(f"empty {split} partition in device holdout")

    leakage = verify_split_no_leakage(
        partitions,
        holdout_devices=holdout,
        require_disjoint_subjects=disjoint_subjects,
    )
    manifest = _manifest_summary(
        name="hhar_device_holdout",
        protocol="device_holdout",
        seed=seed,
        dataset_hashes={"HHAR": ds.sha256},
        partitions=partitions,
        leakage_report=leakage,
        extra={
            "holdout_devices": holdout,
            "disjoint_subjects": bool(disjoint_subjects),
            "n_val_subjects": int(n_val_subjects),
            "labels": HHAR_LABELS,
            "trains_on_hhar": True,
        },
    )
    return SplitBundle("hhar_device_holdout", "device_holdout", partitions, manifest)


def combine_bundles(ucihar_bundle: SplitBundle, hhar_bundle: SplitBundle, name: str = "combined_ucihar_hhar") -> SplitBundle:
    """Concatenate subject-disjoint UCI HAR and HHAR bundles without subject leakage."""
    partitions = {}
    for split in SPLIT_NAMES:
        a = ucihar_bundle.partitions[split]
        b = hhar_bundle.partitions[split]
        partitions[split] = {
            "x": np.concatenate([a["x"], b["x"]], axis=0).astype(np.float32),
            "y": np.concatenate([a["y"], b["y"]], axis=0).astype(np.int64),
            "subjects": np.concatenate([a["subjects"], b["subjects"]], axis=0),
            "devices": np.concatenate([a["devices"], b["devices"]], axis=0),
            "device_kinds": np.concatenate([a["device_kinds"], b["device_kinds"]], axis=0),
            "provenance": list(a["provenance"]) + list(b["provenance"]),
        }
    holdout = hhar_bundle.manifest.get("holdout_devices")
    disjoint_subjects = hhar_bundle.manifest.get("disjoint_subjects", True)
    leakage = verify_split_no_leakage(
        partitions,
        holdout_devices=holdout,
        require_disjoint_subjects=disjoint_subjects,
    )
    hashes = {}
    hashes.update(ucihar_bundle.manifest.get("dataset_hashes", {}))
    hashes.update(hhar_bundle.manifest.get("dataset_hashes", {}))
    manifest = _manifest_summary(
        name=name,
        protocol=f"combined_{hhar_bundle.protocol}",
        seed=ucihar_bundle.manifest["seed"],
        dataset_hashes=hashes,
        partitions=partitions,
        leakage_report=leakage,
        extra={
            "trains_on_hhar": True,
            "holdout_devices": holdout,
            "disjoint_subjects": bool(disjoint_subjects),
            "source_manifests": [
                ucihar_bundle.manifest["manifest_sha256"],
                hhar_bundle.manifest["manifest_sha256"],
            ],
        },
    )
    return SplitBundle(name, manifest["protocol"], partitions, manifest)
