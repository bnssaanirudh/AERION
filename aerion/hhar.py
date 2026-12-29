"""HHAR loader with provenance tracking and frozen-model transfer evaluation.

Run with pandas installed when reading Activity recognition exp.zip.
"""
import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import tempfile
import zipfile
import numpy as np
from .data import features
from .model import Encoder, DIMS

LABELS = {"walk":0, "stairsup":1, "stairsdown":2, "sit":3, "stand":4}
HASH = "d4c0c53b195b523859bf71f5a349d164c7a604a321ff6b0972fbed6e03b46582"
SAMPLE_PERIOD_NS = 2e7
G_TO_MPS2 = 9.80665


@dataclass
class HHARDataset:
    """In-memory HHAR windows with full subject, device, activity and window provenance."""
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    devices: np.ndarray
    device_kinds: np.ndarray
    activities: np.ndarray
    provenance: list
    sha256: str
    labels: dict

    def __len__(self):
        return len(self.y)


def windows_with_meta(a, g):
    """Yield (data, meta_list) per contiguous segment while retaining window timestamps."""
    # Work relative to a common origin to retain sub-millisecond precision.
    a, g = [x[np.unique(x[:,0], return_index=True)[1]] for x in (a,g)]
    start, stop = max(a[0,0],g[0,0]), min(a[-1,0],g[-1,0])
    if stop <= start:
        return
    # Split at gaps in either sensor before interpolating.
    cuts = np.unique(np.concatenate([x[1:,0][np.diff(x[:,0]) > 1e8] for x in (a,g)]))
    seg_idx = 0
    for lo, hi in zip([start,*cuts], [*cuts,stop+1]):
        parts = [x[(x[:,0]>=lo)&(x[:,0]<hi)] for x in (a,g)]
        if min(map(len,parts)) < 2:
            continue
        origin = max(x[0,0] for x in parts)
        end = min(x[-1,0] for x in parts)
        count = int((end-origin)/SAMPLE_PERIOD_NS+1)//128
        if count <= 0:
            continue
        ticks = np.arange(count*128)*SAMPLE_PERIOD_NS
        data = np.stack([np.interp(ticks,x[:,0]-origin,x[:,j]) for x in parts for j in (1,2,3)])
        data[:3] /= G_TO_MPS2
        arr = data.reshape(6,count,128).transpose(1,0,2).astype(np.float32)
        if not np.isfinite(arr).all():
            raise ValueError("non-finite interpolated HHAR window")
        metas = [
            {
                "segment_index": seg_idx,
                "window_index_in_segment": i,
                "start_time_ns": int(round(origin + i * 128 * SAMPLE_PERIOD_NS)),
                "end_time_ns": int(round(origin + ((i + 1) * 128 - 1) * SAMPLE_PERIOD_NS)),
                "sample_count": 128,
                "sample_rate_hz": 50.0,
                "acc_raw_samples": int(len(parts[0])),
                "gyro_raw_samples": int(len(parts[1])),
            }
            for i in range(count)
        ]
        yield arr, metas
        seg_idx += 1


def windows(a, g):
    for arr, _ in windows_with_meta(a, g):
        yield arr


def _sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as src:
        for block in iter(lambda: src.read(1048576), b""):
            digest.update(block)
    return digest.hexdigest()


def build_hhar_dataset(stream_records, sha256="unknown", labels=None):
    """Build an HHARDataset from iterable (kind, user, device, activity, acc, gyro) tuples."""
    label_map = dict(LABELS if labels is None else labels)
    x_chunks, y_list, subj_list, dev_list, kind_list, act_list, prov_list = [], [], [], [], [], [], []
    global_id = 0
    for kind, user, device, activity, acc, gyro in stream_records:
        if activity not in label_map:
            continue
        label_id = int(label_map[activity])
        for arr, metas in windows_with_meta(acc, gyro):
            n = len(arr)
            x_chunks.append(arr)
            y_list.extend([label_id] * n)
            subj_list.extend([str(user)] * n)
            dev_list.extend([str(device)] * n)
            kind_list.extend([str(kind)] * n)
            act_list.extend([str(activity)] * n)
            for m in metas:
                rec = dict(m)
                rec.update({
                    "window_id": global_id,
                    "dataset": "HHAR",
                    "dataset_sha256": sha256,
                    "device_kind": str(kind),
                    "subject": str(user),
                    "device": str(device),
                    "activity": str(activity),
                    "label_id": label_id,
                })
                prov_list.append(rec)
                global_id += 1
    if not x_chunks:
        empty_x = np.zeros((0, 6, 128), dtype=np.float32)
        return HHARDataset(
            x=empty_x,
            y=np.zeros((0,), dtype=np.int64),
            subjects=np.array([], dtype=object),
            devices=np.array([], dtype=object),
            device_kinds=np.array([], dtype=object),
            activities=np.array([], dtype=object),
            provenance=[],
            sha256=sha256,
            labels=label_map,
        )
    x = np.concatenate(x_chunks, axis=0).astype(np.float32)
    return HHARDataset(
        x=x,
        y=np.asarray(y_list, dtype=np.int64),
        subjects=np.asarray(subj_list, dtype=object),
        devices=np.asarray(dev_list, dtype=object),
        device_kinds=np.asarray(kind_list, dtype=object),
        activities=np.asarray(act_list, dtype=object),
        provenance=prov_list,
        sha256=sha256,
        labels=label_map,
    )


def load_hhar(activity_zip, verify_hash=True, kinds=("Watch", "Phones")):
    """Load HHAR windows and full provenance from Activity recognition exp.zip."""
    digest = _sha256_file(activity_zip)
    if verify_hash and digest != HASH:
        raise ValueError("expected Activity recognition exp.zip")

    def iter_records():
        with zipfile.ZipFile(activity_zip) as z:
            for kind in kinds:
                with tempfile.TemporaryDirectory() as temp:
                    folder = Path(temp)
                    sensors = ("accelerometer", "gyroscope")
                    keys = set.intersection(*(stage(z, kind, s, folder) for s in sensors))
                    for key in sorted(keys):
                        user, device, label = key
                        arrays = [np.fromfile(folder / ("_".join(key) + s)).reshape(-1, 4) for s in sensors]
                        yield (kind, user, device, label, arrays[0], arrays[1])

    return build_hhar_dataset(iter_records(), sha256=digest, labels=LABELS)


def stage(z, kind, sensor, folder):
    import pandas as pd
    keys = set()
    with z.open(f"Activity recognition exp/{kind}_{sensor}.csv") as src:
        for df in pd.read_csv(src, chunksize=250000, usecols=["Creation_Time","x","y","z","User","Device","gt"]):
            for key, group in df[df["gt"].isin(LABELS)].groupby(["User","Device","gt"]):
                if not all(s.replace("_","").isalnum() for s in key):
                    raise ValueError("unexpected metadata")
                keys.add(key)
                with (folder/("_".join(key)+sensor)).open("ab") as f:
                    group[["Creation_Time","x","y","z"]].dropna().to_numpy(dtype="float64").tofile(f)
    return keys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("activity_zip")
    parser.add_argument("--output", default="evidence/hhar.json")
    args = parser.parse_args()
    digest = _sha256_file(args.activity_zip)
    if digest != HASH:
        raise ValueError("expected Activity recognition exp.zip")
    model, mean, std = Encoder.load("evidence/encoder.npz")
    scores = {}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.activity_zip) as z:
        for kind in ("Watch","Phones"):
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                sensors = ("accelerometer","gyroscope")
                keys = set.intersection(*(stage(z,kind,s,folder) for s in sensors))
                for key in sorted(keys):
                    user, device, label = key
                    arrays = [np.fromfile(folder/("_".join(key)+s)).reshape(-1,4) for s in sensors]
                    for x in windows(*arrays):
                        q = model.encode(np.clip((features(x)-mean)/std,-10,10))
                        for d in DIMS:
                            pred = model.predict_latent(q[:,:d]).argmax(1)
                            matrix = scores.setdefault((kind,device,d), np.zeros((5,6),int))
                            matrix[LABELS[label]] += np.bincount(pred,minlength=6)
            rows = [dict(kind=k,device=dev,prefix=d,n=int(m.sum()),accuracy=float(m.trace()/m.sum()),
                         matrix=m.tolist()) for (k,dev,d),m in sorted(scores.items())]
            out_path.write_text(json.dumps(dict(hash=HASH,labels=LABELS,results=rows),indent=1)+"\n")
            print(kind,len(rows),flush=True)


if __name__ == "__main__":
    main()
