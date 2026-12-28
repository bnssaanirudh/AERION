"""Frozen-model transfer to HHAR. Run with pandas installed."""
import argparse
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


def windows(a, g):
    # Work relative to a common origin to retain sub-millisecond precision.
    a, g = [x[np.unique(x[:,0], return_index=True)[1]] for x in (a,g)]
    start, stop = max(a[0,0],g[0,0]), min(a[-1,0],g[-1,0])
    if stop <= start:
        return
    # Split at gaps in either sensor before interpolating.
    cuts = np.unique(np.concatenate([x[1:,0][np.diff(x[:,0]) > 1e8] for x in (a,g)]))
    for lo, hi in zip([start,*cuts], [*cuts,stop+1]):
        parts = [x[(x[:,0]>=lo)&(x[:,0]<hi)] for x in (a,g)]
        if min(map(len,parts)) < 2:
            continue
        origin = max(x[0,0] for x in parts)
        end = min(x[-1,0] for x in parts)
        count = int((end-origin)/2e7+1)//128
        if count <= 0:
            continue
        ticks = np.arange(count*128)*2e7
        data = np.stack([np.interp(ticks,x[:,0]-origin,x[:,j]) for x in parts for j in (1,2,3)])
        data[:3] /= 9.80665
        yield data.reshape(6,count,128).transpose(1,0,2).astype(np.float32)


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
    args = parser.parse_args()
    with open(args.activity_zip,"rb") as src:
        digest = hashlib.sha256()
        for block in iter(lambda:src.read(1048576),b""):
            digest.update(block)
        if digest.hexdigest()!=HASH:
            raise ValueError("expected Activity recognition exp.zip")
    model, mean, std = Encoder.load("evidence/encoder.npz")
    scores = {}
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
            Path("evidence/hhar.json").write_text(json.dumps(dict(hash=HASH,labels=LABELS,results=rows),indent=1)+"\n")
            print(kind,len(rows),flush=True)


if __name__ == "__main__":
    main()
