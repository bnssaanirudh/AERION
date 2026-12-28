"""Official UCI HAR archive reader; no extraction to disk is required."""
import hashlib
import io
import json
import zipfile
from pathlib import Path
import numpy as np

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
DOI = "10.24432/C54S4K"
AXES = [f"{kind}_{axis}" for kind in ("total_acc","body_gyro") for axis in "xyz"]
CLASSES = ["walking","upstairs","downstairs","sitting","standing","laying"]

def load_har(path):
    path=Path(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    with zipfile.ZipFile(path) as outer:
        names=outer.namelist()
        inner=[n for n in names if n.lower().endswith("uci har dataset.zip")]
        if inner:
            with zipfile.ZipFile(io.BytesIO(outer.read(inner[0]))) as z:
                train,test=_read(z,"train"),_read(z,"test")
        else:
            train,test=_read(outer,"train"),_read(outer,"test")
    if set(train[2]) & set(test[2]):
        raise ValueError("official train/test subjects overlap")
    return train,test,digest

def _read(z,split):
    names=z.namelist()
    def array(suffix,dtype):
        matches=[n for n in names if n.endswith("/"+suffix) or n==suffix]
        if len(matches)!=1:
            raise ValueError(f"missing or ambiguous {suffix}: {matches}")
        return np.loadtxt(io.BytesIO(z.read(matches[0])),dtype=dtype)
    x=np.stack([array(f"{split}/Inertial Signals/{a}_{split}.txt",np.float32) for a in AXES],axis=1)
    y=array(f"{split}/y_{split}.txt",np.int64).reshape(-1)-1
    subjects=array(f"{split}/subject_{split}.txt",np.int64).reshape(-1)
    if x.shape!=(len(y),6,128) or len(subjects)!=len(y) or not np.isfinite(x).all() or not np.isin(y,np.arange(6)).all():
        raise ValueError("unexpected dataset contents")
    return x,y,subjects

def split_subjects(train,test,seed=2026,n_val=5):
    subjects=np.unique(train[2])
    if not 0<n_val<len(subjects):
        raise ValueError("invalid validation count")
    valid=np.sort(np.random.default_rng(seed).choice(subjects,n_val,replace=False))
    mask=np.isin(train[2],valid)
    groups=tuple(tuple(a[m] for a in train) for m in (~mask,mask))+(test,)
    sets=[set(g[2]) for g in groups]
    if any(sets[i]&sets[j] for i in range(3) for j in range(i)):
        raise ValueError("subject leakage")
    if any(set(g[1])!=set(range(6)) for g in groups):
        raise ValueError("missing activity class")
    return groups

def features(x):
    """Temporal pooling + statistics + frequency energy on 128-sample windows."""
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=3 or x.shape[1:]!=(6,128):
        raise ValueError("expected N x 6 x 128")
    bins=x.reshape(-1,6,16,8)
    centered=x-x.mean(axis=-1,keepdims=True)
    mag=np.abs(np.fft.rfft(centered,axis=-1))**2/128**2
    bands=np.stack([np.log1p(mag[...,a:b].sum(-1)) for a,b in [(1,3),(3,6),(6,12),(12,24),(24,48),(48,65)]],axis=-1)
    stats=np.stack([x.mean(-1),x.std(-1),x.min(-1),x.max(-1),
                    np.sqrt(np.mean(np.diff(x,axis=-1)**2,axis=-1))],axis=-1)
    return np.concatenate([bins.mean(-1),bins.std(-1),stats,bands],axis=-1).reshape(len(x),-1).astype(np.float32)
