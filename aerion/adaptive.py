"""Validation-selected confidence routing with single-frame prefix packing.

Only the sender computes confidence. The receiver infers independently from the
payload; no receiver feedback, link measurement or confidence calibration assumed.
"""
from dataclasses import dataclass
from itertools import product
import numpy as np
from .model import DIMS, macro_f1
from .protocol import Packet
from .transport import LinkEstimate, schedule

OVERHEAD=28
THRESHOLDS=(0.,.5,.7,.8,.9,.95,.99,1.01)

def max_prefix(link, deadline_ms):
    for d in reversed(DIMS):
        if schedule([Packet(1,0,0,deadline_ms,bytes(d))],0,link,OVERHEAD):
            return d
    return 0

@dataclass(frozen=True)
class Policy:
    base_threshold: float
    mid_threshold: float
    max_bytes: int

    def __post_init__(self):
        if self.max_bytes not in DIMS or not all(0<=t<=1.01 for t in (self.base_threshold,self.mid_threshold)):
            raise ValueError("invalid policy")

    def select(self,probabilities):
        if len(probabilities)!=3:
            raise ValueError("three prediction heads required")
        n=len(probabilities[0])
        out=np.full(n,self.max_bytes,dtype=np.int64)
        if self.max_bytes>=24:
            if self.max_bytes==48:
                out[probabilities[1].max(axis=1)>=self.mid_threshold]=24
            out[probabilities[0].max(axis=1)>=self.base_threshold]=8
        return out

def probabilities(model,q):
    return [model.predict_latent(q[:,:d]) for d in DIMS]

def predictions(probs,dims):
    pred=np.full(len(dims),-1,int)
    for d,p in zip(DIMS,probs):
        mask=dims==d
        pred[mask]=p[mask].argmax(axis=1)
    return pred

def tune(probs,y,budget,tolerance=.002):
    """Select lowest mean bytes with validation F1 within tolerance of best fixed.
    All candidate selection uses validation data only.
    """
    eligible=[d for d in DIMS if d<=budget]
    if not eligible or not 0<=tolerance<=1:
        raise ValueError("invalid budget/tolerance")
    target=max(macro_f1(y,probs[DIMS.index(d)].argmax(1)) for d in eligible)-tolerance
    candidates=[]
    for a,b in product(THRESHOLDS,repeat=2):
        p=Policy(a,b,budget)
        dims=p.select(probs)
        f1=macro_f1(y,predictions(probs,dims))
        if f1>=target-1e-12:
            candidates.append((float(dims.mean()),-f1,a,b,p))
    if not candidates:
        raise RuntimeError("no admissible routing policy")
    mean,negative_f1,_,_,p=min(candidates,key=lambda v:v[:4])
    return p,{"validation_macro_f1":-negative_f1,"target_macro_f1":target,"mean_prefix_bytes":mean}

def make_packet(model,q,policy,stream,window,now_ms,deadline_ms,link):
    if q.shape!=(48,) or q.dtype!=np.int8 or deadline_ms<now_ms:
        raise ValueError("bad latent or deadline")
    budget=max_prefix(link,deadline_ms-now_ms)
    if budget==0:
        return None
    if policy.max_bytes>budget:
        policy=Policy(policy.base_threshold,policy.mid_threshold,budget)
    size=int(policy.select(probabilities(model,q[None,:]))[0])
    return Packet(stream,window,0,deadline_ms,q[:size].tobytes())
