"""Fit routing policy on validation only, assess on already-seen exploratory test cohort."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import numpy as np
from .data import load_har,split_subjects,features
from .model import Encoder,DIMS,macro_f1
from .adaptive import probabilities,tune,max_prefix,OVERHEAD
from .transport import LinkEstimate,Receiver,schedule
from .protocol import Packet

def evaluate(model,q,y,policies,seed=2026):
    result=[]
    probs=probabilities(model,q)
    for rate in (4000,8000,16000,64000):
        link=LinkEstimate(rate,20,5)
        cap=max_prefix(link,150)
        for loss in (0.,.1):
            drops=np.random.default_rng(seed).random(len(y))<loss
            for mode in ("fixed_8","fixed_24","fixed_48","adaptive_packed"):
                if mode=="adaptive_packed":
                    dims=policies[cap].select(probs) if cap else np.zeros(len(y),int)
                else:
                    d=int(mode.split("_")[1])
                    dims=np.full(len(y),d if d<=cap else 0,int)
                received=np.zeros_like(q)
                actual=np.zeros(len(y),int)
                byte_count=0
                for i,d in enumerate(dims):
                    if not d: continue
                    packet=Packet(1,i,0,150,q[i,:d].tobytes())
                    sends=schedule([packet],0,link,OVERHEAD)
                    if not sends: raise AssertionError("unadmitted packet")
                    sent,wire=sends[0]
                    byte_count+=len(wire)+OVERHEAD
                    if drops[i]: continue
                    rx=Receiver()
                    rx.receive(wire,sent+link.serialization_ms(len(wire)+OVERHEAD)+link.one_way_ms)
                    rep=rx.representation(1,i,150)
                    if rep:
                        received[i,:d]=np.frombuffer(rep[0],dtype=np.int8)
                        actual[i]=d
                pred=np.full(len(y),-1,int)
                for d in DIMS:
                    m=actual==d
                    if m.any(): pred[m]=model.predict_latent(received[m,:d]).argmax(1)
                result.append({"mode":mode,"bitrate_bps":rate,"loss_probability":loss,
                               "coverage":float((actual>0).mean()),"macro_f1_all":macro_f1(y,pred),
                               "accuracy_all":float((pred==y).mean()),"mean_ip_udp_bytes":byte_count/len(y),
                               "sent_8":int((dims==8).sum()),"sent_24":int((dims==24).sum()),
                               "sent_48":int((dims==48).sum())})
    return result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("archive")
    p.add_argument("--evidence",default="evidence")
    a=p.parse_args()
    root=Path(a.evidence)
    manifest=json.loads((root/"training.json").read_text())
    train,test,digest=load_har(a.archive)
    if digest!=manifest["archive_sha256"]: raise ValueError("archive differs from model evidence")
    groups=split_subjects(train,test,manifest["seed"])
    for key,group in zip(("train","validation","test"),groups):
        if np.unique(group[2]).tolist()!=manifest["splits"][key]["subjects"]:
            raise ValueError(f"subject split mismatch: {key}")
    m,mean,std=Encoder.load(root/"encoder.npz")
    _,val,_=groups
    qv=m.encode(np.clip((features(val[0])-mean)/std,-10,10))
    pp=probabilities(m,qv)
    policies={}
    report={}
    for cap in DIMS:
        policy,metrics=tune(pp,val[1],cap)
        policies[cap]=policy
        report[str(cap)]={"policy":asdict(policy),**metrics}
    # Policy is frozen before exploratory test replay.
    (root/"adaptive_policy.json").write_text(json.dumps({"source":"validation only","tolerance_macro_f1":.002,
        "validation_subjects":manifest["splits"]["validation"]["subjects"],"policies":report},indent=2))
    with np.load(root/"test_latents.npz",allow_pickle=False) as z:
        if not np.array_equal(z["y"],test[1]) or not np.array_equal(z["subjects"],test[2]):
            raise ValueError("test latent labels/subjects differ")
        rows=evaluate(m,z["q"],z["y"],policies,manifest["seed"])
    with (root/"adaptive_replay.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    print(json.dumps(report,indent=2))
    for r in rows:
        if r["mode"]=="adaptive_packed": print(r)
if __name__=="__main__": main()
