"""Replay held-out learned representations over modeled links (not measured Wi-Fi)."""
import argparse
import csv
from pathlib import Path
import numpy as np
from .model import Encoder,DIMS,SIZES,macro_f1
from .protocol import Packet
from .transport import Receiver,LinkEstimate,schedule

IP_UDP_OVERHEAD=28 # IPv4 no options + UDP; not 802.11 overhead.

def run(model,q,y,seed=2026,deadline=150):
    out=[]
    for bitrate in (4000,8000,16000,64000):
        for loss in (0,.10):
            for mode in ("fixed_base","fixed_medium","fixed_full","progressive"):
                rng=np.random.default_rng(seed)
                drops=rng.random((len(y),3))<loss
                link=LinkEstimate(bitrate,20,5)
                preds=np.full(len(y),-1,int)
                sizes=np.zeros(len(y),int)
                received=np.zeros_like(q)
                bytes_sent=0
                for i,latent in enumerate(q):
                    if mode=="progressive":
                        payloads=[latent[a:b].tobytes() for a,b in zip((0,)+DIMS[:-1],DIMS)]
                    else:
                        payloads=[latent[:{"fixed_base":8,"fixed_medium":24,"fixed_full":48}[mode]].tobytes()]
                    rx=Receiver()
                    packets=[Packet(1,i,layer,deadline,payload) for layer,payload in enumerate(payloads)]
                    for layer,(t,wire) in enumerate(schedule(packets,0,link,IP_UDP_OVERHEAD)):
                        n=len(wire)+IP_UDP_OVERHEAD
                        finish=t+link.serialization_ms(n)
                        bytes_sent+=n
                        if not drops[i,layer]:
                            rx.receive(wire,finish+link.one_way_ms)
                    rep=rx.representation(1,i,deadline)
                    if rep:
                        sizes[i]=sum(map(len,rep))
                        received[i,:sizes[i]]=np.frombuffer(b"".join(rep),dtype=np.int8)
                for d in DIMS:
                    idx=np.flatnonzero(sizes==d)
                    if len(idx):
                        preds[idx]=model.predict_latent(received[idx,:d]).argmax(1)
                mask=preds>=0
                out.append({"mode":mode,"bitrate_bps":bitrate,"loss_probability":loss,
                            "deadline_ms":deadline,"windows":len(y),"on_time_coverage":float(mask.mean()),
                            "macro_f1_all":macro_f1(y,preds),
                            "accuracy_all":float(np.mean(y==preds)),
                            "accuracy_accepted":float(np.mean(y[mask]==preds[mask])) if mask.any() else "",
                            "base_only":int((sizes==8).sum()),"medium":int((sizes==24).sum()),
                            "full":int((sizes==48).sum()),"ip_udp_bytes":bytes_sent,
                            "bytes_per_window":bytes_sent/len(y)})
    return out

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--evidence",default="evidence")
    p.add_argument("--model",default=None,help="Optional registry model ID or checkpoint path (default: v0.6_baseline in --evidence).")
    p.add_argument("--preprocess",default=None,help="Optional expected preprocess version (validated against model).")
    p.add_argument("--latents",default=None,help="Optional path to test_latents.npz matching the selected model.")
    p.add_argument("--output",default=None,help="Optional destination CSV path (defaults to <evidence>/network_replay.csv).")
    p.add_argument("--seed",type=int,default=2026)
    a=p.parse_args()
    path=Path(a.evidence)
    if a.model is not None or a.preprocess is not None:
        from .registry import load_model
        loaded=load_model(a.model,preprocess=a.preprocess)
        model=loaded.model
        latents_path=Path(a.latents) if a.latents else loaded.resolved_path.with_name("test_latents.npz")
    else:
        model,_,_=Encoder.load(path/"encoder.npz")
        latents_path=Path(a.latents) if a.latents else path/"test_latents.npz"
    with np.load(latents_path,allow_pickle=False) as z:
        rows=run(model,z["q"],z["y"],a.seed)
    dest=Path(a.output) if a.output else path/"network_replay.csv"
    dest.parent.mkdir(parents=True,exist_ok=True)
    with open(dest,"w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    for r in rows: print(r)
if __name__=="__main__": main()
