"""Deterministic protocol smoke experiment, NOT measured Wi-Fi or AI accuracy."""
import argparse
import csv
import random
from .protocol import Packet
from .transport import Receiver, LinkEstimate, schedule

def run(seed=2026, windows=100):
    rows=[]
    for bitrate in (8000, 16000, 64000):
        for loss in (0, 0.1):
            for mode in ("fixed_full", "progressive"):
                rng = random.Random(seed)
                total_bytes=usable=complete=0
                for w in range(windows):
                    # Same deterministic loss draws per layer in both modes.
                    drops=[rng.random()<loss for _ in range(3)]
                    start=w*300
                    deadline=start+150
                    packets=[Packet(1,w,i,deadline,bytes([i+1])*size)
                             for i,size in enumerate((64,128,256))]
                    link=LinkEstimate(bitrate,20)
                    if mode=="progressive":
                        sends=schedule(packets,start,link)
                    else:
                        # Fixed baseline sends every layer even if deadline will be missed.
                        sends=[]
                        t=start
                        for p in packets:
                            wire=p.encode()
                            sends.append((t,wire))
                            t+=link.serialization_ms(len(wire))
                    receiver=Receiver()
                    for i,(sent,wire) in enumerate(sends):
                        total_bytes+=len(wire)
                        arrival=sent+link.serialization_ms(len(wire))+link.one_way_ms
                        if not drops[i] and arrival <= deadline:
                            receiver.receive(wire,arrival)
                    rep=receiver.representation(1,w,deadline)
                    complete+=int(rep is not None and len(rep)==3)
                    usable+=int(rep is not None and (mode=="progressive" or len(rep)==3))
                rows.append(dict(mode=mode,bitrate_bps=bitrate,loss_probability=loss,
                                 windows=windows,usable_on_time=usable,full_on_time=complete,
                                 wire_bytes=total_bytes))
    return rows

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--csv",default="simulation.csv")
    p.add_argument("--seed",type=int,default=2026)
    p.add_argument("--windows",type=int,default=100)
    a=p.parse_args()
    if a.windows<=0:
        p.error("--windows must be positive")
    rows=run(a.seed,a.windows)
    with open(a.csv,"w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        print(r)
    print("Synthetic virtual-clock simulation; not hardware or model evidence.")

if __name__=="__main__":
    main()
