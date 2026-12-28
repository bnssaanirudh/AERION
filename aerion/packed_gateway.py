"""Localhost-only UDP sender and gateway for packed adaptive representations.

The protocol currently trusts a same-host monotonic clock and is unauthenticated.
Do not expose this experimental service to an untrusted network.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import socket
import numpy as np
from .adaptive import Policy,max_prefix,make_packet
from .model import Encoder,DIMS
from .protocol import Packet
from .transport import Receiver,LinkEstimate
from .udp import now_ms

@dataclass
class PackedGateway:
    model: Encoder
    receiver: Receiver

    def ingest(self,wire,clock):
        try:
            p=Packet.decode(wire)
        except ValueError:
            return {"status":"invalid"}
        if p.layer!=0 or len(p.payload) not in DIMS:
            return {"status":"invalid_representation"}
        status=self.receiver.receive(wire,clock)
        out={"status":status,"stream":p.stream,"window":p.window}
        if status=="accepted":
            rep=self.receiver.representation(p.stream,p.window,clock)
            q=np.frombuffer(rep[0],dtype=np.int8).reshape(1,-1)
            scores=self.model.predict_latent(q)[0]
            out.update(prefix_bytes=len(p.payload),class_id=int(scores.argmax()),
                       score=float(scores.max()),remaining_ms=p.deadline_ms-clock)
        return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=["gateway","sender"])
    parser.add_argument("--evidence",default="evidence")
    parser.add_argument("--port",type=int,default=9120)
    parser.add_argument("--windows",type=int,default=10)
    parser.add_argument("--rate",type=int,default=16000)
    parser.add_argument("--timeout",type=float,default=5)
    a=parser.parse_args()
    if not 0<a.port<=65535 or a.windows<1 or a.rate<1 or a.timeout<=0:
        parser.error("invalid arguments")
    root=Path(a.evidence)
    m,_,_=Encoder.load(root/"encoder.npz")
    addr=("127.0.0.1",a.port)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        if a.role=="gateway":
            sock.bind(addr)
            sock.settimeout(a.timeout)
            g=PackedGateway(m,Receiver())
            print(json.dumps({"status":"listening","address":addr}),flush=True)
            for _ in range(a.windows):
                try:
                    wire,source=sock.recvfrom(2048)
                except socket.timeout:
                    print(json.dumps({"status":"timeout"}),flush=True)
                    break
                print(json.dumps(g.ingest(wire,now_ms())),flush=True)
        else:
            link=LinkEstimate(a.rate,20,5)
            cap=max_prefix(link,150)
            if cap==0:
                print(json.dumps({"status":"unadmitted","reason":"budget"}))
                return
            policies=json.loads((root/"adaptive_policy.json").read_text())["policies"]
            policy=Policy(**policies[str(cap)]["policy"])
            with np.load(root/"test_latents.npz",allow_pickle=False) as z:
                for i,q in enumerate(z["q"][:a.windows]):
                    now=now_ms()
                    p=make_packet(m,q,policy,1,i,now,now+150,link)
                    if p:
                        wire=p.encode()
                        sent=sock.sendto(wire,addr)
                        if sent!=len(wire): raise RuntimeError("short datagram")
                        print(json.dumps({"status":"sent","window":i,"prefix_bytes":len(p.payload),"application_bytes":sent}),flush=True)
if __name__=="__main__": main()
