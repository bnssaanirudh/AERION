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
from .registry import DEFAULT_MODEL_ID, load_model, registry_manifest
from .transport import Receiver,LinkEstimate
from .udp import now_ms

@dataclass
class PackedGateway:
    model: Encoder
    receiver: Receiver
    model_id: str | None = None
    preprocess_version: str | None = None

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
            if self.model_id is not None:
                out["model_id"]=self.model_id
            if self.preprocess_version is not None:
                out["preprocess_version"]=self.preprocess_version
        return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=["gateway","sender"],nargs="?")
    parser.add_argument("--evidence",default="evidence")
    parser.add_argument("--model",default=None,help=f"Registry model ID or checkpoint path (default: {DEFAULT_MODEL_ID}).")
    parser.add_argument("--preprocess",default=None,help="Expected preprocess version (validated against model).")
    parser.add_argument("--latents",default=None,help="Optional path to test_latents.npz matching the selected model.")
    parser.add_argument("--list-models",action="store_true",help="Print registered models as JSON and exit.")
    parser.add_argument("--port",type=int,default=9120)
    parser.add_argument("--windows",type=int,default=10)
    parser.add_argument("--rate",type=int,default=16000)
    parser.add_argument("--timeout",type=float,default=5)
    a=parser.parse_args()
    if a.list_models:
        print(json.dumps(registry_manifest(),indent=2))
        return
    if not a.role:
        parser.error("role is required unless --list-models is specified")
    if not 0<a.port<=65535 or a.windows<1 or a.rate<1 or a.timeout<=0:
        parser.error("invalid arguments")
    root=Path(a.evidence)
    if a.model is not None or a.preprocess is not None:
        loaded=load_model(a.model,preprocess=a.preprocess)
        m=loaded.model
        model_id=loaded.spec.model_id
        pre_ver=loaded.preprocess_config.version
        default_latents=loaded.resolved_path.with_name("test_latents.npz")
    else:
        m,_,_=Encoder.load(root/"encoder.npz")
        model_id=DEFAULT_MODEL_ID
        pre_ver="baseline_v0.6"
        default_latents=root/"test_latents.npz"
    addr=("127.0.0.1",a.port)
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        if a.role=="gateway":
            sock.bind(addr)
            sock.settimeout(a.timeout)
            g=PackedGateway(m,Receiver(),model_id=model_id,preprocess_version=pre_ver)
            print(json.dumps({"status":"listening","address":addr,"model_id":model_id,"preprocess_version":pre_ver}),flush=True)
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
            latents_path=Path(a.latents) if a.latents else default_latents
            with np.load(latents_path,allow_pickle=False) as z:
                for i,q in enumerate(z["q"][:a.windows]):
                    now=now_ms()
                    p=make_packet(m,q,policy,1,i,now,now+150,link)
                    if p:
                        wire=p.encode()
                        sent=sock.sendto(wire,addr)
                        if sent!=len(wire): raise RuntimeError("short datagram")
                        print(json.dumps({"status":"sent","window":i,"prefix_bytes":len(p.payload),"application_bytes":sent,"model_id":model_id,"preprocess_version":pre_ver}),flush=True)
if __name__=="__main__": main()
