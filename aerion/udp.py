"""Actual UDP I/O reference demo. Run only on localhost/shared monotonic clock."""
import socket
import time
from dataclasses import dataclass
import numpy as np
from .protocol import Packet
from .transport import Receiver
from .model import DIMS

def now_ms():
    return time.monotonic_ns()//1_000_000

@dataclass
class Gateway:
    model: object
    receiver: Receiver
    model_id: str | None = None
    preprocess_version: str | None = None

    def predict(self,stream,window,clock_ms):
        rep=self.receiver.representation(stream,window,clock_ms)
        if not rep:
            return None
        expected=(8,16,24)
        if any(len(p)!=expected[i] for i,p in enumerate(rep)):
            return None
        q=np.frombuffer(b"".join(rep),dtype=np.int8).reshape(1,-1)
        prob=self.model.predict_latent(q)[0]
        out={"prefix_bytes":q.shape[1],"class_id":int(prob.argmax()),"confidence":float(prob.max())}
        if self.model_id is not None:
            out["model_id"]=self.model_id
        if self.preprocess_version is not None:
            out["preprocess_version"]=self.preprocess_version
        return out

def loopback(model,latent,deadline_ms=150,model_id=None,preprocess_version=None):
    """Datagrams actually cross OS loopback; no network impairment claimed."""
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as rx, socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as tx:
        rx.bind(("127.0.0.1",0)); rx.settimeout(deadline_ms/1000)
        start=now_ms()
        deadline=start+deadline_ms
        gateway=Gateway(model,Receiver(),model_id=model_id,preprocess_version=preprocess_version)
        captured=[]
        byte_count=0
        for layer,(a,b) in enumerate(zip((0,)+DIMS[:-1],DIMS)):
            wire=Packet(1,1,layer,deadline,latent[a:b].tobytes()).encode()
            sent=tx.sendto(wire,rx.getsockname())
            if sent!=len(wire): raise RuntimeError("short UDP send")
            byte_count+=sent
            received,_=rx.recvfrom(2048)
            arrival=now_ms()
            status=gateway.receiver.receive(received,arrival)
            pred=gateway.predict(1,1,arrival)
            captured.append({"layer":layer,"status":status,"elapsed_ms":arrival-start,"prediction":pred})
        out={"scope":"local UDP loopback, shared monotonic clock", "application_bytes":byte_count,"stages":captured}
        if model_id is not None:
            out["model_id"]=model_id
        if preprocess_version is not None:
            out["preprocess_version"]=preprocess_version
        return out
