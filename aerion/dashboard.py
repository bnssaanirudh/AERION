"""Local experiment monitor. Run from the repository root."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import time
import numpy as np
from .live import trial, FAULTS
from .model import Encoder


class Monitor(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type","text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(Path(__file__).with_name("monitor.html").read_bytes())

    def do_POST(self):
        host = "127.0.0.1:%d" % self.server.server_port
        if self.headers.get("Host") != host or self.headers.get("Origin") != "http://"+host:
            return self.send_error(403)
        parts = self.path.split("/")
        if len(parts)!=4 or parts[1]!="run" or parts[2] not in FAULTS or parts[3] not in ("0","1"):
            return self.send_error(400)
        self.send_response(200)
        self.send_header("Content-Type","application/x-ndjson")
        self.end_headers()

        def emit(event):
            self.wfile.write((json.dumps(event)+"\n").encode())
            self.wfile.flush()
            time.sleep(.12)

        try:
            result=trial(self.server.model,self.server.q,self.server.y,parts[2],parts[3]=="1",on_event=emit)
            emit(result)
        except (BrokenPipeError, ConnectionResetError):
            pass


def main():
    with HTTPServer(("127.0.0.1",9126), Monitor) as server:
        server.model,_,_=Encoder.load("evidence/encoder.npz")
        with np.load("evidence/test_latents.npz") as z:
            idx=np.linspace(0,len(z["q"])-1,24,dtype=int)
            server.q,server.y=z["q"][idx],z["y"][idx]
        print("http://127.0.0.1:9126",flush=True)
        server.serve_forever()


if __name__=="__main__":
    main()
