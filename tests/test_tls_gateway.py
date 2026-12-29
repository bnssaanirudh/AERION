"""Real localhost TLS and host C++ parity; no ESP32/radio claims."""
import os
from pathlib import Path
import socket
import ssl
import subprocess
import tempfile
import threading
import unittest

from aerion.gateway_v09 import HardenedGatewayV09
from aerion.protocol_v2 import (PacketV2, MSG_SYNC_REQ, MSG_SYNC_RESP, MSG_DATA_LATENT,
                                ACK_ACCEPTED, unpack_ack, pack_sync_req, model_code_for)
from aerion.registry import load_model
from aerion.security_v09 import SessionManager, DeviceSession, ReplayWindow, hkdf_sha256
from aerion.tls_gateway import (TlsGatewayServer, server_context, make_hello, verify_hello,
                                recv_frame, send_frame)


class TLSIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cert = str(Path(cls.temp.name)/"cert.pem")
        key = str(Path(cls.temp.name)/"key.pem")
        subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                        "-days", "1", "-subj", "/CN=localhost",
                        "-addext", "subjectAltName=DNS:localhost",
                        "-keyout", key, "-out", cert], check=True, capture_output=True)
        cls.psk = os.urandom(32)
        cls.gateway = HardenedGatewayV09(load_model(), cls.psk, wrap_responses=False)
        cls.server = TlsGatewayServer(("127.0.0.1", 0), cls.gateway, cls.psk,
                                      server_context(cert, key), timeout_s=2)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.addClassCleanup(cls.server.server_close)
        cls.addClassCleanup(cls.server.shutdown)
        cls.context = ssl.create_default_context(cafile=cert)
        cls.context.minimum_version = ssl.TLSVersion.TLSv1_2

    def connect(self, hostname="localhost", context=None):
        raw = socket.create_connection(self.server.server_address, timeout=3)
        try:
            return (context or self.context).wrap_socket(raw, server_hostname=hostname)
        except BaseException:
            raw.close()
            raise

    def handshake(self, conn, identity="test-device"):
        challenge = recv_frame(conn)[4:]
        nonce = os.urandom(16)
        send_frame(conn, make_hello(self.psk, challenge, identity, nonce))
        response = recv_frame(conn)
        self.assertEqual(response[:4], b"AS10")
        key = hkdf_sha256(self.psk, nonce+challenge, b"AERION-V09-SESS:"+identity.encode())
        session = DeviceSession(response[4:], identity, key, 0, 300, 0, ReplayWindow())
        return session

    def test_authenticated_sync_and_replay(self):
        with self.connect() as conn:
            sess = self.handshake(conn)
            packet = PacketV2(MSG_SYNC_REQ,0,7,0,1000,pack_sync_req(42)).encode()
            wire = SessionManager(self.psk).wrap(sess,0,packet)
            send_frame(conn,wire)
            self.assertEqual(PacketV2.decode(recv_frame(conn)).msg_type,MSG_SYNC_RESP)
            send_frame(conn,wire)
            with self.assertRaises((EOFError,OSError)):
                recv_frame(conn)

    def test_inference_and_reconnect(self):
        import time
        import numpy as np
        model_code = model_code_for(self.gateway.loaded.spec.model_id)
        with np.load(self.gateway.loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as z:
            q = z["q"][0, :8].astype(np.int8).tobytes()
        manager = SessionManager(self.psk)
        def query(conn, session, window):
            packet = PacketV2(MSG_DATA_LATENT, model_code, 991, window,
                              time.monotonic_ns()//1_000_000 + 2000, q).encode()
            send_frame(conn, manager.wrap(session, 0, packet))
            ack = PacketV2.decode(recv_frame(conn))
            result = unpack_ack(ack.payload)
            self.assertEqual(result["status"], ACK_ACCEPTED)
        with self.connect() as first:
            old = self.handshake(first, "reconnect")
            query(first, old, 1)
        with self.connect() as second:
            new = self.handshake(second, "reconnect")
            self.assertNotEqual(old.session_id,new.session_id)
            query(second,new,2)
            self.assertNotIn(old.session_id,self.gateway.sessions._sessions)

    def test_oversized_frame_rejected(self):
        with self.connect() as conn:
            recv_frame(conn)
            conn.sendall(b"\xff\xff")
            with self.assertRaises((EOFError,OSError)):
                recv_frame(conn)

    def test_bad_proof_does_not_replace_session(self):
        with self.connect() as conn:
            sess = self.handshake(conn, "victim")
            with self.connect() as bad:
                challenge=recv_frame(bad)[4:]
                send_frame(bad,make_hello(os.urandom(32),challenge,"victim",os.urandom(16)))
                with self.assertRaises((EOFError,OSError)):
                    recv_frame(bad)
            self.assertIn(sess.session_id,self.gateway.sessions._sessions)

    def test_certificate_validation(self):
        with self.assertRaises(ssl.SSLCertVerificationError):
            self.connect("wrong.example")
        with self.assertRaises(ssl.SSLCertVerificationError):
            self.connect(context=ssl.create_default_context())

    def test_plaintext_rejected(self):
        with socket.create_connection(self.server.server_address,timeout=3) as raw:
            raw.sendall(b"GET / HTTP/1.0\r\n\r\n")
            with self.assertRaises((EOFError,OSError,ValueError)):
                recv_frame(raw)

    def test_cross_connection_session_and_tamper(self):
        with self.connect() as a, self.connect() as b:
            sa=self.handshake(a,"device-a")
            sb=self.handshake(b,"device-b")
            packet=PacketV2(MSG_SYNC_REQ,0,7,0,1000,pack_sync_req(42)).encode()
            manager=SessionManager(self.psk)
            send_frame(b,manager.wrap(sa,0,packet))
            with self.assertRaises((EOFError,OSError)):
                recv_frame(b)
            wire=bytearray(manager.wrap(sa,0,packet)); wire[-1]^=1
            send_frame(a,wire)
            with self.assertRaises((EOFError,OSError)):
                recv_frame(a)

    def test_challenge_replay(self):
        a,b=os.urandom(16),os.urandom(16)
        hello=make_hello(self.psk,a,"device",os.urandom(16))
        with self.assertRaises(ValueError):
            verify_hello(self.psk,b,hello)


class CrossLanguage(unittest.TestCase):
    def test_cpp_golden_vectors(self):
        source=r'''
#include <cstdio>
#include "firmware/auth_v09.h"
void print(const uint8_t* p,size_t n) { for(size_t i=0;i<n;i++) printf("%02x",p[i]); puts(""); }
int main() {
  uint8_t psk[32],nonce[16],challenge[16],sid[8],key[32],out[160],inner[]={1,2,3,4};
  for(int i=0;i<32;i++) psk[i]=i;
  for(int i=0;i<16;i++) { nonce[i]=i+32; challenge[i]=i+48; }
  for(int i=0;i<8;i++) sid[i]=i+64;
  if(!aerion::auth_v09::derive(psk,32,nonce,challenge,"esp32-test",key)) return 1;
  print(key,32);
  size_t n=aerion::auth_v09::hello(psk,32,challenge,"esp32-test",nonce,out,sizeof(out)); if(!n)return 2; print(out,n);
  n=aerion::auth_v09::wrap(key,sid,UINT64_MAX,inner,sizeof(inner),out,sizeof(out)); if(!n)return 3; print(out,n);
  if(aerion::auth_v09::wrap(key,sid,0,inner,sizeof(inner),out,2)) return 4;
}
'''
        with tempfile.TemporaryDirectory() as d:
            src=Path(d)/"vector.cpp"; exe=Path(d)/"vector"
            src.write_text(source)
            subprocess.run(["g++","-std=c++17","-Wall","-Wextra","-Werror","-I.",str(src),"-lcrypto","-o",str(exe)],check=True)
            lines=subprocess.check_output([str(exe)],text=True).splitlines()
        psk=bytes(range(32)); nonce=bytes(range(32,48)); challenge=bytes(range(48,64)); sid=bytes(range(64,72))
        key=hkdf_sha256(psk,nonce+challenge,b"AERION-V09-SESS:esp32-test")
        session=DeviceSession(sid,"esp32-test",key,0,300,0,ReplayWindow())
        self.assertEqual(lines,[key.hex(),make_hello(psk,challenge,"esp32-test",nonce).hex(),
                               SessionManager(psk).wrap(session,2**64-1,b"\x01\x02\x03\x04").hex()])
