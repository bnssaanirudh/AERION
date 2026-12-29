"""Certificate-authenticated TLS transport for the ASV9 gateway.

Each connection receives a fresh challenge. Proof of the fleet PSK is required
before creating a session; ASV9 authenticates every request. Replies travel
inside the same authenticated TLS channel. No plaintext fallback.
"""
import argparse
import hmac
import os
import secrets
import socket
import socketserver
import ssl
import struct
import threading

from .gateway_v09 import HardenedGatewayV09
from .registry import load_model
from .security_v09 import ENV_HEADER, ENV_MAX_INNER, ENV_TAG_SIZE, validate_psk

MAX_FRAME = ENV_HEADER.size + ENV_MAX_INNER + ENV_TAG_SIZE
PROOF_PREFIX = b"AERION-TLS-AUTH:"
CHALLENGE_MAGIC = b"AC10"
HELLO_MAGIC = b"AH10"
SESSION_MAGIC = b"AS10"


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("connection closed")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(sock, *, allow_empty=False):
    n = struct.unpack("!H", recv_exact(sock, 2))[0]
    if n > MAX_FRAME or (not n and not allow_empty):
        raise ValueError("invalid framed length")
    return recv_exact(sock, n)


def send_frame(sock, data):
    if len(data) > MAX_FRAME:
        raise ValueError("oversized frame")
    sock.sendall(struct.pack("!H", len(data)) + data)


def make_hello(psk, challenge, device_id, nonce):
    identity = device_id.encode("ascii")
    if not 1 <= len(identity) <= 64 or len(challenge) != 16 or len(nonce) != 16:
        raise ValueError("invalid hello fields")
    body = HELLO_MAGIC + bytes([len(identity)]) + identity + nonce
    return body + hmac.digest(psk, PROOF_PREFIX + challenge + body, "sha256")


def verify_hello(psk, challenge, hello):
    if len(hello) < 54 or hello[:4] != HELLO_MAGIC:
        raise ValueError("invalid hello")
    n = hello[4]
    if not 1 <= n <= 64 or len(hello) != 5 + n + 16 + 32:
        raise ValueError("invalid hello length")
    expected = hmac.digest(psk, PROOF_PREFIX + challenge + hello[:-32], "sha256")
    if not hmac.compare_digest(expected, hello[-32:]):
        raise ValueError("invalid device proof")
    device_id = hello[5:5+n].decode("ascii")
    if not all(c.isalnum() or c in "-_." for c in device_id):
        raise ValueError("invalid device identity")
    return device_id, hello[5+n:5+n+16]


def server_context(cert, key):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(cert, key)
    return ctx


class _Handler(socketserver.BaseRequestHandler):
    def handle(self):
        server = self.server
        try:
            self.request.settimeout(server.timeout_s)
            with server.context.wrap_socket(self.request, server_side=True) as conn:
                challenge = secrets.token_bytes(16)
                send_frame(conn, CHALLENGE_MAGIC + challenge)
                device, nonce = verify_hello(server.psk, challenge, recv_frame(conn))
                session, _ = server.gateway.create_device_session(device, nonce, server_nonce=challenge)
                send_frame(conn, SESSION_MAGIC + session.session_id)
                while True:
                    wire = recv_frame(conn)
                    # A valid ASV9 session from another TLS connection is not accepted.
                    if len(wire) < ENV_HEADER.size or wire[:4] != b"ASV9" or wire[5:13] != session.session_id:
                        return
                    reply, meta = server.gateway.handle_packet(wire, source_id=device)
                    if meta.get("code") in {"ERR_UNKNOWN_SESSION", "ERR_SESSION_EXPIRED", "ERR_BAD_MAC",
                                           "ERR_REPLAY_DETECTED", "ERR_BAD_MAGIC_VERSION",
                                           "ERR_MALFORMED_ENVELOPE", "ERR_INVALID_LENGTH"}:
                        return
                    send_frame(conn, reply or b"")
        except (OSError, EOFError, ValueError):
            # Never disclose authentication errors or credential material on the wire.
            return


class TlsGatewayServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address, gateway, psk, context, *, max_connections=16, timeout_s=15):
        validate_psk(psk)
        if not gateway.require_auth or gateway.wrap_responses:
            raise ValueError("TLS listener requires ASV9 requests and TLS-protected raw replies")
        if max_connections < 1 or timeout_s <= 0:
            raise ValueError("invalid connection limits")
        self.gateway, self.psk, self.context = gateway, bytes(psk), context
        self.timeout_s = timeout_s
        self.slots = threading.BoundedSemaphore(max_connections)
        super().__init__(address, _Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bind", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9140)
    parser.add_argument("--cert", required=True)
    parser.add_argument("--key", required=True)
    parser.add_argument("--model", default="orient_robust_uci_clean")
    args = parser.parse_args()
    # Hex-encoded 32-byte random PSK, provisioned out of band.
    psk = bytes.fromhex(os.environ.get("AERION_PSK_HEX", ""))
    if len(psk) != 32:
        parser.error("AERION_PSK_HEX must contain 32 randomly generated bytes")
    gateway = HardenedGatewayV09(load_model(args.model), psk, wrap_responses=False)
    with TlsGatewayServer((args.bind, args.port), gateway, psk,
                          server_context(args.cert, args.key)) as server:
        print(f"AERION TLS listener on {args.bind}:{args.port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
