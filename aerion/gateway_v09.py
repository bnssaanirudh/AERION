"""AERION v0.9 — Hardened multi-device inference gateway.

Wraps the verified model-inference contract of GatewayV2 with:
  - Authenticated device sessions (HKDF-SHA256 + truncated HMAC-SHA256)
  - Per-device sliding-window replay protection & session expiration
  - Strict packet length, magic/version, message type, and prefix checks
  - Clock discontinuity and 32-bit rollover handling
  - Bounded receiver LRU deduplication cache & bounded device count
  - Per-device rate limiting & global inflight backpressure
  - Atomic checkpoint save/load for gateway restart recovery
  - Graceful shutdown draining and health/readiness endpoints
  - Structured error logging with credential redaction
"""
from collections import OrderedDict, deque
import json
import os
from pathlib import Path
import tempfile
import threading
import time
import numpy as np
from .model import DIMS
from .protocol_v2 import (
    ACK_ACCEPTED,
    ACK_DUPLICATE,
    ACK_EXPIRED,
    ACK_MODEL_MISMATCH,
    MSG_DATA_LATENT,
    MSG_SYNC_REQ,
    MSG_SYNC_RESP,
    MSG_TELEMETRY,
    PacketV2,
    model_code_for,
    pack_ack,
    pack_sync_resp,
    unpack_sync_req,
    unpack_telemetry,
)
from .registry import LoadedModel
from .security_v09 import (
    HELLO_MAGIC,
    SecurityError,
    SessionManager,
    StructuredLogger,
    decode_auth_hello,
    encode_auth_ok,
    safe_deadline_delta_ms,
)


class _RateBucket:
    """Sliding-window 1-second packet-rate limiter per device."""

    def __init__(self, max_pps: int):
        self.max_pps = max(1, int(max_pps))
        self._ts: deque[float] = deque(maxlen=self.max_pps + 4)

    def allow(self, now_s: float) -> bool:
        cutoff = now_s - 1.0
        while self._ts and self._ts[0] < cutoff:
            self._ts.popleft()
        if len(self._ts) >= self.max_pps:
            return False
        self._ts.append(now_s)
        return True


class HardenedGatewayV09:
    """Thread-safe, bounded, restart-recoverable multi-device AERION gateway."""

    def __init__(
        self,
        loaded: LoadedModel,
        psk: bytes,
        *,
        require_auth: bool = True,
        wrap_responses: bool = True,
        session_ttl_s: float = 300.0,
        max_devices: int = 64,
        max_cache_entries: int = 4096,
        max_pps_per_device: int = 120,
        max_inflight: int = 64,
        max_clock_skew_ms: int = 3_600_000,
        checkpoint_path: str | Path | None = None,
        clock_ms_fn=None,
        clock_s_fn=time.monotonic,
    ):
        self.loaded = loaded
        self.model_code = model_code_for(loaded.spec.model_id)
        self.require_auth = bool(require_auth)
        self.wrap_responses = bool(wrap_responses)
        self.max_cache_entries = max(16, int(max_cache_entries))
        self.max_devices = max(1, int(max_devices))
        self.max_pps_per_device = max(1, int(max_pps_per_device))
        self.max_inflight = max(1, int(max_inflight))
        self.max_clock_skew_ms = int(max_clock_skew_ms)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else None
        self._clock_ms = clock_ms_fn or (lambda: time.monotonic_ns() // 1_000_000)
        self._clock_s = clock_s_fn
        self._start_s = float(self._clock_s())

        self.sessions = SessionManager(psk, ttl_s=session_ttl_s, max_devices=self.max_devices, clock_fn=clock_s_fn)
        self.logger = StructuredLogger(max_entries=512)
        self._lock = threading.Lock()
        self._dedup: OrderedDict[tuple[str, int, int], tuple[int, int, int, int]] = OrderedDict()
        self._rates: OrderedDict[str, _RateBucket] = OrderedDict()
        self._inflight = 0
        self._shutting_down = False
        self.counters = {
            "accepted": 0,
            "duplicates": 0,
            "expired": 0,
            "malformed": 0,
            "auth_rejected": 0,
            "replays_rejected": 0,
            "model_mismatch": 0,
            "rate_limited": 0,
            "backpressure_shed": 0,
            "clock_errors": 0,
            "checkpoint_reloads": 0,
            "corrupt_checkpoints": 0,
        }
        if self.checkpoint_path and self.checkpoint_path.exists():
            self.load_checkpoint(self.checkpoint_path)

    def _allow_device_rate(self, device_id: str, now_s: float) -> bool:
        b = self._rates.get(device_id)
        if b is None:
            while len(self._rates) >= self.max_devices:
                self._rates.popitem(last=False)
            b = _RateBucket(self.max_pps_per_device)
            self._rates[device_id] = b
        else:
            self._rates.move_to_end(device_id)
        return b.allow(now_s)

    def create_device_session(self, device_id: str, client_nonce: bytes, *, server_nonce: bytes | None = None):
        with self._lock:
            sess, srv_nonce = self.sessions.create_session(device_id, client_nonce, server_nonce=server_nonce)
            self.logger.log("INFO", "session_created", device_id=device_id, session_id=sess.session_id.hex())
            return sess, srv_nonce

    def handle_packet(self, wire: bytes, *, source_id: str = "anon") -> tuple[bytes | None, dict]:
        if not isinstance(wire, (bytes, bytearray)):
            with self._lock:
                self.counters["malformed"] += 1
            return None, {"status": "rejected", "code": "ERR_INVALID_TYPE"}

        with self._lock:
            if self._shutting_down:
                return None, {"status": "rejected", "code": "ERR_SHUTTING_DOWN"}
            if self._inflight >= self.max_inflight:
                self.counters["backpressure_shed"] += 1
                self.logger.log("WARN", "backpressure_shed", inflight=self._inflight)
                return None, {"status": "rejected", "code": "ERR_BACKPRESSURE"}
            self._inflight += 1

        try:
            now_s = float(self._clock_s())
            # Authenticated session handshake (ASH9 -> ASO9) works over UDP even when require_auth=True.
            if self.require_auth and len(wire) >= 4 and wire[:4] == HELLO_MAGIC:
                try:
                    dev_id, c_nonce = decode_auth_hello(self.sessions._psk, wire)
                except SecurityError as exc:
                    with self._lock:
                        self.counters["auth_rejected"] += 1
                    self.logger.log("WARN", "hello_rejected", source_id=source_id, code=exc.code, detail=exc.message)
                    return None, {"status": "rejected", "code": exc.code, "error": exc.message}
                with self._lock:
                    if not self._allow_device_rate(dev_id, now_s):
                        self.counters["rate_limited"] += 1
                        return None, {"status": "rejected", "code": "ERR_RATE_LIMITED", "device_id": dev_id}
                    sess, s_nonce = self.sessions.create_session(dev_id, c_nonce)
                    ok_wire = encode_auth_ok(self.sessions._psk, sess.session_id, c_nonce, s_nonce, int(self.sessions.ttl_s))
                    self.logger.log("INFO", "session_handshake_ok", device_id=dev_id, session_id=sess.session_id.hex())
                return ok_wire, {"status": "auth_ok", "device_id": dev_id, "session_id": sess.session_id.hex()}

            sess = None
            if self.require_auth:
                try:
                    with self._lock:
                        sess, seq, inner = self.sessions.unwrap_and_verify(wire)
                    device_id = sess.device_id
                except SecurityError as exc:
                    with self._lock:
                        if exc.code == "ERR_REPLAY_DETECTED":
                            self.counters["replays_rejected"] += 1
                        else:
                            self.counters["auth_rejected"] += 1
                    self.logger.log("WARN", "auth_rejected", source_id=source_id, code=exc.code, detail=exc.message)
                    return None, {"status": "rejected", "code": exc.code, "error": exc.message}
            else:
                inner = bytes(wire)
                seq = -1
                device_id = str(source_id)[:64]

            def maybe_wrap(resp_bytes: bytes | None) -> bytes | None:
                if resp_bytes is None:
                    return None
                if self.require_auth and self.wrap_responses and sess is not None:
                    with self._lock:
                        return self.sessions.wrap(sess, sess.next_tx_seq(), resp_bytes)
                return resp_bytes

            with self._lock:
                if not self._allow_device_rate(device_id, now_s):
                    self.counters["rate_limited"] += 1
                    self.logger.log("WARN", "rate_limited", device_id=device_id)
                    return None, {"status": "rejected", "code": "ERR_RATE_LIMITED", "device_id": device_id}

            try:
                pkt = PacketV2.decode(inner)
            except Exception as exc:
                with self._lock:
                    self.counters["malformed"] += 1
                self.logger.log("WARN", "malformed_packet", device_id=device_id, error=str(exc))
                return None, {"status": "rejected", "code": "ERR_MALFORMED_PACKET", "error": str(exc)}

            rx_ms = int(self._clock_ms())

            if pkt.msg_type == MSG_SYNC_REQ:
                try:
                    t1 = unpack_sync_req(pkt.payload)
                except ValueError as exc:
                    with self._lock:
                        self.counters["malformed"] += 1
                    return None, {"status": "rejected", "code": "ERR_MALFORMED_SYNC", "error": str(exc)}
                tx_ms = int(self._clock_ms())
                resp = PacketV2(MSG_SYNC_RESP, self.model_code, pkt.stream, pkt.window, pkt.deadline_ms, pack_sync_resp(t1, rx_ms, tx_ms)).encode()
                return maybe_wrap(resp), {"status": "sync_resp", "device_id": device_id, "stream": pkt.stream}

            if pkt.msg_type == MSG_TELEMETRY:
                try:
                    tlm = unpack_telemetry(pkt.payload)
                except ValueError as exc:
                    with self._lock:
                        self.counters["malformed"] += 1
                    return None, {"status": "rejected", "code": "ERR_MALFORMED_TELEMETRY", "error": str(exc)}
                self.logger.log("INFO", "telemetry", device_id=device_id, **tlm)
                return None, {"status": "telemetry", "device_id": device_id, **tlm}

            if pkt.msg_type != MSG_DATA_LATENT:
                with self._lock:
                    self.counters["malformed"] += 1
                return None, {"status": "rejected", "code": "ERR_UNSUPPORTED_MSG_TYPE", "msg_type": pkt.msg_type}

            if pkt.model_code != self.model_code:
                with self._lock:
                    self.counters["model_mismatch"] += 1
                ack = PacketV2(2, self.model_code, pkt.stream, pkt.window, pkt.deadline_ms, pack_ack(rx_ms, 255, 0, ACK_MODEL_MISMATCH, self.model_code)).encode()
                return maybe_wrap(ack), {"status": "model_mismatch", "device_id": device_id, "expected": self.model_code, "got": pkt.model_code}

            if len(pkt.payload) not in DIMS:
                with self._lock:
                    self.counters["malformed"] += 1
                return None, {"status": "rejected", "code": "ERR_INVALID_PREFIX_LEN", "len": len(pkt.payload)}

            try:
                dl_delta = safe_deadline_delta_ms(int(pkt.deadline_ms), rx_ms, self.max_clock_skew_ms)
            except SecurityError as exc:
                with self._lock:
                    self.counters["clock_errors"] += 1
                self.logger.log("WARN", "clock_error", device_id=device_id, code=exc.code, detail=exc.message)
                return None, {"status": "rejected", "code": exc.code, "error": exc.message}

            key = (device_id, int(pkt.stream), int(pkt.window))
            cached_resp = None
            with self._lock:
                cached = self._dedup.get(key)
                if cached is not None:
                    self._dedup.move_to_end(key)
                    self.counters["duplicates"] += 1
                    orig_rx, orig_cls, orig_prefix, orig_mc = cached
                    cached_resp = (orig_rx, orig_cls, orig_prefix, orig_mc)
            if cached_resp is not None:
                orig_rx, orig_cls, orig_prefix, orig_mc = cached_resp
                ack = PacketV2(2, self.model_code, pkt.stream, pkt.window, pkt.deadline_ms, pack_ack(orig_rx, orig_cls, orig_prefix, ACK_DUPLICATE, orig_mc)).encode()
                return maybe_wrap(ack), {"status": "duplicate", "device_id": device_id, "window": pkt.window, "class_id": orig_cls, "seq": seq}

            if dl_delta < 0:
                with self._lock:
                    self.counters["expired"] += 1
                ack = PacketV2(2, self.model_code, pkt.stream, pkt.window, pkt.deadline_ms, pack_ack(rx_ms, 255, 0, ACK_EXPIRED, self.model_code)).encode()
                return maybe_wrap(ack), {"status": "expired", "device_id": device_id, "window": pkt.window, "seq": seq}

            # Deterministic inference on validated int8 latent prefix.
            q = np.frombuffer(pkt.payload, dtype=np.int8).reshape(1, -1)
            probs = self.loaded.model.predict_latent(q)[0]
            cls_id = int(probs.argmax())
            prefix = len(pkt.payload)
            with self._lock:
                self._dedup[key] = (rx_ms, cls_id, prefix, self.model_code)
                while len(self._dedup) > self.max_cache_entries:
                    self._dedup.popitem(last=False)
                self.counters["accepted"] += 1
            ack = PacketV2(2, self.model_code, pkt.stream, pkt.window, pkt.deadline_ms, pack_ack(rx_ms, cls_id, prefix, ACK_ACCEPTED, self.model_code)).encode()
            return maybe_wrap(ack), {"status": "accepted", "device_id": device_id, "window": pkt.window, "prefix_bytes": prefix, "class_id": cls_id, "seq": seq}
        finally:
            with self._lock:
                self._inflight = max(0, self._inflight - 1)

    def save_checkpoint(self, path: str | Path | None = None) -> Path:
        dest = Path(path) if path else self.checkpoint_path
        if dest is None:
            raise ValueError("no checkpoint path configured")
        dest.parent.mkdir(parents=True, exist_ok=True)
        with self._lock:
            payload = {
                "schema_version": 1,
                "aerion_version": "0.9",
                "model_id": self.loaded.spec.model_id,
                "counters": dict(self.counters),
                "dedup": [
                    {"device_id": k[0], "stream": k[1], "window": k[2], "val": list(v)}
                    for k, v in self._dedup.items()
                ],
            }
        # Atomic write + os.replace prevents truncated checkpoints on crash.
        fd, tmp_name = tempfile.mkstemp(prefix=".aerion_ckpt_", suffix=".tmp", dir=str(dest.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(payload, f)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_name, dest)
        except Exception:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
        return dest

    def load_checkpoint(self, path: str | Path) -> bool:
        src = Path(path)
        try:
            data = json.loads(src.read_text(encoding="utf-8"))
            if data.get("schema_version") != 1 or data.get("model_id") != self.loaded.spec.model_id:
                raise ValueError("incompatible checkpoint schema or model_id")
            with self._lock:
                for k, v in data.get("counters", {}).items():
                    if k in self.counters and isinstance(v, int) and v >= 0:
                        self.counters[k] = v
                self._dedup.clear()
                for row in data.get("dedup", [])[-self.max_cache_entries:]:
                    key = (str(row["device_id"]), int(row["stream"]), int(row["window"]))
                    val = tuple(int(x) for x in row["val"])
                    if len(val) == 4:
                        self._dedup[key] = val
                self.counters["checkpoint_reloads"] += 1
            return True
        except Exception as exc:
            with self._lock:
                self.counters["corrupt_checkpoints"] += 1
            self.logger.log("ERROR", "corrupt_checkpoint_recovered", path=str(src), error=str(exc))
            return False

    def request_shutdown(self) -> None:
        with self._lock:
            self._shutting_down = True
            self.logger.log("INFO", "shutdown_requested", dedup_size=len(self._dedup))
        if self.checkpoint_path is not None:
            self.save_checkpoint(self.checkpoint_path)

    def health(self) -> dict:
        with self._lock:
            return {
                "status": "ok",
                "version": "0.9",
                "uptime_s": round(max(0.0, float(self._clock_s()) - self._start_s), 3),
                "active_sessions": self.sessions.active_count,
                "dedup_size": len(self._dedup),
                "counters": dict(self.counters),
            }

    def readiness(self) -> dict:
        with self._lock:
            ready = (self.loaded is not None) and (not self._shutting_down) and (self._inflight < self.max_inflight)
            return {
                "ready": ready,
                "model_id": self.loaded.spec.model_id,
                "model_loaded": self.loaded is not None,
                "shutting_down": self._shutting_down,
                "inflight": self._inflight,
                "max_inflight": self.max_inflight,
                "require_auth": self.require_auth,
            }
