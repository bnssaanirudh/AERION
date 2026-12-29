"""AERION v0.9 — Authenticated device sessions, replay protection, clock rollover,
credential validation, structured logging, and repo secret scanning.

Uses audited Python stdlib cryptographic primitives (HKDF-SHA256 built on RFC 5869
HMAC-SHA256, constant-time hmac.compare_digest, CSPRNG secrets.token_bytes) so
no custom ciphers or unpinned runtime dependencies are introduced.
"""
from collections import OrderedDict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import json
import math
from pathlib import Path
import re
import secrets
import struct
import threading
import time

ENV_VERSION = 9
ENV_MAGIC = b"ASV9"
ENV_HEADER = struct.Struct("!4sB8sQH")   # 23 bytes: magic(4), ver(1), session_id(8), seq(8), inner_len(2)
ENV_TAG_SIZE = 16                         # Truncated HMAC-SHA256 (128-bit security)
ENV_MAX_INNER = 1232                      # PacketV2 max (28 + 1200 + 4)
ENV_MIN_SIZE = ENV_HEADER.size + ENV_TAG_SIZE
HELLO_MAGIC = b"ASH9"
HELLO_HEADER = struct.Struct("!4sBB16s")       # 22 bytes: magic(4), ver(1), dev_id_len(1), client_nonce(16)
OK_MAGIC = b"ASO9"
OK_BODY = struct.Struct("!4sB8s16s16sI")      # 49 bytes: magic(4), ver(1), sid(8), c_nonce(16), s_nonce(16), ttl_s(4)
OK_SIZE = OK_BODY.size + ENV_TAG_SIZE         # 65 bytes
U32_MOD = 1 << 32
U32_HALF = 1 << 31

WEAK_PASSWORDS = {"", "password", "changeme", "admin", "12345678", "aerion", "default", "secret"}
SECRET_PATTERNS = (
    ("aws_access_key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("github_pat", re.compile(r"ghp_[A-Za-z0-9]{36}")),
    ("private_key", re.compile(r"BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY")),
    ("hardcoded_wifi_pass", re.compile(r'#define\s+AERION_WIFI_PASS\s+"([^"]+)"')),
    ("hardcoded_psk", re.compile(r'#define\s+AERION_PSK\s+"([^"]+)"')),
)


class SecurityError(ValueError):
    """Explicit structured security/validation error with machine-readable code."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


def hkdf_sha256(ikm: bytes, salt: bytes, info: bytes, length: int = 32) -> bytes:
    """RFC 5869 HKDF using stdlib HMAC-SHA256."""
    if not isinstance(ikm, (bytes, bytearray)) or not ikm:
        raise ValueError("ikm must be non-empty bytes")
    if length < 1 or length > 255 * 32:
        raise ValueError("invalid HKDF output length")
    prk = hmac.new(salt or (b"\x00" * 32), ikm, hashlib.sha256).digest()
    okm = bytearray()
    prev = b""
    counter = 1
    while len(okm) < length:
        prev = hmac.new(prk, prev + info + bytes([counter]), hashlib.sha256).digest()
        okm.extend(prev)
        counter += 1
    return bytes(okm[:length])


def validate_psk(psk: bytes) -> None:
    if not isinstance(psk, (bytes, bytearray)) or len(psk) < 16:
        raise SecurityError("ERR_WEAK_PSK", "PSK must be >= 16 bytes")
    if psk.decode("utf-8", errors="ignore").strip().lower() in WEAK_PASSWORDS:
        raise SecurityError("ERR_WEAK_PSK", "PSK matches a known weak/placeholder password")


def validate_wifi_credentials(ssid: str, password: str) -> None:
    if not isinstance(ssid, str) or not 1 <= len(ssid) <= 32:
        raise SecurityError("ERR_INVALID_SSID", "SSID length must be 1..32 bytes")
    if not isinstance(password, str) or len(password) < 8 or password.strip().lower() in WEAK_PASSWORDS:
        raise SecurityError("ERR_WEAK_WIFI_PASS", "Wi-Fi password must be >= 8 chars and non-placeholder")


def unwrap_u32_ms(prev_ms: int | None, cur_u32_ms: int) -> int:
    """Monotonically unwrap a 32-bit wrapping millisecond counter (~49.7-day rollover)."""
    cur = int(cur_u32_ms) & 0xFFFFFFFF
    if prev_ms is None:
        return cur
    prev_mod = prev_ms & 0xFFFFFFFF
    delta = (cur - prev_mod) & 0xFFFFFFFF
    if delta < U32_HALF:
        return prev_ms + delta
    # Backward step (e.g. slight out-of-order or small discontinuity)
    return max(0, prev_ms - (U32_MOD - delta))


def safe_deadline_delta_ms(deadline_ms: int, now_ms: int, max_abs_delta_ms: int = 3_600_000) -> int:
    """Compute deadline - now rejecting absurd clock discontinuities."""
    if not (isinstance(deadline_ms, int) and isinstance(now_ms, int)):
        raise SecurityError("ERR_INVALID_TIMESTAMP", "timestamps must be integers")
    if deadline_ms < 0 or now_ms < 0:
        raise SecurityError("ERR_INVALID_TIMESTAMP", "negative timestamp rejected")
    delta = deadline_ms - now_ms
    if abs(delta) > max_abs_delta_ms:
        raise SecurityError("ERR_CLOCK_DISCONTINUITY", f"clock delta {delta}ms exceeds +/-{max_abs_delta_ms}ms")
    return delta


class ReplayWindow:
    """RFC 6479-style 64-packet sliding-window replay protector."""

    def __init__(self, width: int = 64):
        self.width = int(width)
        self.highest_seq: int = -1
        self.bitmap: int = 0

    def check_and_record(self, seq: int) -> bool:
        if seq < 0:
            return False
        if self.highest_seq < 0:
            self.highest_seq = seq
            self.bitmap = 1
            return True
        if seq > self.highest_seq:
            shift = seq - self.highest_seq
            if shift >= self.width:
                self.bitmap = 1
            else:
                self.bitmap = ((self.bitmap << shift) | 1) & ((1 << self.width) - 1)
            self.highest_seq = seq
            return True
        diff = self.highest_seq - seq
        if diff >= self.width:
            return False  # Too old -> replay rejected
        bit = 1 << diff
        if self.bitmap & bit:
            return False  # Duplicate -> replay rejected
        self.bitmap |= bit
        return True

    def to_dict(self) -> dict:
        return {"width": self.width, "highest_seq": self.highest_seq, "bitmap": self.bitmap}

    @classmethod
    def from_dict(cls, d: dict) -> "ReplayWindow":
        rw = cls(int(d.get("width", 64)))
        rw.highest_seq = int(d.get("highest_seq", -1))
        rw.bitmap = int(d.get("bitmap", 0))
        return rw


@dataclass
class DeviceSession:
    session_id: bytes
    device_id: str
    key: bytes
    created_s: float
    expires_s: float
    last_seen_s: float
    replay: ReplayWindow
    last_u32_ms: int | None = None
    unwrapped_ms: int | None = None
    tx_seq: int = 0

    def next_tx_seq(self) -> int:
        s = self.tx_seq
        self.tx_seq += 1
        return s

    def is_expired(self, now_s: float) -> bool:
        return now_s >= self.expires_s

    def to_safe_dict(self) -> dict:
        """Persist session metadata WITHOUT exposing raw key bytes."""
        return {
            "session_id_hex": self.session_id.hex(),
            "device_id": self.device_id,
            "created_s": self.created_s,
            "expires_s": self.expires_s,
            "last_seen_s": self.last_seen_s,
            "replay": self.replay.to_dict(),
            "last_u32_ms": self.last_u32_ms,
        }


class SessionManager:
    """Bounded, expiring, HKDF-SHA256 authenticated device session registry."""

    def __init__(
        self,
        psk: bytes,
        *,
        ttl_s: float = 300.0,
        max_devices: int = 64,
        clock_fn=time.monotonic,
    ):
        validate_psk(psk)
        if ttl_s <= 0 or max_devices < 1:
            raise ValueError("ttl_s > 0 and max_devices >= 1 required")
        self._psk = bytes(psk)
        self.ttl_s = float(ttl_s)
        self.max_devices = int(max_devices)
        self._clock = clock_fn
        self._sessions: OrderedDict[bytes, DeviceSession] = OrderedDict()
        self._by_device: dict[str, bytes] = {}
        self.evictions = 0
        self.expirations = 0
        self.replays_rejected = 0
        self.auth_failures = 0

    def _evict_expired(self, now_s: float) -> None:
        expired_ids = [sid for sid, s in self._sessions.items() if s.is_expired(now_s)]
        for sid in expired_ids:
            sess = self._sessions.pop(sid, None)
            if sess:
                self._by_device.pop(sess.device_id, None)
                self.expirations += 1

    def create_session(self, device_id: str, client_nonce: bytes, server_nonce: bytes | None = None) -> tuple[DeviceSession, bytes]:
        if not isinstance(device_id, str) or not 1 <= len(device_id) <= 64:
            raise SecurityError("ERR_INVALID_DEVICE_ID", "device_id must be 1..64 chars")
        if not isinstance(client_nonce, (bytes, bytearray)) or len(client_nonce) < 16:
            raise SecurityError("ERR_INVALID_NONCE", "client_nonce must be >= 16 bytes")
        now_s = float(self._clock())
        self._evict_expired(now_s)

        # Device reconnect/reboot replaces any prior session cleanly.
        old_sid = self._by_device.pop(device_id, None)
        if old_sid is not None:
            self._sessions.pop(old_sid, None)

        while len(self._sessions) >= self.max_devices:
            _, evicted = self._sessions.popitem(last=False)
            self._by_device.pop(evicted.device_id, None)
            self.evictions += 1

        srv_nonce = bytes(server_nonce) if server_nonce is not None else secrets.token_bytes(16)
        session_id = secrets.token_bytes(8)
        key = hkdf_sha256(
            self._psk,
            salt=bytes(client_nonce) + srv_nonce,
            info=b"AERION-V09-SESS:" + device_id.encode("utf-8"),
            length=32,
        )
        sess = DeviceSession(
            session_id=session_id,
            device_id=device_id,
            key=key,
            created_s=now_s,
            expires_s=now_s + self.ttl_s,
            last_seen_s=now_s,
            replay=ReplayWindow(64),
        )
        self._sessions[session_id] = sess
        self._by_device[device_id] = session_id
        return sess, srv_nonce

    def wrap(self, session: DeviceSession, seq: int, inner_wire: bytes) -> bytes:
        if not 0 <= seq <= 0xFFFFFFFFFFFFFFFF:
            raise SecurityError("ERR_INVALID_SEQ", "sequence out of uint64 bounds")
        if not isinstance(inner_wire, (bytes, bytearray)) or len(inner_wire) > ENV_MAX_INNER or len(inner_wire) == 0:
            raise SecurityError("ERR_INVALID_LENGTH", "inner packet length invalid")
        hdr = ENV_HEADER.pack(ENV_MAGIC, ENV_VERSION, session.session_id, seq, len(inner_wire))
        body = hdr + bytes(inner_wire)
        tag = hmac.new(session.key, body, hashlib.sha256).digest()[:ENV_TAG_SIZE]
        return body + tag

    def unwrap_and_verify(self, envelope: bytes) -> tuple[DeviceSession, int, bytes]:
        if not isinstance(envelope, (bytes, bytearray)) or len(envelope) < ENV_MIN_SIZE:
            self.auth_failures += 1
            raise SecurityError("ERR_MALFORMED_ENVELOPE", "truncated authenticated envelope")
        magic, ver, sid, seq, inner_len = ENV_HEADER.unpack_from(envelope)
        if magic != ENV_MAGIC or ver != ENV_VERSION:
            self.auth_failures += 1
            raise SecurityError("ERR_BAD_MAGIC_VERSION", "invalid envelope magic or version")
        if inner_len == 0 or inner_len > ENV_MAX_INNER or len(envelope) != ENV_HEADER.size + inner_len + ENV_TAG_SIZE:
            self.auth_failures += 1
            raise SecurityError("ERR_INVALID_LENGTH", "envelope length mismatch")

        now_s = float(self._clock())
        sess = self._sessions.get(sid)
        if sess is None:
            self.auth_failures += 1
            raise SecurityError("ERR_UNKNOWN_SESSION", "unknown or evicted session_id")
        if sess.is_expired(now_s):
            self._sessions.pop(sid, None)
            self._by_device.pop(sess.device_id, None)
            self.expirations += 1
            raise SecurityError("ERR_SESSION_EXPIRED", "session expired")

        body = bytes(envelope[:-ENV_TAG_SIZE])
        got_tag = bytes(envelope[-ENV_TAG_SIZE:])
        exp_tag = hmac.new(sess.key, body, hashlib.sha256).digest()[:ENV_TAG_SIZE]
        if not hmac.compare_digest(got_tag, exp_tag):
            self.auth_failures += 1
            raise SecurityError("ERR_BAD_MAC", "authentication tag mismatch")

        if not sess.replay.check_and_record(seq):
            self.replays_rejected += 1
            raise SecurityError("ERR_REPLAY_DETECTED", f"replayed or stale sequence {seq}")

        sess.last_seen_s = now_s
        self._sessions.move_to_end(sid)
        return sess, int(seq), body[ENV_HEADER.size:]

    @property
    def active_count(self) -> int:
        return len(self._sessions)


class StructuredLogger:
    """Thread-safe bounded structured JSON event/error logger (never logs secrets)."""

    def __init__(self, max_entries: int = 512):
        self._lock = threading.Lock()
        self._entries: deque[dict] = deque(maxlen=max_entries)

    def log(self, level: str, event: str, **fields) -> dict:
        # Redact any accidentally passed credential field names.
        safe_fields = {}
        for k, v in fields.items():
            kl = k.lower()
            if any(s in kl for s in ("pass", "psk", "secret", "token", "key")):
                safe_fields[k] = "[REDACTED]"
            elif isinstance(v, float) and not math.isfinite(v):
                safe_fields[k] = str(v)
            else:
                safe_fields[k] = v
        rec = {
            "ts_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": str(level).upper(),
            "event": str(event),
            **safe_fields,
        }
        with self._lock:
            self._entries.append(rec)
        return rec

    def recent(self, limit: int = 50) -> list[dict]:
        with self._lock:
            return list(self._entries)[-limit:]

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


def encode_auth_hello(psk: bytes, device_id: str, client_nonce: bytes) -> bytes:
    """Build PSK-authenticated ASH9 session-establishment request."""
    validate_psk(psk)
    dev_b = device_id.encode("utf-8")
    if not 1 <= len(dev_b) <= 64:
        raise SecurityError("ERR_INVALID_DEVICE_ID", "device_id UTF-8 length must be 1..64")
    if not isinstance(client_nonce, (bytes, bytearray)) or len(client_nonce) != 16:
        raise SecurityError("ERR_INVALID_NONCE", "client_nonce must be exactly 16 bytes")
    body = HELLO_HEADER.pack(HELLO_MAGIC, ENV_VERSION, len(dev_b), bytes(client_nonce)) + dev_b
    tag = hmac.new(bytes(psk), body, hashlib.sha256).digest()[:ENV_TAG_SIZE]
    return body + tag


def decode_auth_hello(psk: bytes, wire: bytes) -> tuple[str, bytes]:
    """Verify and unpack ASH9 request using constant-time PSK HMAC-SHA256."""
    validate_psk(psk)
    if not isinstance(wire, (bytes, bytearray)) or len(wire) < HELLO_HEADER.size + ENV_TAG_SIZE + 1:
        raise SecurityError("ERR_MALFORMED_HELLO", "truncated ASH9 frame")
    magic, ver, dev_len, c_nonce = HELLO_HEADER.unpack_from(wire)
    if magic != HELLO_MAGIC or ver != ENV_VERSION:
        raise SecurityError("ERR_BAD_MAGIC_VERSION", "invalid ASH9 magic or version")
    if not 1 <= dev_len <= 64 or len(wire) != HELLO_HEADER.size + dev_len + ENV_TAG_SIZE:
        raise SecurityError("ERR_INVALID_LENGTH", "ASH9 length mismatch")
    body = bytes(wire[:-ENV_TAG_SIZE])
    got_tag = bytes(wire[-ENV_TAG_SIZE:])
    exp_tag = hmac.new(bytes(psk), body, hashlib.sha256).digest()[:ENV_TAG_SIZE]
    if not hmac.compare_digest(got_tag, exp_tag):
        raise SecurityError("ERR_BAD_MAC", "ASH9 authentication tag mismatch")
    try:
        dev_id = body[HELLO_HEADER.size:].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SecurityError("ERR_INVALID_DEVICE_ID", "device_id is not valid UTF-8") from exc
    return dev_id, bytes(c_nonce)


def encode_auth_ok(psk: bytes, session_id: bytes, client_nonce: bytes, server_nonce: bytes, ttl_s: int) -> bytes:
    """Build PSK-authenticated ASO9 session-establishment response."""
    validate_psk(psk)
    if len(session_id) != 8 or len(client_nonce) != 16 or len(server_nonce) != 16:
        raise SecurityError("ERR_INVALID_LENGTH", "invalid ASO9 field length")
    if not 1 <= int(ttl_s) <= 0xFFFFFFFF:
        raise SecurityError("ERR_INVALID_TTL", "ttl_s out of uint32 range")
    body = OK_BODY.pack(OK_MAGIC, ENV_VERSION, bytes(session_id), bytes(client_nonce), bytes(server_nonce), int(ttl_s))
    tag = hmac.new(bytes(psk), body, hashlib.sha256).digest()[:ENV_TAG_SIZE]
    return body + tag


def decode_auth_ok(psk: bytes, wire: bytes, expected_client_nonce: bytes) -> dict:
    """Verify and unpack ASO9 response binding it to the caller's client_nonce."""
    validate_psk(psk)
    if not isinstance(wire, (bytes, bytearray)) or len(wire) != OK_SIZE:
        raise SecurityError("ERR_MALFORMED_OK", "invalid ASO9 length")
    magic, ver, sid, c_nonce, s_nonce, ttl_s = OK_BODY.unpack_from(wire)
    if magic != OK_MAGIC or ver != ENV_VERSION:
        raise SecurityError("ERR_BAD_MAGIC_VERSION", "invalid ASO9 magic or version")
    body = bytes(wire[:-ENV_TAG_SIZE])
    got_tag = bytes(wire[-ENV_TAG_SIZE:])
    exp_tag = hmac.new(bytes(psk), body, hashlib.sha256).digest()[:ENV_TAG_SIZE]
    if not hmac.compare_digest(got_tag, exp_tag):
        raise SecurityError("ERR_BAD_MAC", "ASO9 authentication tag mismatch")
    if not hmac.compare_digest(bytes(c_nonce), bytes(expected_client_nonce)):
        raise SecurityError("ERR_NONCE_MISMATCH", "ASO9 client_nonce mismatch")
    return {
        "session_id": bytes(sid),
        "client_nonce": bytes(c_nonce),
        "server_nonce": bytes(s_nonce),
        "ttl_s": int(ttl_s),
    }


def scan_for_secrets(root: str | Path = ".") -> list[dict]:
    """Scan repository source/config/doc files for likely hardcoded secrets."""
    base = Path(root)
    exts = {".py", ".h", ".ino", ".json", ".yml", ".yaml", ".md", ".sh", ".ps1", ".txt", ".ini"}
    findings = []
    for p in base.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or ".pio" in p.parts:
            continue
        if p.name == "wifi_secrets.h" or p.name == "security_v09.py" or p.suffix not in exts:
            continue
        if p.stat().st_size > 2_000_000:
            continue
        text = p.read_text(encoding="utf-8", errors="ignore")
        for line_no, line in enumerate(text.splitlines(), 1):
            for pat_name, rx in SECRET_PATTERNS:
                m = rx.search(line)
                if m:
                    # Allow empty placeholder or example tokens
                    if pat_name in ("hardcoded_wifi_pass", "hardcoded_psk") and m.group(1) in ("", "YOUR_WIFI_PASSWORD", "CHANGE_ME"):
                        continue
                    findings.append({"file": str(p.relative_to(base)), "line": line_no, "pattern": pat_name})
    return findings
