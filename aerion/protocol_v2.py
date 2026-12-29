"""AERION v2 binary UDP protocol, cross-host clock sync, and telemetry payloads.

Preserves v1 (aerion.protocol) untouched. v2 adds explicit message types,
model-version identification, flags (retry / local fallback / fragmentation),
NTP-style clock-offset estimation, and structured device telemetry.

Wire layout (big-endian / network byte order):
  Header (28 bytes): !4sBBBBIIQHH
    magic(4)="AERN", version(1)=2, msg_type(1), model_code(1), flags(1),
    stream(4), window(4), deadline_ms(8), layer_or_frag(2), payload_len(2)
  Payload (0..1200 bytes)
  CRC32 trailer (4 bytes): !I over header + payload
"""
from collections import deque
from dataclasses import dataclass
import struct
import zlib

MAGIC = b"AERN"
VERSION = 2
MAX_PAYLOAD = 1200

HEADER = struct.Struct("!4sBBBBIIQHH")
CRC = struct.Struct("!I")
HEADER_SIZE = HEADER.size      # 28 bytes
CRC_SIZE = CRC.size            # 4 bytes
APP_OVERHEAD = HEADER_SIZE + CRC_SIZE  # 32 bytes
IP_UDP_OVERHEAD = 28           # IPv4 (no options) + UDP
WIRE_OVERHEAD = APP_OVERHEAD + IP_UDP_OVERHEAD  # 60 bytes

# Message types
MSG_DATA_LATENT = 1
MSG_ACK = 2
MSG_SYNC_REQ = 3
MSG_SYNC_RESP = 4
MSG_TELEMETRY = 5
MSG_DATA_RAW = 6

# Flags
FLAG_RETRY = 0x01
FLAG_LOCAL_FALLBACK = 0x02
FLAG_FRAGMENTED = 0x04

# ACK status codes
ACK_ACCEPTED = 0
ACK_DUPLICATE = 1
ACK_EXPIRED = 2
ACK_MODEL_MISMATCH = 3

# Explicit model code registry synced with aerion.registry.MODEL_REGISTRY
MODEL_CODE_BY_ID = {
    "v0.6_baseline": 0,
    "orient_robust_uci_clean": 1,
    "hybrid_uci_clean": 2,
    "orient_robust_uci_aug": 3,
    "hybrid_uci_aug": 4,
    "orient_robust_combined": 5,
    "hybrid_combined": 6,
    "orient_robust_hhar_device_holdout": 7,
}
MODEL_ID_BY_CODE = {v: k for k, v in MODEL_CODE_BY_ID.items()}
MODEL_CODE_CUSTOM = 255

# Control/telemetry payload structs
ACK_PAYLOAD = struct.Struct("!4sQBHBB")       # 17 bytes: tag, rx_gw_ms, class_id, prefix_bytes, status, model_code
SYNC_REQ_PAYLOAD = struct.Struct("!4sQ")     # 12 bytes: tag, t1_client_ms
SYNC_RESP_PAYLOAD = struct.Struct("!4sQQQ")  # 28 bytes: tag, t1, t2_gw_rx, t3_gw_tx
TELEMETRY_PAYLOAD = struct.Struct("!4sIIIHH")# 20 bytes: tag, windows_total, retries, reconnects, fallbacks, heap_kb


def model_code_for(model_id: str) -> int:
    return MODEL_CODE_BY_ID.get(model_id, MODEL_CODE_CUSTOM)


@dataclass(frozen=True)
class PacketV2:
    msg_type: int
    model_code: int
    stream: int
    window: int
    deadline_ms: int
    payload: bytes = b""
    flags: int = 0
    layer_or_frag: int = 0

    def encode(self) -> bytes:
        if not 0 <= self.msg_type <= 255 or not 0 <= self.model_code <= 255:
            raise ValueError("invalid msg_type or model_code")
        if not 0 <= self.flags <= 255 or not 0 <= self.layer_or_frag <= 65535:
            raise ValueError("invalid flags or layer_or_frag")
        if len(self.payload) > MAX_PAYLOAD:
            raise ValueError(f"payload exceeds {MAX_PAYLOAD} bytes")
        body = HEADER.pack(
            MAGIC,
            VERSION,
            self.msg_type,
            self.model_code,
            self.flags,
            self.stream,
            self.window,
            self.deadline_ms,
            self.layer_or_frag,
            len(self.payload),
        ) + self.payload
        return body + CRC.pack(zlib.crc32(body) & 0xFFFFFFFF)

    @classmethod
    def decode(cls, wire: bytes) -> "PacketV2":
        if len(wire) < APP_OVERHEAD:
            raise ValueError("truncated v2 frame")
        magic, ver, mtype, mcode, flags, stream, window, deadline, layer, size = HEADER.unpack_from(wire)
        if magic != MAGIC or ver != VERSION:
            raise ValueError("invalid v2 magic or version")
        if size > MAX_PAYLOAD or len(wire) != HEADER_SIZE + size + CRC_SIZE:
            raise ValueError("invalid v2 length")
        body = wire[:-CRC_SIZE]
        expected_crc = CRC.unpack(wire[-CRC_SIZE:])[0]
        if (zlib.crc32(body) & 0xFFFFFFFF) != expected_crc:
            raise ValueError("invalid v2 checksum")
        return cls(
            msg_type=mtype,
            model_code=mcode,
            stream=stream,
            window=window,
            deadline_ms=deadline,
            payload=body[HEADER_SIZE:],
            flags=flags,
            layer_or_frag=layer,
        )


def pack_ack(rx_gw_ms: int, class_id: int, prefix_bytes: int, status: int, model_code: int) -> bytes:
    return ACK_PAYLOAD.pack(b"ACK2", int(rx_gw_ms), int(class_id), int(prefix_bytes), int(status), int(model_code))


def unpack_ack(payload: bytes) -> dict:
    if len(payload) != ACK_PAYLOAD.size:
        raise ValueError("invalid ACK2 payload length")
    tag, rx_gw_ms, class_id, prefix_bytes, status, model_code = ACK_PAYLOAD.unpack(payload)
    if tag != b"ACK2":
        raise ValueError("invalid ACK2 tag")
    return {
        "rx_gw_ms": int(rx_gw_ms),
        "class_id": int(class_id),
        "prefix_bytes": int(prefix_bytes),
        "status": int(status),
        "model_code": int(model_code),
    }


def pack_sync_req(t1_ms: int) -> bytes:
    return SYNC_REQ_PAYLOAD.pack(b"SYNQ", int(t1_ms))


def unpack_sync_req(payload: bytes) -> int:
    if len(payload) != SYNC_REQ_PAYLOAD.size:
        raise ValueError("invalid SYNQ payload length")
    tag, t1 = SYNC_REQ_PAYLOAD.unpack(payload)
    if tag != b"SYNQ":
        raise ValueError("invalid SYNQ tag")
    return int(t1)


def pack_sync_resp(t1_ms: int, t2_ms: int, t3_ms: int) -> bytes:
    return SYNC_RESP_PAYLOAD.pack(b"SYNR", int(t1_ms), int(t2_ms), int(t3_ms))


def unpack_sync_resp(payload: bytes) -> tuple[int, int, int]:
    if len(payload) != SYNC_RESP_PAYLOAD.size:
        raise ValueError("invalid SYNR payload length")
    tag, t1, t2, t3 = SYNC_RESP_PAYLOAD.unpack(payload)
    if tag != b"SYNR":
        raise ValueError("invalid SYNR tag")
    return int(t1), int(t2), int(t3)


def pack_telemetry(windows_total: int, retries: int, reconnects: int, fallbacks: int, heap_free_kb: int = 0) -> bytes:
    return TELEMETRY_PAYLOAD.pack(
        b"TLM2",
        int(windows_total),
        int(retries),
        int(reconnects),
        min(65535, int(fallbacks)),
        min(65535, int(heap_free_kb)),
    )


def unpack_telemetry(payload: bytes) -> dict:
    if len(payload) != TELEMETRY_PAYLOAD.size:
        raise ValueError("invalid TLM2 payload length")
    tag, total, retries, reconnects, fallbacks, heap_kb = TELEMETRY_PAYLOAD.unpack(payload)
    if tag != b"TLM2":
        raise ValueError("invalid TLM2 tag")
    return {
        "windows_total": int(total),
        "retries": int(retries),
        "reconnects": int(reconnects),
        "local_fallbacks": int(fallbacks),
        "heap_free_kb": int(heap_kb),
    }


class ClockSyncEstimator:
    """NTP-style cross-host clock-offset & RTT estimator using median-of-recent samples.

    Sign convention:
      gateway_time_ms ~= client_time_ms + offset_ms
    """
    def __init__(self, window_size: int = 5):
        self._samples = deque(maxlen=window_size)
        self.offset_ms = 0.0
        self.rtt_ms = 40.0
        self.uncertainty_ms = 20.0
        self.synced = False

    def observe(self, t1_client_ms: float, t2_gw_rx_ms: float, t3_gw_tx_ms: float, t4_client_ms: float):
        rtt = max(0.0, (t4_client_ms - t1_client_ms) - (t3_gw_tx_ms - t2_gw_rx_ms))
        offset = 0.5 * ((t2_gw_rx_ms - t1_client_ms) + (t3_gw_tx_ms - t4_client_ms))
        self._samples.append((rtt, offset))
        # Prefer minimum-RTT sample for tightest offset bound (standard NTP clock filter).
        best_rtt, best_offset = min(self._samples, key=lambda pair: pair[0])
        self.rtt_ms = float(best_rtt)
        self.offset_ms = float(best_offset)
        self.uncertainty_ms = float(best_rtt * 0.5)
        self.synced = True
        return self.offset_ms, self.rtt_ms

    def to_gateway_ms(self, client_ms: float) -> int:
        return int(round(client_ms + self.offset_ms))

    def to_dict(self) -> dict:
        return {
            "synced": self.synced,
            "offset_ms": self.offset_ms,
            "rtt_ms": self.rtt_ms,
            "uncertainty_ms": self.uncertainty_ms,
            "samples": len(self._samples),
        }
