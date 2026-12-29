"""AERION v2 UDP gateway and Python virtual ESP32 sender (loopback / LAN).

Supports genuine UDP datagrams, explicit model-version checking, NTP-style
cross-host clock-offset estimation, deadline-aware adaptive prefix selection,
acknowledgements, single bounded retry, duplicate suppression, reconnect/local
fallback, and structured JSON telemetry.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import socket
from threading import Event
import time
import numpy as np
from .model import DIMS
from .protocol_v2 import (
    ACK_ACCEPTED,
    ACK_DUPLICATE,
    ACK_EXPIRED,
    ACK_MODEL_MISMATCH,
    ClockSyncEstimator,
    FLAG_RETRY,
    MSG_ACK,
    MSG_DATA_LATENT,
    MSG_SYNC_REQ,
    MSG_SYNC_RESP,
    MSG_TELEMETRY,
    PacketV2,
    WIRE_OVERHEAD,
    model_code_for,
    pack_ack,
    pack_sync_req,
    pack_sync_resp,
    pack_telemetry,
    unpack_ack,
    unpack_sync_req,
    unpack_sync_resp,
    unpack_telemetry,
)
from .registry import DEFAULT_MODEL_ID, LoadedModel, load_model

FAULTS = ("clean", "drop_first_data", "drop_first_ack", "disconnect")


def now_ms() -> int:
    return time.monotonic_ns() // 1_000_000


class GatewayV2:
    """v2 UDP inference gateway with explicit model checking and duplicate suppression."""

    def __init__(self, loaded: LoadedModel, clock_fn=now_ms, clock_offset_ms: int = 0):
        self.loaded = loaded
        self.model_code = model_code_for(loaded.spec.model_id)
        self._clock_fn = clock_fn
        self._clock_offset_ms = int(clock_offset_ms)
        self._cache: dict[tuple[int, int], tuple[int, int, int, int]] = {}  # (stream,win) -> (rx, cls, prefix, model_code)
        self.telemetry_events: list[dict] = []
        self.inferences = 0
        self.duplicates = 0
        self.expired = 0
        self.model_mismatches = 0

    def gw_now(self) -> int:
        return int(self._clock_fn() + self._clock_offset_ms)

    def handle_wire(self, wire: bytes) -> tuple[bytes | None, dict]:
        rx_ms = self.gw_now()
        try:
            pkt = PacketV2.decode(wire)
        except ValueError as exc:
            return None, {"status": "invalid", "error": str(exc)}

        if pkt.msg_type == MSG_SYNC_REQ:
            t1 = unpack_sync_req(pkt.payload)
            tx_ms = self.gw_now()
            resp = PacketV2(
                msg_type=MSG_SYNC_RESP,
                model_code=self.model_code,
                stream=pkt.stream,
                window=pkt.window,
                deadline_ms=pkt.deadline_ms,
                payload=pack_sync_resp(t1, rx_ms, tx_ms),
            ).encode()
            return resp, {"status": "sync_resp", "stream": pkt.stream}

        if pkt.msg_type == MSG_TELEMETRY:
            tlm = unpack_telemetry(pkt.payload)
            rec = {"status": "telemetry", "stream": pkt.stream, "gw_ms": rx_ms, **tlm}
            self.telemetry_events.append(rec)
            return None, rec

        if pkt.msg_type != MSG_DATA_LATENT:
            return None, {"status": "unsupported_msg_type", "msg_type": pkt.msg_type}

        # Explicit model-version validation prevents silent cross-model decoding.
        if pkt.model_code != self.model_code:
            self.model_mismatches += 1
            ack_wire = PacketV2(
                msg_type=MSG_ACK,
                model_code=self.model_code,
                stream=pkt.stream,
                window=pkt.window,
                deadline_ms=pkt.deadline_ms,
                payload=pack_ack(rx_ms, 255, 0, ACK_MODEL_MISMATCH, self.model_code),
            ).encode()
            return ack_wire, {
                "status": "model_mismatch",
                "expected_model_code": self.model_code,
                "got_model_code": pkt.model_code,
            }

        if len(pkt.payload) not in DIMS:
            return None, {"status": "invalid_prefix_len", "len": len(pkt.payload)}

        key = (pkt.stream, pkt.window)
        if key in self._cache:
            self.duplicates += 1
            orig_rx, orig_cls, orig_prefix, orig_mcode = self._cache[key]
            ack_wire = PacketV2(
                msg_type=MSG_ACK,
                model_code=self.model_code,
                stream=pkt.stream,
                window=pkt.window,
                deadline_ms=pkt.deadline_ms,
                payload=pack_ack(orig_rx, orig_cls, orig_prefix, ACK_DUPLICATE, orig_mcode),
            ).encode()
            return ack_wire, {"status": "duplicate", "stream": pkt.stream, "window": pkt.window, "class_id": orig_cls}

        if rx_ms > pkt.deadline_ms:
            self.expired += 1
            ack_wire = PacketV2(
                msg_type=MSG_ACK,
                model_code=self.model_code,
                stream=pkt.stream,
                window=pkt.window,
                deadline_ms=pkt.deadline_ms,
                payload=pack_ack(rx_ms, 255, 0, ACK_EXPIRED, self.model_code),
            ).encode()
            return ack_wire, {"status": "expired", "stream": pkt.stream, "window": pkt.window}

        q = np.frombuffer(pkt.payload, dtype=np.int8).reshape(1, -1)
        probs = self.loaded.model.predict_latent(q)[0]
        class_id = int(probs.argmax())
        prefix = len(pkt.payload)
        self.inferences += 1
        self._cache[key] = (rx_ms, class_id, prefix, self.model_code)
        ack_wire = PacketV2(
            msg_type=MSG_ACK,
            model_code=self.model_code,
            stream=pkt.stream,
            window=pkt.window,
            deadline_ms=pkt.deadline_ms,
            payload=pack_ack(rx_ms, class_id, prefix, ACK_ACCEPTED, self.model_code),
        ).encode()
        return ack_wire, {
            "status": "accepted",
            "stream": pkt.stream,
            "window": pkt.window,
            "prefix_bytes": prefix,
            "class_id": class_id,
            "confidence": float(probs.max()),
        }


def choose_adaptive_prefix(model, q48: np.ndarray, budget_ms: float, est_rtt_ms: float, base_thr=0.80, mid_thr=0.90) -> int:
    """Select smallest sufficient latent prefix (8/24/48 B) respecting budget & confidence."""
    if budget_ms - est_rtt_ms * 0.5 < 10.0:
        return 8
    p8 = float(model.predict_latent(q48[:8].reshape(1, -1)).max())
    if p8 >= base_thr:
        return 8
    p24 = float(model.predict_latent(q48[:24].reshape(1, -1)).max())
    if p24 >= mid_thr or budget_ms < 50.0:
        return 24
    return 48


def _serve_loop(sock: socket.socket, gw: GatewayV2, stop: Event, fault: str):
    seen = set()
    packets = 0
    acks = 0
    sock.settimeout(0.02)
    while True:
        try:
            wire, addr = sock.recvfrom(2048)
        except socket.timeout:
            if stop.is_set():
                break
            continue
        packets += 1
        try:
            pkt = PacketV2.decode(wire)
        except ValueError:
            continue
        is_data = pkt.msg_type == MSG_DATA_LATENT
        key = (pkt.stream, pkt.window)
        first = is_data and (key not in seen)
        if is_data:
            seen.add(key)
        if is_data and fault == "disconnect":
            continue
        if first and fault == "drop_first_data":
            continue
        resp, event = gw.handle_wire(wire)
        if resp is None:
            continue
        if first and fault == "drop_first_ack":
            continue
        sock.sendto(resp, addr)
        if is_data:
            acks += 1
    return {"packets_rx": packets, "acks_tx": acks, "inferences": gw.inferences, "duplicates": gw.duplicates, "expired": gw.expired, "model_mismatches": gw.model_mismatches}


def run_virtual_esp32_trial(
    loaded: LoadedModel,
    windows_or_q: np.ndarray,
    y: np.ndarray,
    *,
    is_raw_windows: bool = False,
    fault: str = "clean",
    budget_ms: int = 150,
    gw_clock_offset_ms: int = 0,
    override_model_code: int | None = None,
    adaptive: bool = True,
) -> dict:
    """Run a Python virtual ESP32 sender against GatewayV2 over genuine OS UDP loopback."""
    if fault not in FAULTS:
        raise ValueError(f"unknown fault: {fault!r}")
    q_all = loaded.encode_windows(windows_or_q) if is_raw_windows else np.asarray(windows_or_q, dtype=np.int8)
    stream = secrets.randbits(32)
    mcode = model_code_for(loaded.spec.model_id) if override_model_code is None else int(override_model_code)
    clock = ClockSyncEstimator()
    gw = GatewayV2(loaded, clock_offset_ms=gw_clock_offset_ms)
    stop = Event()
    events = []
    retries = 0
    local_fallbacks = 0
    wire_bytes = 0
    latencies_ms = []

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as rx, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx:
        rx.bind(("127.0.0.1", 0))
        gw_addr = rx.getsockname()
        tx.bind(("127.0.0.1", 0))
        with ThreadPoolExecutor(1) as pool:
            worker = pool.submit(_serve_loop, rx, gw, stop, fault)
            try:
                # Cross-host NTP-style clock sync (handles arbitrary gw_clock_offset_ms!).
                t1 = now_ms()
                sync_pkt = PacketV2(MSG_SYNC_REQ, mcode, stream, 0, t1 + 200, pack_sync_req(t1)).encode()
                tx.sendto(sync_pkt, gw_addr)
                tx.settimeout(0.2)
                try:
                    raw_resp, _ = tx.recvfrom(2048)
                    t4 = now_ms()
                    srf = PacketV2.decode(raw_resp)
                    if srf.msg_type == MSG_SYNC_RESP:
                        rt1, rt2, rt3 = unpack_sync_resp(srf.payload)
                        clock.observe(rt1, rt2, rt3, t4)
                except socket.timeout:
                    pass

                for i, q48 in enumerate(q_all):
                    start = now_ms()
                    prefix = choose_adaptive_prefix(loaded.model, q48, budget_ms, clock.rtt_ms) if adaptive else 8
                    gw_deadline = clock.to_gateway_ms(start + budget_ms)
                    flags = 0
                    attempts = 0
                    confirmed = False
                    pred_cls = None
                    ack_status = None
                    retry_after = max(15, int(clock.rtt_ms * 1.5 + 15))
                    local_deadline = start + budget_ms

                    while now_ms() < local_deadline:
                        if attempts == 0 or (attempts == 1 and now_ms() >= start + retry_after):
                            if attempts == 1:
                                flags = FLAG_RETRY
                                retries += 1
                            wire = PacketV2(MSG_DATA_LATENT, mcode, stream, i, gw_deadline, q48[:prefix].tobytes(), flags=flags).encode()
                            tx.sendto(wire, gw_addr)
                            wire_bytes += len(wire) + 28
                            attempts += 1
                        rem = max(0.005, (local_deadline - now_ms()) / 1000.0)
                        tx.settimeout(min(rem, 0.02))
                        try:
                            raw_ack, _ = tx.recvfrom(2048)
                        except socket.timeout:
                            continue
                        af = PacketV2.decode(raw_ack)
                        if af.msg_type != MSG_ACK or af.stream != stream or af.window != i:
                            continue
                        ack = unpack_ack(af.payload)
                        ack_status = ack["status"]
                        if ack["status"] in (ACK_ACCEPTED, ACK_DUPLICATE):
                            confirmed = True
                            pred_cls = ack["class_id"]
                            latencies_ms.append(float(now_ms() - start))
                            break
                        if ack["status"] in (ACK_MODEL_MISMATCH, ACK_EXPIRED):
                            break

                    fallback_used = False
                    if not confirmed:
                        local_fallbacks += 1
                        fallback_used = True
                        pred_cls = int(loaded.model.predict_latent(q48[:prefix].reshape(1, -1)).argmax())

                    events.append({
                        "window": i,
                        "prefix_bytes": int(prefix),
                        "attempts": attempts,
                        "confirmed": confirmed,
                        "ack_status": ack_status,
                        "local_fallback": fallback_used,
                        "prediction": pred_cls,
                        "correct": bool(pred_cls == int(y[i])),
                    })

                # Send structured telemetry summary packet to gateway.
                tlm_wire = PacketV2(
                    MSG_TELEMETRY,
                    mcode,
                    stream,
                    len(q_all),
                    clock.to_gateway_ms(now_ms() + 500),
                    pack_telemetry(len(q_all), retries, 0, local_fallbacks, 0),
                ).encode()
                tx.sendto(tlm_wire, gw_addr)
                time.sleep(0.03)
            finally:
                stop.set()
            gw_stats = worker.result()

    return {
        "evidence_type": "virtual_esp32_udp_loopback",
        "model_id": loaded.spec.model_id,
        "model_code": mcode,
        "fault": fault,
        "adaptive": adaptive,
        "budget_ms": budget_ms,
        "windows": len(events),
        "confirmed": sum(e["confirmed"] for e in events),
        "retries": retries,
        "local_fallbacks": local_fallbacks,
        "wire_bytes_per_window": float(wire_bytes / max(1, len(events))),
        "latency_p50_ms": float(np.percentile(latencies_ms, 50)) if latencies_ms else None,
        "latency_p95_ms": float(np.percentile(latencies_ms, 95)) if latencies_ms else None,
        "clock_sync": clock.to_dict(),
        "expected_gw_clock_offset_ms": gw_clock_offset_ms,
        "gateway_stats": gw_stats,
        "events": events,
    }


def main():
    p = argparse.ArgumentParser(description="Run Python virtual ESP32 v2 UDP loopback trial.")
    p.add_argument("--model", default=DEFAULT_MODEL_ID)
    p.add_argument("--windows", type=int, default=16)
    p.add_argument("--fault", choices=FAULTS, default="clean")
    p.add_argument("--offset-ms", type=int, default=12345, help="Simulated gateway clock offset (ms).")
    p.add_argument("--output", default=None)
    a = p.parse_args()

    loaded = load_model(a.model)
    with np.load(loaded.resolved_path.with_name("test_latents.npz"), allow_pickle=False) as z:
        idx = np.linspace(0, len(z["q"]) - 1, min(a.windows, len(z["q"])), dtype=int)
        q, y = z["q"][idx], z["y"][idx]

    report = run_virtual_esp32_trial(
        loaded, q, y, fault=a.fault, gw_clock_offset_ms=a.offset_ms, adaptive=True
    )
    if a.output:
        Path(a.output).parent.mkdir(parents=True, exist_ok=True)
        Path(a.output).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "events"}, indent=2))


if __name__ == "__main__":
    main()
