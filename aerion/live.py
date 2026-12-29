"""Same-host UDP experiment with feedback, one retry and fault injection."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import secrets
import socket
import struct
from threading import Event
import time

import numpy as np

from .model import Encoder
from .packed_gateway import PackedGateway
from .protocol import Packet
from .recovery import DelayEstimate
from .transport import Receiver

ACK = struct.Struct("!4sQB")
FAULTS = ("clean", "drop_data", "drop_ack", "blackout")


def clock():
    return time.monotonic_ns() // 1_000_000


def acknowledgement(packet, received, label):
    body = ACK.pack(b"ACK1", received, label)
    return Packet(packet.stream, packet.window, 0, packet.deadline_ms, body).encode()


def validate(wire, packet, start, now):
    try:
        reply = Packet.decode(wire)
        tag, arrival, label = ACK.unpack(reply.payload)
    except (ValueError, struct.error):
        return None
    if (reply.stream, reply.window, reply.layer, reply.deadline_ms) != (
            packet.stream, packet.window, 0, packet.deadline_ms):
        return None
    if tag != b"ACK1" or label >= 6 or not start <= arrival <= now <= packet.deadline_ms:
        return None
    return arrival, label


def exchange(sock, packet, start, estimate, retry):
    """Only sample timing for unambiguous first attempts."""
    wire = packet.encode()
    deadline = packet.deadline_ms
    delay = estimate.retry_at(deadline - start) if retry else None
    due = start + max(10, delay) if delay is not None else deadline
    attempts = 0
    if clock() < deadline:
        sock.send(wire)
        attempts = 1
    while True:
        now = clock()
        if now >= deadline:
            return dict(attempts=attempts, confirmed=False)
        if now >= due:
            if attempts == 1 and now + estimate.delivery + 5 <= deadline:
                sock.send(wire)
                attempts += 1
            due = deadline
            continue
        sock.settimeout((due - now) / 1000)
        try:
            reply = sock.recv(2048)
        except socket.timeout:
            continue
        now = clock()
        parsed = validate(reply, packet, start, now)
        if parsed is None:
            continue
        arrival, label = parsed
        if attempts == 1:
            estimate.observe(max(1, arrival - start), max(1, now - start))
        return dict(attempts=attempts, confirmed=True, label=label, elapsed_ms=now-start)


def serve(sock, model, stop, fault):
    gateway = PackedGateway(model, Receiver())
    records = {}
    seen = set()
    duplicates = acks = packets = 0
    sock.settimeout(.02)
    while True:
        try:
            wire = sock.recv(2048)
        except socket.timeout:
            if stop.is_set():
                break
            continue
        packets += 1
        try:
            p = Packet.decode(wire)
        except ValueError:
            continue
        key = (p.stream, p.window)
        first = key not in seen
        seen.add(key)
        if fault == "blackout" or (first and fault == "drop_data"):
            continue
        received = clock()
        event = gateway.ingest(wire, received)
        if event["status"] == "accepted":
            if key in records:
                raise RuntimeError("repeated inference")
            records[key] = (received, event["class_id"], clock())
        elif event["status"] == "duplicate":
            duplicates += 1
        else:
            continue
        arrival, label, finished = records[key]
        if finished > p.deadline_ms or (first and fault == "drop_ack"):
            continue
        sock.send(acknowledgement(p, arrival, label))
        acks += 1
    return records, duplicates, acks, packets


def trial(model, q, y, fault="clean", retry=True, budget=150, on_event=None):
    if fault not in FAULTS or not 1 <= len(q) == len(y) <= 2947 or budget <= 0:
        raise ValueError("invalid experiment")
    stream = secrets.randbits(32)
    estimate = DelayEstimate()
    events = []
    stop = Event()
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx, socket.socket(
            socket.AF_INET, socket.SOCK_DGRAM) as rx, ThreadPoolExecutor(1) as pool:
        for sock in (tx, rx):
            sock.bind(("127.0.0.1", 0))
        tx.connect(rx.getsockname())
        rx.connect(tx.getsockname())
        worker = pool.submit(serve, rx, model, stop, fault)
        try:
            for i, latent in enumerate(q):
                start = clock()
                p = Packet(stream, i, 0, start + budget, latent[:8].tobytes())
                result = exchange(tx, p, start, estimate, retry)
                events.append(dict(window=i, **result))
                if on_event is not None:
                    on_event(events[-1].copy())
        finally:
            stop.set()
        records, duplicates, acks, packets = worker.result()
    for event in events:
        i = event["window"]
        rec = records.get((stream, i))
        event["inferred"] = rec is not None
        if rec:
            event["prediction"] = rec[1]
            event["correct"] = bool(rec[1] == y[i])
        if event["confirmed"] and (not rec or event["label"] != rec[1]):
            raise RuntimeError("feedback mismatch")
    attempts = sum(e["attempts"] for e in events)
    return dict(fault=fault, retry=retry, budget_ms=budget, windows=len(events),
                confirmed=sum(e["confirmed"] for e in events), inferences=len(records),
                retries=sum(e["attempts"] == 2 for e in events), duplicates=duplicates,
                sent=attempts, received=packets, acks=acks,
                application_bytes=36*attempts+(28+ACK.size)*acks, events=events)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", type=int, default=12)
    parser.add_argument("--output", type=Path, default=Path("live.json"))
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    parser.add_argument("--model", default=None, help="Optional registry model ID or checkpoint path (default: v0.6_baseline).")
    parser.add_argument("--preprocess", default=None, help="Optional expected preprocess version (validated against model).")
    parser.add_argument("--latents", type=Path, default=None, help="Optional path to test_latents.npz matching the selected model.")
    args = parser.parse_args()
    if not 1 <= args.windows <= 2947:
        parser.error("choose 1 to 2947 windows")
    if args.model is not None or args.preprocess is not None:
        from .registry import load_model
        loaded = load_model(args.model, preprocess=args.preprocess)
        model = loaded.model
        latents_path = args.latents or loaded.resolved_path.with_name("test_latents.npz")
    else:
        model, _, _ = Encoder.load(args.evidence / "encoder.npz")
        latents_path = args.latents or (args.evidence / "test_latents.npz")
    with np.load(latents_path, allow_pickle=False) as z:
        idx = np.linspace(0, len(z["q"])-1, args.windows, dtype=int)
        q, y = z["q"][idx], z["y"][idx]
    rows = []
    for fault in FAULTS:
        for retry in (False, True):
            row = trial(model, q, y, fault, retry)
            rows.append(row)
            print({k:v for k,v in row.items() if k != "events"})
    args.output.write_text(json.dumps(dict(indices=idx.tolist(), runs=rows), indent=2)+"\n")


if __name__ == "__main__":
    main()
