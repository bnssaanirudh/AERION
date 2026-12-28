"""Deadline-limited retries on paired, synthetic link traces."""
import argparse
import csv
import random
from dataclasses import dataclass
from math import ceil
from pathlib import Path

import numpy as np

from .model import Encoder, macro_f1
from .protocol import Packet
from .transport import Receiver

DEADLINE = 150
ACK_BYTES = 36
MODES = ("fixed8", "feedback8", "retry8")


@dataclass
class DelayEstimate:
    """Estimate service time for a constant-size datagram from prior ACKs."""
    delivery: float = 52
    rtt: float = 76
    jitter: float = 4
    skipped: int = 0

    def observe(self, delivery, rtt):
        if not 0 < delivery <= rtt:
            raise ValueError("inconsistent timing")
        self.jitter += .25 * (abs(rtt - self.rtt) - self.jitter)
        self.rtt += .25 * (rtt - self.rtt)
        self.delivery += .25 * (delivery - self.delivery)

    def admit(self, deadline):
        # Probe periodically after a sustained slowdown to detect recovery.
        if self.delivery + 5 <= deadline or self.skipped >= 4:
            self.skipped = 0
            return True
        self.skipped += 1
        return False

    def retry_at(self, deadline):
        timeout = ceil(self.rtt + 2 * self.jitter)
        if timeout + self.delivery + 5 <= deadline:
            return timeout
        return None


@dataclass(frozen=True)
class Window:
    rate: int
    delay: int
    first_lost: bool
    retry_lost: bool


def trace(profile, seed, count):
    rng = random.Random(seed)
    bad = False
    for i in range(count):
        if profile == "clean":
            yield Window(32000, 10, False, False)
        elif profile == "variable":
            rate = (32000, 8000, 3000, 16000)[(i // 60) % 4]
            yield Window(rate, rng.randint(8, 22), rng.random() < .1, rng.random() < .1)
        elif profile == "burst":
            bad = rng.random() < (.8 if bad else .025)
            loss = .8 if bad else .02
            yield Window(32000, rng.randint(8, 14), rng.random() < loss, rng.random() < loss)
        else:
            raise ValueError("unknown profile")


def transmit(index, payload, window, mode, estimate):
    """Return received bytes, first arrival, forward bytes, feedback bytes, retries."""
    if mode not in MODES or len(payload) != 8:
        raise ValueError("unsupported mode or payload")
    feedback = mode != "fixed8"
    if feedback and not estimate.admit(DEADLINE):
        return None, None, 0, 0, 0
    wire = Packet(1, index, 0, DEADLINE, payload).encode()
    size = len(wire) + 28
    duration = ceil(8000 * size / window.rate)
    ack_time = window.delay + ceil(8000 * ACK_BYTES / window.rate)
    delivery = duration + window.delay
    rtt = delivery + ack_time
    timeout = estimate.retry_at(DEADLINE) if mode == "retry8" else None
    retry = timeout is not None and (window.first_lost or rtt > timeout)
    events = []
    if not window.first_lost:
        events.append(delivery)
    if retry and not window.retry_lost:
        events.append(max(duration, timeout) + delivery)
    rx = Receiver()
    result = None
    arrival = None
    for t in events:
        if rx.receive(wire, t) == "accepted":
            result = rx.representation(1, index, t)[0]
            arrival = t
    # The first original ACK carries timing even for expired data. Retry ACKs
    # are charged but excluded from estimation to avoid ambiguous samples.
    if feedback and not window.first_lost:
        estimate.observe(delivery, rtt)
    return result, arrival, size * (1 + int(retry)), ACK_BYTES * len(events) if feedback else 0, int(retry)


def replay(model, q, labels, windows, mode):
    if len(q) != len(labels) or len(windows) != len(q) or not len(q):
        raise ValueError("unpaired or empty replay")
    est = DelayEstimate()
    arrivals, indices, received = [], [], []
    forward = reverse = retries = skipped = recovered = 0
    for i, w in enumerate(windows):
        data, t, sent, ack, retry = transmit(i, q[i, :8].tobytes(), w, mode, est)
        forward += sent
        reverse += ack
        retries += retry
        skipped += int(sent == 0)
        if data is not None:
            arrivals.append(t)
            indices.append(i)
            received.append(data)
            recovered += int(w.first_lost)
    pred = np.full(len(q), -1)
    if received:
        x = np.frombuffer(b"".join(received), dtype=np.int8).reshape(-1, 8)
        pred[indices] = model.predict_latent(x).argmax(1)
    return dict(mode=mode, windows=len(q), skipped=skipped, retries=retries,
                recovered=recovered, on_time=len(indices), coverage=len(indices)/len(q),
                accuracy_all=float(np.mean(pred == labels)), macro_f1_all=macro_f1(labels, pred),
                p95_accepted_ms=float(np.percentile(arrivals, 95)) if arrivals else "",
                forward_bytes=forward, ack_bytes=reverse, bytes_per_window=(forward+reverse)/len(q))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    parser.add_argument("--output", type=Path, default=Path("recovery.csv"))
    args = parser.parse_args()
    model, _, _ = Encoder.load(args.evidence / "encoder.npz")
    with np.load(args.evidence / "test_latents.npz", allow_pickle=False) as data:
        q, y = data["q"], data["y"]
    rows = []
    for profile in ("clean", "variable", "burst"):
        for seed in range(2026, 2031):
            windows = list(trace(profile, seed, len(y)))
            for mode in MODES:
                rows.append(dict(profile=profile, seed=seed, **replay(model, q, y, windows, mode)))
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
