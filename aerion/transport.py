"""Reference scheduler and receiver; all times use a shared virtual clock."""
from dataclasses import dataclass, field
from math import ceil
from .protocol import Packet

@dataclass(frozen=True)
class LinkEstimate:
    bits_per_second: int
    one_way_ms: int
    margin_ms: int = 5

    def serialization_ms(self, size: int) -> int:
        if self.bits_per_second <= 0:
            raise ValueError("positive bitrate required")
        return ceil(size * 8000 / self.bits_per_second)

def schedule(packets: list[Packet], start_ms: int, link: LinkEstimate, overhead_bytes: int = 0):
    """Return (send start, wire bytes). Never admit a refinement before base."""
    if overhead_bytes < 0:
        raise ValueError("negative overhead")
    if not packets:
        return []
    if [p.layer for p in packets] != list(range(len(packets))):
        raise ValueError("expected contiguous layers beginning with base")
    if len({(p.stream,p.window,p.deadline_ms) for p in packets}) != 1:
        raise ValueError("mixed window")
    if link.one_way_ms < 0 or link.margin_ms < 0:
        raise ValueError("negative delay or margin")
    result = []
    now = start_ms
    for p in packets:
        wire = p.encode()
        finish = now + link.serialization_ms(len(wire) + overhead_bytes)
        if finish + link.one_way_ms + link.margin_ms > p.deadline_ms:
            break
        result.append((now, wire))
        now = finish
    return result

@dataclass
class Receiver:
    """Bounded reference state; caller must supply trusted shared clock."""
    capacity: int = 1024
    windows: dict = field(default_factory=dict)

    def expire(self, now_ms: int):
        for k in list(self.windows):
            if self.windows[k][0] < now_ms:
                del self.windows[k]

    def receive(self, wire: bytes, now_ms: int) -> str:
        self.expire(now_ms)
        try:
            p = Packet.decode(wire)
        except ValueError:
            return "invalid"
        if now_ms > p.deadline_ms:
            return "late"
        key = (p.stream, p.window)
        if key not in self.windows:
            if len(self.windows) >= self.capacity:
                return "capacity"
            self.windows[key] = (p.deadline_ms, {})
        deadline, layers = self.windows[key]
        if deadline != p.deadline_ms:
            return "conflict"
        if p.layer in layers:
            return "duplicate" if layers[p.layer] == p.payload else "conflict"
        layers[p.layer] = p.payload
        return "accepted"

    def representation(self, stream: int, window: int, now_ms: int):
        self.expire(now_ms)
        if (stream,window) not in self.windows:
            return None
        _, layers = self.windows[(stream,window)]
        if 0 not in layers:
            return None
        out = []
        for layer in range(3):
            if layer not in layers:
                break
            out.append(layers[layer])
        return tuple(out)
