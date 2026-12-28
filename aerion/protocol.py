"""Wire format: network byte order, versioned header and CRC32 trailer."""
from dataclasses import dataclass
import struct
import zlib

HEADER = struct.Struct("!4sBBIIQH")
CRC = struct.Struct("!I")
MAGIC = b"AERN"
VERSION = 1
MAX_PAYLOAD = 1200

@dataclass(frozen=True)
class Packet:
    stream: int
    window: int
    layer: int
    deadline_ms: int
    payload: bytes

    def encode(self) -> bytes:
        if not 0 <= self.layer <= 2 or not 0 < len(self.payload) <= MAX_PAYLOAD:
            raise ValueError("invalid layer or payload size")
        body = HEADER.pack(MAGIC, VERSION, self.layer, self.stream,
                           self.window, self.deadline_ms, len(self.payload)) + self.payload
        return body + CRC.pack(zlib.crc32(body))

    @classmethod
    def decode(cls, wire: bytes):
        if len(wire) < HEADER.size + CRC.size:
            raise ValueError("truncated frame")
        magic, version, layer, stream, window, deadline, size = HEADER.unpack_from(wire)
        if (magic != MAGIC or version != VERSION or layer > 2
                or not 0 < size <= MAX_PAYLOAD
                or len(wire) != HEADER.size + size + CRC.size):
            raise ValueError("invalid header")
        body = wire[:-CRC.size]
        if zlib.crc32(body) != CRC.unpack(wire[-CRC.size:])[0]:
            raise ValueError("invalid checksum")
        return cls(stream, window, layer, deadline, body[HEADER.size:])
