#pragma once
#include <stdint.h>
#include <stddef.h>

namespace aerion {
namespace proto_v2 {

static const uint8_t kVersion = 2;
static const size_t kHeaderSize = 28;
static const size_t kCrcSize = 4;
static const size_t kMaxPayload = 1200;

static const uint8_t kMsgDataLatent = 1;
static const uint8_t kMsgAck = 2;
static const uint8_t kMsgSyncReq = 3;
static const uint8_t kMsgSyncResp = 4;
static const uint8_t kMsgTelemetry = 5;
static const uint8_t kMsgDataRaw = 6;

static const uint8_t kFlagRetry = 0x01;
static const uint8_t kFlagLocalFallback = 0x02;
static const uint8_t kFlagFragmented = 0x04;

static const uint8_t kAckAccepted = 0;
static const uint8_t kAckDuplicate = 1;
static const uint8_t kAckExpired = 2;
static const uint8_t kAckModelMismatch = 3;

inline uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

inline void put_be16(uint8_t* dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>((v >> 8) & 0xFF);
    dst[1] = static_cast<uint8_t>(v & 0xFF);
}

inline void put_be32(uint8_t* dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>((v >> 24) & 0xFF);
    dst[1] = static_cast<uint8_t>((v >> 16) & 0xFF);
    dst[2] = static_cast<uint8_t>((v >> 8) & 0xFF);
    dst[3] = static_cast<uint8_t>(v & 0xFF);
}

inline void put_be64(uint8_t* dst, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((v >> ((7 - i) * 8)) & 0xFF);
    }
}

inline uint16_t get_be16(const uint8_t* src) {
    return static_cast<uint16_t>((static_cast<uint16_t>(src[0]) << 8) | src[1]);
}

inline uint32_t get_be32(const uint8_t* src) {
    return (static_cast<uint32_t>(src[0]) << 24) |
           (static_cast<uint32_t>(src[1]) << 16) |
           (static_cast<uint32_t>(src[2]) << 8) |
           static_cast<uint32_t>(src[3]);
}

inline uint64_t get_be64(const uint8_t* src) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | static_cast<uint64_t>(src[i]);
    return v;
}

struct Frame {
    uint8_t msg_type;
    uint8_t model_code;
    uint8_t flags;
    uint32_t stream;
    uint32_t window;
    uint64_t deadline_ms;
    uint16_t layer_or_frag;
    uint16_t payload_len;
    const uint8_t* payload;
};

// Encodes into caller-provided `out` (must hold kHeaderSize + payload_len + kCrcSize).
// Returns total frame length, or 0 on error.
inline size_t encode_frame(const Frame& f, uint8_t* out, size_t out_cap) {
    if (f.payload_len > kMaxPayload) return 0;
    size_t body_len = kHeaderSize + f.payload_len;
    size_t total = body_len + kCrcSize;
    if (total > out_cap) return 0;
    out[0] = 'A'; out[1] = 'E'; out[2] = 'R'; out[3] = 'N';
    out[4] = kVersion;
    out[5] = f.msg_type;
    out[6] = f.model_code;
    out[7] = f.flags;
    put_be32(out + 8, f.stream);
    put_be32(out + 12, f.window);
    put_be64(out + 16, f.deadline_ms);
    put_be16(out + 24, f.layer_or_frag);
    put_be16(out + 26, f.payload_len);
    for (uint16_t i = 0; i < f.payload_len; ++i) out[kHeaderSize + i] = f.payload[i];
    put_be32(out + body_len, crc32_ieee(out, body_len));
    return total;
}

inline bool decode_frame(const uint8_t* wire, size_t len, Frame& out) {
    if (len < kHeaderSize + kCrcSize) return false;
    if (wire[0] != 'A' || wire[1] != 'E' || wire[2] != 'R' || wire[3] != 'N') return false;
    if (wire[4] != kVersion) return false;
    uint16_t plen = get_be16(wire + 26);
    if (plen > kMaxPayload || len != kHeaderSize + plen + kCrcSize) return false;
    size_t body_len = kHeaderSize + plen;
    if (crc32_ieee(wire, body_len) != get_be32(wire + body_len)) return false;
    out.msg_type = wire[5];
    out.model_code = wire[6];
    out.flags = wire[7];
    out.stream = get_be32(wire + 8);
    out.window = get_be32(wire + 12);
    out.deadline_ms = get_be64(wire + 16);
    out.layer_or_frag = get_be16(wire + 24);
    out.payload_len = plen;
    out.payload = wire + kHeaderSize;
    return true;
}

struct AckPayload {
    uint64_t rx_gw_ms;
    uint8_t class_id;
    uint16_t prefix_bytes;
    uint8_t status;
    uint8_t model_code;
};

inline bool unpack_ack(const uint8_t* payload, size_t len, AckPayload& out) {
    if (len != 17) return false;
    if (payload[0] != 'A' || payload[1] != 'C' || payload[2] != 'K' || payload[3] != '2') return false;
    out.rx_gw_ms = get_be64(payload + 4);
    out.class_id = payload[12];
    out.prefix_bytes = get_be16(payload + 13);
    out.status = payload[15];
    out.model_code = payload[16];
    return true;
}

inline size_t pack_sync_req(uint64_t t1_ms, uint8_t out[12]) {
    out[0] = 'S'; out[1] = 'Y'; out[2] = 'N'; out[3] = 'Q';
    put_be64(out + 4, t1_ms);
    return 12;
}

inline bool unpack_sync_resp(const uint8_t* p, size_t len, uint64_t& t1, uint64_t& t2, uint64_t& t3) {
    if (len != 28) return false;
    if (p[0] != 'S' || p[1] != 'Y' || p[2] != 'N' || p[3] != 'R') return false;
    t1 = get_be64(p + 4);
    t2 = get_be64(p + 12);
    t3 = get_be64(p + 20);
    return true;
}

inline size_t pack_telemetry(uint32_t total, uint32_t retries, uint32_t reconnects, uint16_t fallbacks, uint16_t heap_kb, uint8_t out[20]) {
    out[0] = 'T'; out[1] = 'L'; out[2] = 'M'; out[3] = '2';
    put_be32(out + 4, total);
    put_be32(out + 8, retries);
    put_be32(out + 12, reconnects);
    put_be16(out + 16, fallbacks);
    put_be16(out + 18, heap_kb);
    return 20;
}

struct ClockSync {
    double offset_ms;
    double rtt_ms;
    double uncertainty_ms;
    bool synced;

    ClockSync() : offset_ms(0.0), rtt_ms(40.0), uncertainty_ms(20.0), synced(false) {}

    void observe(uint64_t t1, uint64_t t2, uint64_t t3, uint64_t t4) {
        double dt_total = static_cast<double>(t4) - static_cast<double>(t1);
        double dt_srv = static_cast<double>(t3) - static_cast<double>(t2);
        double rtt = dt_total - dt_srv;
        if (rtt < 0.0) rtt = 0.0;
        double off = 0.5 * ((static_cast<double>(t2) - static_cast<double>(t1)) +
                            (static_cast<double>(t3) - static_cast<double>(t4)));
        if (!synced || rtt <= rtt_ms) {
            rtt_ms = rtt;
            offset_ms = off;
            uncertainty_ms = 0.5 * rtt;
        } else {
            offset_ms = 0.8 * offset_ms + 0.2 * off;
            rtt_ms = 0.8 * rtt_ms + 0.2 * rtt;
            uncertainty_ms = 0.5 * rtt_ms;
        }
        synced = true;
    }

    uint64_t to_gateway_ms(uint64_t client_ms) const {
        double g = static_cast<double>(client_ms) + offset_ms;
        return g > 0.0 ? static_cast<uint64_t>(g + 0.5) : 0;
    }
};

}  // namespace proto_v2
}  // namespace aerion
