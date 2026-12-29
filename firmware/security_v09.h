#pragma once
// AERION v1.0.0-rc2 — Embedded ASV9 authenticated envelope, HKDF-SHA256,
// HMAC-SHA256, session handshake (ASH9/ASO9), replay window, and u32 rollover
// using mbedTLS (zero heap allocation, constant-time tag comparison).
//
// NOTE: Provides integrity, authenticity, and replay protection via PSK.
// Does NOT provide payload confidentiality/encryption on the wire.
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <mbedtls/md.h>

namespace aerion {
namespace sec_v09 {

static const uint8_t kEnvVersion = 9;
static const size_t kEnvHeaderSize = 23;     // !4sB8sQH
static const size_t kTagSize = 16;           // Truncated HMAC-SHA256 (128-bit)
static const size_t kMaxInnerSize = 1232;    // PacketV2 max
static const size_t kHelloHeaderSize = 22;   // !4sBB16s
static const size_t kOkBodySize = 49;        // !4sB8s16s16sI
static const size_t kOkSize = kOkBodySize + kTagSize; // 65 B
static const size_t kMaxDeviceId = 64;
static const size_t kMinPskBytes = 16;

inline uint16_t get_be16(const uint8_t* p) {
    return static_cast<uint16_t>((static_cast<uint16_t>(p[0]) << 8) | p[1]);
}

inline uint32_t get_be32(const uint8_t* p) {
    return (static_cast<uint32_t>(p[0]) << 24) |
           (static_cast<uint32_t>(p[1]) << 16) |
           (static_cast<uint32_t>(p[2]) << 8) |
           static_cast<uint32_t>(p[3]);
}

inline uint64_t get_be64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v = (v << 8) | static_cast<uint64_t>(p[i]);
    return v;
}

inline void put_be16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[1] = static_cast<uint8_t>(v & 0xFFu);
}

inline void put_be32(uint8_t* p, uint32_t v) {
    p[0] = static_cast<uint8_t>((v >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(v & 0xFFu);
}

inline void put_be64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> ((7 - i) * 8)) & 0xFFu);
}

// Constant-time byte comparison to prevent timing side-channels on MAC checks.
inline bool constant_time_eq(const uint8_t* a, const uint8_t* b, size_t len) {
    uint8_t diff = 0;
    for (size_t i = 0; i < len; ++i) diff |= static_cast<uint8_t>(a[i] ^ b[i]);
    return diff == 0;
}

inline int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

// Parse even-length hex string into caller buffer. Returns byte count or 0 on error.
inline size_t hex_to_bytes(const char* hex, uint8_t* out, size_t out_cap) {
    if (!hex || !out) return 0;
    size_t slen = strlen(hex);
    if (slen == 0 || (slen % 2) != 0) return 0;
    size_t nbytes = slen / 2;
    if (nbytes > out_cap) return 0;
    for (size_t i = 0; i < nbytes; ++i) {
        int hi = hex_nibble(hex[2 * i]);
        int lo = hex_nibble(hex[2 * i + 1]);
        if (hi < 0 || lo < 0) return 0;
        out[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return nbytes;
}

// HMAC-SHA256 using mbedTLS (compatible with mbedTLS 2.x and 3.x).
inline bool hmac_sha256(
    const uint8_t* key,
    size_t key_len,
    const uint8_t* msg,
    size_t msg_len,
    uint8_t out[32]
) {
    const mbedtls_md_info_t* info = mbedtls_md_info_from_type(MBEDTLS_MD_SHA256);
    if (!info) return false;
    return mbedtls_md_hmac(info, key, key_len, msg, msg_len, out) == 0;
}

// RFC 5869 HKDF-SHA256 built directly on mbedTLS HMAC-SHA256 (zero heap allocation).
// Avoids relying on CONFIG_MBEDTLS_HKDF_C being enabled in ESP-IDF sdkconfig.
inline bool hkdf_sha256(
    const uint8_t* ikm,
    size_t ikm_len,
    const uint8_t* salt,
    size_t salt_len,
    const uint8_t* info,
    size_t info_len,
    uint8_t* out,
    size_t out_len
) {
    if (!ikm || ikm_len == 0 || !out || out_len == 0 || out_len > 255 * 32) return false;
    uint8_t zero_salt[32];
    memset(zero_salt, 0, sizeof(zero_salt));
    const uint8_t* use_salt = (salt && salt_len > 0) ? salt : zero_salt;
    size_t use_salt_len = (salt && salt_len > 0) ? salt_len : 32;

    uint8_t prk[32];
    if (!hmac_sha256(use_salt, use_salt_len, ikm, ikm_len, prk)) return false;

    uint8_t prev[32];
    size_t prev_len = 0;
    size_t pos = 0;
    uint8_t counter = 1;
    // Bounded stack buffer for expand step (prev <= 32, info <= 128, counter = 1).
    uint8_t buf[32 + 128 + 1];
    if (info_len > 128) return false;

    while (pos < out_len) {
        size_t off = 0;
        if (prev_len > 0) {
            memcpy(buf, prev, prev_len);
            off += prev_len;
        }
        if (info && info_len > 0) {
            memcpy(buf + off, info, info_len);
            off += info_len;
        }
        buf[off++] = counter++;
        if (!hmac_sha256(prk, 32, buf, off, prev)) return false;
        prev_len = 32;
        size_t take = (out_len - pos) < 32 ? (out_len - pos) : 32;
        memcpy(out + pos, prev, take);
        pos += take;
    }
    return true;
}

// Monotonically unwrap a 32-bit wrapping millisecond counter (~49.7-day rollover).
inline uint64_t unwrap_u32_ms(uint64_t prev_unwrapped, bool has_prev, uint32_t cur_u32) {
    if (!has_prev) return static_cast<uint64_t>(cur_u32);
    uint32_t prev_mod = static_cast<uint32_t>(prev_unwrapped & 0xFFFFFFFFull);
    uint32_t delta = cur_u32 - prev_mod;
    if (delta < 0x80000000u) return prev_unwrapped + static_cast<uint64_t>(delta);
    uint64_t back = static_cast<uint64_t>(0u - delta);
    return prev_unwrapped > back ? (prev_unwrapped - back) : 0ull;
}

// RFC 6479-style 64-packet sliding-window replay protector.
class ReplayWindow64 {
public:
    ReplayWindow64() : highest_seq_(0), bitmap_(0), has_seen_(false) {}

    void reset() {
        highest_seq_ = 0;
        bitmap_ = 0;
        has_seen_ = false;
    }

    bool check_and_record(uint64_t seq) {
        if (!has_seen_) {
            has_seen_ = true;
            highest_seq_ = seq;
            bitmap_ = 1ull;
            return true;
        }
        if (seq > highest_seq_) {
            uint64_t shift = seq - highest_seq_;
            if (shift >= 64ull) bitmap_ = 1ull;
            else bitmap_ = (bitmap_ << shift) | 1ull;
            highest_seq_ = seq;
            return true;
        }
        uint64_t diff = highest_seq_ - seq;
        if (diff >= 64ull) return false;
        uint64_t bit = 1ull << diff;
        if (bitmap_ & bit) return false;
        bitmap_ |= bit;
        return true;
    }

    uint64_t highest_seq() const { return highest_seq_; }

private:
    uint64_t highest_seq_;
    uint64_t bitmap_;
    bool has_seen_;
};

// Derive per-session 32-byte key identically to Python aerion/security_v09.py:
//   HKDF-SHA256(psk, salt=client_nonce||server_nonce, info="AERION-V09-SESS:"||device_id, len=32)
inline bool derive_session_key(
    const uint8_t* psk,
    size_t psk_len,
    const uint8_t client_nonce[16],
    const uint8_t server_nonce[16],
    const char* device_id,
    uint8_t out_key[32]
) {
    if (!psk || psk_len < kMinPskBytes || !device_id) return false;
    size_t dev_len = strlen(device_id);
    if (dev_len == 0 || dev_len > kMaxDeviceId) return false;
    uint8_t salt[32];
    memcpy(salt, client_nonce, 16);
    memcpy(salt + 16, server_nonce, 16);
    uint8_t info[16 + kMaxDeviceId];
    memcpy(info, "AERION-V09-SESS:", 16);
    memcpy(info + 16, device_id, dev_len);
    return hkdf_sha256(psk, psk_len, salt, 32, info, 16 + dev_len, out_key, 32);
}

// Build PSK-authenticated ASH9 session-establishment request.
inline size_t encode_hello(
    const uint8_t* psk,
    size_t psk_len,
    const char* device_id,
    const uint8_t client_nonce[16],
    uint8_t* out,
    size_t out_cap
) {
    if (!psk || psk_len < kMinPskBytes || !device_id || !client_nonce || !out) return 0;
    size_t dev_len = strlen(device_id);
    if (dev_len == 0 || dev_len > kMaxDeviceId) return 0;
    size_t body_len = kHelloHeaderSize + dev_len;
    size_t total = body_len + kTagSize;
    if (total > out_cap) return 0;
    out[0] = 'A'; out[1] = 'S'; out[2] = 'H'; out[3] = '9';
    out[4] = kEnvVersion;
    out[5] = static_cast<uint8_t>(dev_len);
    memcpy(out + 6, client_nonce, 16);
    memcpy(out + kHelloHeaderSize, device_id, dev_len);
    uint8_t full_mac[32];
    if (!hmac_sha256(psk, psk_len, out, body_len, full_mac)) return 0;
    memcpy(out + body_len, full_mac, kTagSize);
    return total;
}

struct SessionOk {
    uint8_t session_id[8];
    uint8_t server_nonce[16];
    uint32_t ttl_s;
};

// Verify and unpack PSK-authenticated ASO9 response bound to expected_client_nonce.
inline bool decode_and_verify_ok(
    const uint8_t* psk,
    size_t psk_len,
    const uint8_t* wire,
    size_t len,
    const uint8_t expected_client_nonce[16],
    SessionOk& out
) {
    if (!psk || psk_len < kMinPskBytes || !wire || !expected_client_nonce) return false;
    if (len != kOkSize) return false;
    if (wire[0] != 'A' || wire[1] != 'S' || wire[2] != 'O' || wire[3] != '9') return false;
    if (wire[4] != kEnvVersion) return false;
    uint8_t full_mac[32];
    if (!hmac_sha256(psk, psk_len, wire, kOkBodySize, full_mac)) return false;
    if (!constant_time_eq(wire + kOkBodySize, full_mac, kTagSize)) return false;
    if (!constant_time_eq(wire + 13, expected_client_nonce, 16)) return false;
    memcpy(out.session_id, wire + 5, 8);
    memcpy(out.server_nonce, wire + 29, 16);
    out.ttl_s = get_be32(wire + 45);
    return out.ttl_s > 0;
}

struct SessionState {
    uint8_t session_id[8];
    uint8_t key[32];
    uint64_t next_seq;
    uint64_t expires_unwrapped_ms;
    bool active;
    ReplayWindow64 replay;

    SessionState() : next_seq(0), expires_unwrapped_ms(0), active(false) {
        memset(session_id, 0, sizeof(session_id));
        memset(key, 0, sizeof(key));
    }

    void reset() {
        memset(session_id, 0, sizeof(session_id));
        memset(key, 0, sizeof(key));
        next_seq = 0;
        expires_unwrapped_ms = 0;
        active = false;
        replay.reset();
    }
};

// Wrap an inner PacketV2 frame in an authenticated ASV9 envelope.
inline size_t wrap_asv9(
    const uint8_t session_id[8],
    const uint8_t key[32],
    uint64_t seq,
    const uint8_t* inner,
    size_t inner_len,
    uint8_t* out,
    size_t out_cap
) {
    if (!session_id || !key || !inner || !out) return 0;
    if (inner_len == 0 || inner_len > kMaxInnerSize) return 0;
    size_t body_len = kEnvHeaderSize + inner_len;
    size_t total = body_len + kTagSize;
    if (total > out_cap) return 0;
    out[0] = 'A'; out[1] = 'S'; out[2] = 'V'; out[3] = '9';
    out[4] = kEnvVersion;
    memcpy(out + 5, session_id, 8);
    put_be64(out + 13, seq);
    put_be16(out + 21, static_cast<uint16_t>(inner_len));
    memcpy(out + kEnvHeaderSize, inner, inner_len);
    uint8_t full_mac[32];
    if (!hmac_sha256(key, 32, out, body_len, full_mac)) return 0;
    memcpy(out + body_len, full_mac, kTagSize);
    return total;
}

// Unwrap and verify an ASV9 envelope against session_id, key, and replay window.
inline bool unwrap_asv9(
    const uint8_t expected_sid[8],
    const uint8_t key[32],
    ReplayWindow64& replay,
    const uint8_t* wire,
    size_t len,
    uint64_t& out_seq,
    const uint8_t*& out_inner,
    size_t& out_inner_len
) {
    if (!expected_sid || !key || !wire) return false;
    if (len < kEnvHeaderSize + kTagSize + 1) return false;
    if (wire[0] != 'A' || wire[1] != 'S' || wire[2] != 'V' || wire[3] != '9') return false;
    if (wire[4] != kEnvVersion) return false;
    uint16_t inner_len = get_be16(wire + 21);
    if (inner_len == 0 || inner_len > kMaxInnerSize || len != kEnvHeaderSize + inner_len + kTagSize) return false;
    if (!constant_time_eq(wire + 5, expected_sid, 8)) return false;
    size_t body_len = kEnvHeaderSize + inner_len;
    uint8_t full_mac[32];
    if (!hmac_sha256(key, 32, wire, body_len, full_mac)) return false;
    if (!constant_time_eq(wire + body_len, full_mac, kTagSize)) return false;
    uint64_t seq = get_be64(wire + 13);
    if (!replay.check_and_record(seq)) return false;
    out_seq = seq;
    out_inner = wire + kEnvHeaderSize;
    out_inner_len = inner_len;
    return true;
}

}  // namespace sec_v09
}  // namespace aerion
