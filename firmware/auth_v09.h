#pragma once
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include "protocol_v2.h"
#if defined(ARDUINO)
#include "security_v09.h"
#else
#include <openssl/hmac.h>
#endif

namespace aerion { namespace auth_v09 {
inline bool mac(const uint8_t* key, size_t kn, const uint8_t* data, size_t n, uint8_t out[32]) {
#if defined(ARDUINO)
    return sec_v09::hmac_sha256(key, kn, data, n, out);
#else
    unsigned int size = 0;
    return HMAC(EVP_sha256(), key, static_cast<int>(kn), data, n, out, &size) && size == 32;
#endif
}
inline void wipe(uint8_t* p, size_t n) {
    volatile uint8_t* v = p;
    while (n--) *v++ = 0;
}
inline bool derive(const uint8_t* psk, size_t pn, const uint8_t nonce[16],
                   const uint8_t challenge[16], const char* identity, uint8_t key[32]) {
#if defined(ARDUINO)
    return sec_v09::derive_session_key(psk, pn, nonce, challenge, identity, key);
#else
    const size_t n = strlen(identity);
    if (!n || n > 64 || pn < 16) return false;
    uint8_t salt[32], prk[32], info[81];
    memcpy(salt, nonce, 16); memcpy(salt+16, challenge, 16);
    const char label[] = "AERION-V09-SESS:";
    memcpy(info, label, sizeof(label)-1);
    memcpy(info+sizeof(label)-1, identity, n);
    info[sizeof(label)-1+n] = 1;
    const bool ok = mac(salt, sizeof(salt), psk, pn, prk) &&
        mac(prk, sizeof(prk), info, sizeof(label)+n, key);
    wipe(prk, sizeof(prk));
    return ok;
#endif
}
inline size_t hello(const uint8_t* psk, size_t pn, const uint8_t challenge[16],
                    const char* identity, const uint8_t nonce[16], uint8_t* out, size_t cap) {
    size_t n = strlen(identity), body = 5+n+16;
    if (!n || n > 64 || pn < 16 || cap < body+32) return 0;
    memcpy(out, "AH10", 4); out[4] = static_cast<uint8_t>(n);
    memcpy(out+5, identity, n); memcpy(out+5+n, nonce, 16);
    const char label[] = "AERION-TLS-AUTH:";
    uint8_t input[16+16+5+64+16];
    memcpy(input, label, sizeof(label)-1); memcpy(input+sizeof(label)-1, challenge, 16);
    memcpy(input+sizeof(label)-1+16, out, body);
    return mac(psk, pn, input, sizeof(label)-1+16+body, out+body) ? body+32 : 0;
}
inline size_t wrap(const uint8_t key[32], const uint8_t sid[8], uint64_t seq,
                   const uint8_t* inner, size_t n, uint8_t* out, size_t cap) {
#if defined(ARDUINO)
    return sec_v09::wrap_asv9(sid, key, seq, inner, n, out, cap);
#else
    if (!n || n > 1232 || cap < n+39) return 0;
    memcpy(out, "ASV9", 4); out[4] = 9;
    memcpy(out+5, sid, 8); proto_v2::put_be64(out+13, seq);
    proto_v2::put_be16(out+21, static_cast<uint16_t>(n));
    memcpy(out+23, inner, n);
    uint8_t tag[32];
    if (!mac(key, 32, out, n+23, tag)) return 0;
    memcpy(out+n+23, tag, 16); wipe(tag, sizeof(tag));
    return n+39;
#endif
}
}} // namespace aerion::auth_v09
