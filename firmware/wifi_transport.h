#pragma once
#include <stdint.h>
#include "protocol_v2.h"

#if defined(ARDUINO) && defined(AERION_ENABLE_WIFI)
#include <WiFi.h>
#include <WiFiUdp.h>

#if __has_include("wifi_secrets.h")
#include "wifi_secrets.h"
#endif

#ifndef AERION_WIFI_SSID
#define AERION_WIFI_SSID ""
#endif
#ifndef AERION_WIFI_PASS
#define AERION_WIFI_PASS ""
#endif
#ifndef AERION_GW_HOST
#define AERION_GW_HOST ""
#endif
#ifndef AERION_GW_PORT
#define AERION_GW_PORT 9130
#endif

namespace aerion {

struct WifiTransportStats {
    uint32_t windows_sent;
    uint32_t retries;
    uint32_t acks;
    uint32_t reconnects;
    uint32_t local_fallbacks;
    uint32_t sync_count;
};

class WifiUdpTransport {
public:
    WifiTransportStats stats;
    proto_v2::ClockSync clock;

    WifiUdpTransport() : stream_id_(1), last_reconnect_ms_(0), backoff_ms_(1000) {
        stats = {0, 0, 0, 0, 0, 0};
    }

    bool configured() const {
        return (AERION_WIFI_SSID[0] != '\0') && (AERION_GW_HOST[0] != '\0');
    }

    bool connected() const {
        return configured() && (WiFi.status() == WL_CONNECTED);
    }

    int32_t rssi() const {
        return connected() ? static_cast<int32_t>(WiFi.RSSI()) : 0;
    }

    uint32_t stream_id() const { return stream_id_; }

    void copy_local_ip(char* out, size_t cap) const {
        if (!out || cap == 0) return;
        if (!connected()) {
            snprintf(out, cap, "0.0.0.0");
            return;
        }
        IPAddress ip = WiFi.localIP();
        snprintf(out, cap, "%u.%u.%u.%u", ip[0], ip[1], ip[2], ip[3]);
    }

    bool begin() {
        if (!configured()) return false;
        WiFi.mode(WIFI_STA);
        WiFi.begin(AERION_WIFI_SSID, AERION_WIFI_PASS);
        udp_.begin(0);
        stream_id_ = static_cast<uint32_t>(ESP.getEfuseMac() & 0xFFFFFFFFu);
        return true;
    }

    bool ensure_connected() {
        if (!configured()) return false;
        if (WiFi.status() == WL_CONNECTED) {
            backoff_ms_ = 1000;
            return true;
        }
        uint32_t now = millis();
        if (now - last_reconnect_ms_ >= backoff_ms_) {
            last_reconnect_ms_ = now;
            stats.reconnects += 1;
            WiFi.reconnect();
            backoff_ms_ = backoff_ms_ < 30000 ? backoff_ms_ * 2 : 30000;
        }
        return false;
    }

    bool sync_clock(uint32_t timeout_ms = 120) {
        if (!ensure_connected()) return false;
        uint64_t t1 = millis();
        uint8_t payload[12];
        proto_v2::pack_sync_req(t1, payload);
        proto_v2::Frame f = {proto_v2::kMsgSyncReq, 0, 0, stream_id_, 0, t1 + timeout_ms, 0, 12, payload};
        uint8_t tx[64];
        size_t n = proto_v2::encode_frame(f, tx, sizeof(tx));
        if (!n) return false;
        udp_.beginPacket(AERION_GW_HOST, AERION_GW_PORT);
        udp_.write(tx, n);
        udp_.endPacket();
        uint32_t deadline = millis() + timeout_ms;
        uint8_t rx[128];
        while (millis() < deadline) {
            int got = udp_.parsePacket();
            if (got > 0) {
                int len = udp_.read(rx, sizeof(rx));
                proto_v2::Frame rf;
                uint64_t rt1, rt2, rt3;
                if (len > 0 && proto_v2::decode_frame(rx, len, rf) &&
                    rf.msg_type == proto_v2::kMsgSyncResp &&
                    proto_v2::unpack_sync_resp(rf.payload, rf.payload_len, rt1, rt2, rt3) &&
                    rt1 == t1) {
                    clock.observe(rt1, rt2, rt3, millis());
                    stats.sync_count += 1;
                    return true;
                }
            }
            delay(1);
        }
        return false;
    }

    // Send latent prefix with deadline awareness + single bounded retry.
    // Falls back locally (returns false) if disconnected or unconfirmed by deadline.
    bool send_latent(
        uint32_t window_id,
        uint8_t model_code,
        const int8_t* q,
        uint16_t prefix_bytes,
        uint32_t budget_ms,
        uint8_t& out_class
    ) {
        if (!ensure_connected()) {
            stats.local_fallbacks += 1;
            return false;
        }
        uint64_t start_ms = millis();
        uint64_t gw_deadline = clock.to_gateway_ms(start_ms + budget_ms);
        uint8_t wire[128];
        proto_v2::Frame f = {
            proto_v2::kMsgDataLatent,
            model_code,
            0,
            stream_id_,
            window_id,
            gw_deadline,
            0,
            prefix_bytes,
            reinterpret_cast<const uint8_t*>(q),
        };
        size_t n = proto_v2::encode_frame(f, wire, sizeof(wire));
        if (!n) return false;
        udp_.beginPacket(AERION_GW_HOST, AERION_GW_PORT);
        udp_.write(wire, n);
        udp_.endPacket();
        stats.windows_sent += 1;

        uint32_t retry_at = static_cast<uint32_t>(start_ms + (clock.rtt_ms > 20.0 ? clock.rtt_ms * 1.5 : 30.0));
        uint32_t local_deadline = static_cast<uint32_t>(start_ms + budget_ms);
        bool retried = false;
        uint8_t rx[128];
        while (millis() < local_deadline) {
            int got = udp_.parsePacket();
            if (got > 0) {
                int len = udp_.read(rx, sizeof(rx));
                proto_v2::Frame rf;
                proto_v2::AckPayload ack;
                if (len > 0 && proto_v2::decode_frame(rx, len, rf) &&
                    rf.msg_type == proto_v2::kMsgAck &&
                    rf.stream == stream_id_ &&
                    rf.window == window_id &&
                    proto_v2::unpack_ack(rf.payload, rf.payload_len, ack) &&
                    ack.status == proto_v2::kAckAccepted) {
                    out_class = ack.class_id;
                    stats.acks += 1;
                    return true;
                }
            }
            if (!retried && millis() >= retry_at &&
                millis() + static_cast<uint32_t>(clock.rtt_ms * 0.5 + 5.0) < local_deadline) {
                retried = true;
                f.flags = proto_v2::kFlagRetry;
                n = proto_v2::encode_frame(f, wire, sizeof(wire));
                udp_.beginPacket(AERION_GW_HOST, AERION_GW_PORT);
                udp_.write(wire, n);
                udp_.endPacket();
                stats.retries += 1;
            }
            delay(1);
        }
        stats.local_fallbacks += 1;
        return false;
    }

    void send_telemetry() {
        if (!ensure_connected()) return;
        uint8_t payload[20];
        uint16_t heap_kb = static_cast<uint16_t>(ESP.getFreeHeap() / 1024);
        proto_v2::pack_telemetry(stats.windows_sent, stats.retries, stats.reconnects,
                                 static_cast<uint16_t>(stats.local_fallbacks), heap_kb, payload);
        proto_v2::Frame f = {proto_v2::kMsgTelemetry, 0, 0, stream_id_, stats.windows_sent,
                             clock.to_gateway_ms(millis() + 500), 0, 20, payload};
        uint8_t wire[64];
        size_t n = proto_v2::encode_frame(f, wire, sizeof(wire));
        if (!n) return;
        udp_.beginPacket(AERION_GW_HOST, AERION_GW_PORT);
        udp_.write(wire, n);
        udp_.endPacket();
    }

private:
    WiFiUDP udp_;
    uint32_t stream_id_;
    uint32_t last_reconnect_ms_;
    uint32_t backoff_ms_;
};

}  // namespace aerion
#endif
