#pragma once
#if defined(ARDUINO) && defined(AERION_ENABLE_WIFI)
#include <WiFiClientSecure.h>
#include <esp_system.h>
#include <esp_timer.h>
#include <time.h>
#include "wifi_transport.h"
#include "auth_v09.h"

#ifndef AERION_TLS_PORT
#define AERION_TLS_PORT 9140
#endif
#ifndef AERION_TLS_CA
#define AERION_TLS_CA ""
#endif
#ifndef AERION_PSK_HEX
#define AERION_PSK_HEX ""
#endif
#ifndef AERION_NTP_HOST
#define AERION_NTP_HOST "pool.ntp.org"
#endif

namespace aerion {
class WifiTlsTransport {
public:
    WifiTransportStats stats = {0,0,0,0,0,0};
    proto_v2::ClockSync clock;
    bool configured() const {
        return AERION_WIFI_SSID[0] && AERION_GW_HOST[0] && AERION_TLS_CA[0] &&
               strlen(AERION_PSK_HEX) == 64;
    }
    bool connected() const { return configured() && WiFi.status() == WL_CONNECTED; }
    int32_t rssi() const { return connected() ? WiFi.RSSI() : 0; }
    void copy_local_ip(char* out, size_t cap) const {
        if (!out || !cap) return;
        IPAddress ip = WiFi.localIP();
        snprintf(out, cap, "%u.%u.%u.%u", ip[0], ip[1], ip[2], ip[3]);
    }
    bool begin() {
        if (!configured()) return false;
        for (size_t i=0; i<32; ++i) {
            int a=hex(AERION_PSK_HEX[2*i]), b=hex(AERION_PSK_HEX[2*i+1]);
            if (a<0 || b<0) { auth_v09::wipe(psk_,32); return false; }
            psk_[i]=static_cast<uint8_t>((a<<4)|b);
        }
        ready_ = true;
        uint64_t mac = ESP.getEfuseMac();
        snprintf(device_, sizeof(device_), "esp32-%012llx", static_cast<unsigned long long>(mac & 0xffffffffffffULL));
        stream_ = esp_random(); // distinguish reboots for gateway deduplication
        client_.setCACert(AERION_TLS_CA);
        client_.setHandshakeTimeout(2);
        WiFi.mode(WIFI_STA);
        WiFi.setAutoReconnect(true);
        WiFi.begin(AERION_WIFI_SSID, AERION_WIFI_PASS);
        configTime(0, 0, AERION_NTP_HOST);
        return true;
    }

    bool sync_clock(uint32_t timeout_ms=120) {
        if (!ensure_session()) return false;
        return do_sync(timeout_ms);
    }

    bool send_latent(uint32_t window_id, uint8_t model_code, const int8_t* q,
                     uint16_t prefix_bytes, uint32_t budget_ms, uint8_t& out_class) {
        if (!ensure_session() || (!clock.synced && !do_sync(budget_ms))) {
            ++stats.local_fallbacks; return false;
        }
        const uint64_t start = now_ms(), deadline = start + budget_ms;
        proto_v2::Frame f = {proto_v2::kMsgDataLatent, model_code, 0, stream_,
                            window_id, clock.to_gateway_ms(deadline), 0, prefix_bytes,
                            reinterpret_cast<const uint8_t*>(q)};
        uint8_t rx[128]; size_t n=0;
        ++stats.windows_sent;
        if (exchange(f, rx, sizeof(rx), n, deadline)) {
            proto_v2::Frame rf; proto_v2::AckPayload ack;
            if (proto_v2::decode_frame(rx,n,rf) && rf.msg_type==proto_v2::kMsgAck &&
                rf.stream==stream_ && rf.window==window_id && rf.model_code==model_code &&
                proto_v2::unpack_ack(rf.payload,rf.payload_len,ack) &&
                (ack.status==proto_v2::kAckAccepted || ack.status==proto_v2::kAckDuplicate)) {
                out_class=ack.class_id; ++stats.acks; return true;
            }
        }
        ++stats.local_fallbacks;
        return false;
    }

    void send_telemetry() {
        if (!ensure_session() || !clock.synced) return;
        uint8_t payload[20], rx[128]; size_t n=0;
        proto_v2::pack_telemetry(stats.windows_sent, stats.retries, stats.reconnects,
            static_cast<uint16_t>(stats.local_fallbacks), static_cast<uint16_t>(ESP.getFreeHeap()/1024), payload);
        proto_v2::Frame f={proto_v2::kMsgTelemetry,0,0,stream_,stats.windows_sent,
            clock.to_gateway_ms(now_ms()+500),0,20,payload};
        exchange(f,rx,sizeof(rx),n,now_ms()+150);
    }

private:
    WiFiClientSecure client_;
    uint8_t psk_[32]={}, key_[32]={}, sid_[8]={};
    uint64_t seq_=0, session_at_=0, last_attempt_=0;
    uint32_t stream_=1;
    char device_[24]={};
    bool ready_=false, active_=false;

    static uint64_t now_ms() { return static_cast<uint64_t>(esp_timer_get_time()/1000); }
    static int hex(char c) {
        if(c>='0'&&c<='9') return c-'0';
        if(c>='a'&&c<='f') return c-'a'+10;
        if(c>='A'&&c<='F') return c-'A'+10;
        return -1;
    }
    void close() {
        client_.stop(); active_=false; clock=proto_v2::ClockSync();
        auth_v09::wipe(key_,32); auth_v09::wipe(sid_,8);
    }
    bool read_exact(uint8_t* out, size_t n, uint64_t deadline) {
        size_t pos=0;
        while(pos<n && now_ms()<deadline) {
            int available=client_.available();
            if(available>0) {
                int got=client_.read(out+pos, n-pos);
                if(got>0) pos+=static_cast<size_t>(got);
                else return false;
            } else if(!client_.connected()) return false;
            else delay(1);
        }
        return pos==n && now_ms()<deadline;
    }
    bool receive(uint8_t* out,size_t cap,size_t& n,uint64_t deadline) {
        uint8_t hdr[2];
        if(!read_exact(hdr,2,deadline)) return false;
        n=proto_v2::get_be16(hdr);
        return n<=cap && read_exact(out,n,deadline);
    }
    bool send(const uint8_t* p,size_t n) {
        if(n>1271) return false;
        uint8_t hdr[2]; proto_v2::put_be16(hdr,static_cast<uint16_t>(n));
        return client_.write(hdr,2)==2 && client_.write(p,n)==n;
    }
    bool ensure_session() {
        if(!ready_ || !connected()) { if(active_) close(); return false; }
        if(active_ && client_.connected() && now_ms()-session_at_<240000) return true;
        if(active_) close();
        if(last_attempt_ && now_ms()-last_attempt_<3000) return false;
        last_attempt_=now_ms();
        // Do not disable certificate verification if wall-clock sync is absent.
        if(time(nullptr)<1700000000) return false;
        ++stats.reconnects;
        if(!client_.connect(AERION_GW_HOST,AERION_TLS_PORT,1000)) { close(); return false; }
        uint64_t deadline=now_ms()+1000;
        uint8_t buf[128], challenge[16], nonce[16]; size_t n=0;
        if(!receive(buf,sizeof(buf),n,deadline) || n!=20 || memcmp(buf,"AC10",4)) { close(); return false; }
        memcpy(challenge,buf+4,16); esp_fill_random(nonce,16);
        n=auth_v09::hello(psk_,32,challenge,device_,nonce,buf,sizeof(buf));
        if(!n || !send(buf,n) || !receive(buf,sizeof(buf),n,deadline) || n!=12 ||
           memcmp(buf,"AS10",4) || !auth_v09::derive(psk_,32,nonce,challenge,device_,key_)) {
            close(); return false;
        }
        memcpy(sid_,buf+4,8); seq_=0; session_at_=now_ms(); active_=true;
        return true;
    }
    bool exchange(const proto_v2::Frame& f,uint8_t* rx,size_t cap,size_t& n,uint64_t deadline) {
        uint8_t wire[128], env[167];
        size_t len=proto_v2::encode_frame(f,wire,sizeof(wire));
        if(!len || seq_==UINT64_MAX || now_ms()>=deadline) { close(); return false; }
        len=auth_v09::wrap(key_,sid_,seq_++,wire,len,env,sizeof(env));
        if(!len || !send(env,len) || !receive(rx,cap,n,deadline)) { close(); return false; }
        return true;
    }
    bool do_sync(uint32_t timeout_ms) {
        uint64_t t1=now_ms();
        uint8_t payload[12], rx[128]; size_t n=0;
        proto_v2::pack_sync_req(t1,payload);
        proto_v2::Frame f={proto_v2::kMsgSyncReq,0,0,stream_,0,t1+timeout_ms,0,12,payload};
        proto_v2::Frame rf; uint64_t a,b,c;
        if(exchange(f,rx,sizeof(rx),n,t1+timeout_ms) && proto_v2::decode_frame(rx,n,rf) &&
           rf.msg_type==proto_v2::kMsgSyncResp && rf.stream==stream_ &&
           proto_v2::unpack_sync_resp(rf.payload,rf.payload_len,a,b,c) && a==t1) {
            clock.observe(a,b,c,now_ms()); ++stats.sync_count; return true;
        }
        close(); return false;
    }
};
} // namespace aerion
#endif
